"""
Comparaison de PSD : WAV original vs segment chargé avec OSEkit, sans rééchantillonnage.

Objectifs
---------
- Lire le WAV de campagne directement avec soundfile.
- Charger le même fichier et le même intervalle temporel avec OSEkit via
  AudioDataset.from_files().
- Extraire un segment de 10 minutes sans imposer de sample_rate à OSEkit.
- Calculer les PSD avec les mêmes paramètres de Welch et comparer :
    * les basses fréquences ;
    * le voisinage de Nyquist (fs/2).
- Tracer les PSD sur toute la bande puis un zoom basse fréquence et un zoom
  autour de Nyquist.

IMPORTANT
---------
1. Vérifier que la conversion en pression acoustique est cohérente entre les
   deux chemins. Le script utilise get_value_calibrated() côté OSEkit.
2. La calibration ci-dessous (adc, sensi_db) doit être celle de la chaîne
   réellement utilisée. Ne pas conserver les valeurs d'exemple sans validation.
3. Si OSEkit renvoie le signal calibré en µPa plutôt qu'en Pa, le script tente
   de le détecter via la documentation/attributs, mais il faut vérifier les
   unités dans la version d'OSEkit installée.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.signal.windows import hann

from osekit.core.audio_data import AudioData, AudioFile
# from osekit.core.audio_dataset import AudioDataset

import matplotlib as mpl
mpl.use("TkAgg")
# =============================================================================
# PARAMÈTRES À ADAPTER
# =============================================================================

file_name = Path(
    r"L:\\acoustock\\Bioacoustique\\DATASETS\\GLIDER\\DATA\\MISSION_62_OHAGEODAMS_2026\\APRES_MISSION\\ACOUSTIQUE\\Data\\20260210_060205_198\\M62_20260210_075809_741.wav"
)

# Intervalle de 10 minutes à analyser. Le début doit être dans le fichier.
# Utiliser un timestamp cohérent avec le nom/les métadonnées du WAV.
begin = pd.Timestamp("2026-02-10 08:14:00")
duration_s = 10 * 60
end = begin + pd.Timedelta(seconds=duration_s)

# Paramètres PSD Welch identiques pour les deux signaux.
# Choisir une fenêtre plus courte que le segment analysé.
welch_window_s = 60.0
overlap_fraction = 0.5

# Calibration end-to-end (À VALIDER avec les paramètres réels de la campagne).
# Hypothèse : le WAV lu avec soundfile est normalisé entre -1 et 1,
# et adc représente la tension de pleine échelle en volts.
adc = 2.5  # V : à confirmer (valeur crête ou autre convention de pleine échelle)
sensi_db = -174.7  # dB re 1 V/µPa : à confirmer pour la chaîne complète

P_REF = 1e-6  # Pa, soit 1 µPa

# Si get_value_calibrated() renvoie des µPa, mettre "uPa".
# Si cette méthode renvoie des Pa, mettre "Pa".
# Ne pas laisser "auto" sans vérifier les unités dans votre version d'OSEkit.
osekit_unit = "uPa"


# =============================================================================
# OUTILS
# =============================================================================

def to_1d_mono(signal):
    """Convertit un signal mono/stéréo en vecteur 1D (canal 0 si multicanal)."""
    signal = np.asarray(signal)
    if signal.ndim == 2:
        signal = signal[:, 0]
    return np.asarray(signal, dtype=np.float64).reshape(-1)


def psd_welch(signal_pa, fs, window_s=60.0, overlap_fraction=0.5):
    """PSD Welch en Pa²/Hz."""
    nperseg = int(round(window_s * fs))
    if nperseg < 2:
        raise ValueError("La fenêtre Welch doit contenir au moins deux échantillons.")
    if len(signal_pa) < nperseg:
        raise ValueError(
            f"Signal trop court ({len(signal_pa)/fs:.2f} s) pour "
            f"une fenêtre Welch de {window_s:.2f} s."
        )
    noverlap = int(round(nperseg * overlap_fraction))
    noverlap = min(noverlap, nperseg - 1)

    f, pxx = welch(
        signal_pa,
        fs=fs,
        window=hann(nperseg, sym=True),
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        pxx_db = 10 * np.log10(pxx / P_REF**2)
    return f, pxx, pxx_db


def utc_naive_timestamp(ts):
    """Normalise un timestamp en UTC sans timezone pour OSEkit si nécessaire."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


# =============================================================================
# 1. LECTURE DIRECTE DU WAV, SANS RÉÉCHANTILLONNAGE
# =============================================================================

sig_raw, fs_raw = sf.read(file_name, always_2d=False)
sig_raw = to_1d_mono(sig_raw)

if not file_name.exists():
    raise FileNotFoundError(f"Fichier introuvable : {file_name}")

if len(sig_raw) == 0:
    raise ValueError("Le fichier audio est vide.")

nyquist = fs_raw / 2
print(f"Fichier : {file_name}")
print(f"Fréquence d'échantillonnage originale : {fs_raw:g} Hz")
print(f"Nyquist : {nyquist:g} Hz")
print(f"Durée du fichier : {len(sig_raw) / fs_raw:.2f} s")

# Convertit le signal numérique normalisé en Pa selon la calibration fournie.
# Formule héritée du script initial ; valider la convention de pleine échelle.
end_to_end_db = 20 * np.log10(adc) - sensi_db
end_to_end = P_REF * 10 ** (end_to_end_db / 20)
sig_raw_pa = sig_raw * end_to_end

# Indices correspondant à l'intervalle temporel voulu dans le fichier.
# Cette découpe directe suppose que "begin" correspond au début réel du WAV.
# Si le WAV commence à une heure différente, ajuster file_start_time ci-dessous.
file_start_time = pd.Timestamp("2026-02-10 08:14:00")
offset_s = (utc_naive_timestamp(begin) - utc_naive_timestamp(file_start_time)).total_seconds()
if offset_s < 0:
    raise ValueError("Le début demandé est antérieur au début déclaré du fichier.")

i0 = int(round(offset_s * fs_raw))
i1 = int(round((offset_s + duration_s) * fs_raw))
sig_direct = sig_raw_pa[i0:min(i1, len(sig_raw_pa))]

if len(sig_direct) < 2:
    raise ValueError("Aucun échantillon dans l'intervalle demandé.")

duration_direct = len(sig_direct) / fs_raw
print(f"Durée utilisée (lecture directe) : {duration_direct:.2f} s")

# =============================================================================
# 2. CHARGEMENT DU MÊME FICHIER AVEC OSEKIT, SANS SAMPLE_RATE
# =============================================================================

# Pas de sample_rate / resampling dans l'appel : OSEkit doit conserver le fs source.
audio_file = AudioFile(str(file_name),
                       strptime_format="%y%m%d_%H%M%S",
                       )

audio_data = AudioData.from_files(
    [audio_file],
    begin=utc_naive_timestamp(begin),
    end=utc_naive_timestamp(end),
)

# audio_data = audio_dataset.get_value()
# Selon la version d'OSEkit, get_value() peut renvoyer un objet ou un tableau.
# On utilise la méthode calibrée si disponible, pour obtenir le signal calibré.
sig_osekit = audio_data.get_value_calibrated()
# elif hasattr(audio_dataset, "get_value_calibrated"):
#     sig_osekit = audio_dataset.get_value_calibrated()
# else:
#     raise AttributeError(
#         "Impossible de trouver get_value_calibrated() sur l'objet retourné. "
#         "Inspecter audio_dataset/audio_data pour la méthode de calibration "
#         "correspondant à la version d'OSEkit installée."
#     )

sig_osekit = to_1d_mono(sig_osekit)

# Cherche le fs exposé par l'objet OSEkit, sans rééchantillonner.
fs_osekit = None
obj = audio_data
for attr in ("sample_rate", "sampling_rate", "fs"):
    value = getattr(obj, attr, None)
    if value is not None:
        try:
            fs_osekit = float(value)
            break
        except (TypeError, ValueError):
            pass


if fs_osekit is None:
    # Comme aucun rééchantillonnage n'est demandé, le taux attendu est celui du WAV.
    # Ce fallback est acceptable uniquement après vérification de la configuration OSEkit.
    fs_osekit = float(fs_raw)
    print("AVERTISSEMENT : fs OSEkit non trouvé sur l'objet ; utilisation de fs du WAV.")

if not np.isclose(fs_osekit, fs_raw):
    raise ValueError(
        f"Le fs OSEkit ({fs_osekit:g} Hz) diffère du fs original "
        f"({fs_raw:g} Hz). Le test n'est pas une comparaison sans rééchantillonnage."
    )

# Conversion d'unités OSEkit vers Pa.
if osekit_unit.lower() == "upa":
    sig_osekit_pa = sig_osekit * 1e-6
elif osekit_unit.lower() == "pa":
    sig_osekit_pa = sig_osekit
else:
    raise ValueError("osekit_unit doit être 'uPa' ou 'Pa'.")

print(f"Durée utilisée (OSEkit) : {len(sig_osekit_pa) / fs_osekit:.2f} s")
print(f"Nombre d'échantillons direct : {len(sig_direct)}")
print(f"Nombre d'échantillons OSEkit : {len(sig_osekit_pa)}")

# Pour une comparaison valide, les signaux doivent couvrir le même intervalle.
# On ne les rééchantillonne pas ; si leurs longueurs diffèrent légèrement, on tronque
# au nombre d'échantillons commun et on affiche l'écart.
n_common = min(len(sig_direct), len(sig_osekit_pa))
if len(sig_direct) != len(sig_osekit_pa):
    print(
        "AVERTISSEMENT : les longueurs diffèrent. "
        f"Écart = {abs(len(sig_direct) - len(sig_osekit_pa)) / fs_raw:.6f} s. "
        "Les deux signaux sont tronqués à la longueur commune pour comparer les PSD."
    )

sig_direct = sig_direct[:n_common]
sig_osekit_pa = sig_osekit_pa[:n_common]

# =============================================================================
# 3. PSD WELCH AVEC PARAMÈTRES IDENTIQUES
# =============================================================================

f_direct, pxx_direct, pxx_direct_db = psd_welch(
    sig_direct, fs_raw, welch_window_s, overlap_fraction
)
f_osekit, pxx_osekit, pxx_osekit_db = psd_welch(
    sig_osekit_pa, fs_osekit, welch_window_s, overlap_fraction
)

if not np.allclose(f_direct, f_osekit):
    raise ValueError("Les axes fréquentiels des deux PSD ne sont pas identiques.")

delta_db = pxx_osekit_db - pxx_direct_db

# =============================================================================
# 4. FIGURES : BANDE COMPLÈTE, BASSES FRÉQUENCES ET NYQUIST
# =============================================================================

fig, axes = plt.subplots(3, 1, figsize=(12, 13), constrained_layout=True)

# Bande complète (limite haute à Nyquist)
axes[0].semilogx(f_direct, pxx_direct_db, label="Lecture directe soundfile", alpha=0.9)
axes[0].semilogx(f_osekit, pxx_osekit_db, label="OSEkit AudioDataset", alpha=0.9)
axes[0].set_xlim(1, nyquist)
axes[0].set_title("PSD comparées — bande complète")
axes[0].set_xlabel("Fréquence [Hz]")
axes[0].set_ylabel(r"PSD [dB re $1\,\mu Pa^2/Hz$]")
axes[0].grid(True, which="both")
axes[0].legend()

# Basses fréquences : vue linéaire et log
axes[1].semilogx(f_direct, pxx_direct_db, label="Lecture directe soundfile")
axes[1].semilogx(f_osekit, pxx_osekit_db, label="OSEkit AudioDataset")
axes[1].set_xlim(1, min(100, nyquist))
axes[1].set_title("Zoom basses fréquences")
axes[1].set_xlabel("Fréquence [Hz]")
axes[1].set_ylabel(r"PSD [dB re $1\,\mu Pa^2/Hz$]")
axes[1].grid(True, which="both")
axes[1].legend()

# Derniers 5 % de la bande, pour observer le voisinage de Nyquist.
nyquist_zoom_start = 0.90 * nyquist
axes[2].plot(f_direct, pxx_direct_db, label="Lecture directe soundfile")
axes[2].plot(f_osekit, pxx_osekit_db, label="OSEkit AudioDataset")
axes[2].set_xlim(nyquist_zoom_start, nyquist)
axes[2].set_title(f"Zoom autour de Nyquist ({nyquist:g} Hz)")
axes[2].set_xlabel("Fréquence [Hz]")
axes[2].set_ylabel(r"PSD [dB re $1\,\mu Pa^2/Hz$]")
axes[2].grid(True, which="both")
axes[2].legend()

plt.show()

# Différence entre PSD, utile pour quantifier les écarts.
plt.figure(figsize=(12, 4))
plt.plot(f_direct, delta_db)
plt.axhline(0, linestyle="--", linewidth=1)
plt.xlim(1, nyquist)
plt.title("Différence PSD : OSEkit − lecture directe")
plt.xlabel("Fréquence [Hz]")
plt.ylabel("Écart [dB]")
plt.grid(True, which="both")
plt.show()

# Résumé numérique des écarts dans les bandes d'intérêt.
def band_stats(freq, delta, fmin, fmax):
    mask = (freq >= fmin) & (freq <= fmax) & np.isfinite(delta)
    if not np.any(mask):
        return np.nan, np.nan, 0
    return float(np.median(delta[mask])), float(np.percentile(np.abs(delta[mask]), 95)), int(mask.sum())

for label, fmin, fmax in [
    ("Basses fréquences 1–20 Hz", 1, min(20, nyquist)),
    ("Bande 20–100 Hz", 20, min(100, nyquist)),
    ("Voisinage Nyquist (90–100 %)", 0.9 * nyquist, nyquist),
]:
    median_delta, p95_abs, n_bins = band_stats(f_direct, delta_db, fmin, fmax)
    print(
        f"{label}: médiane(OSEkit - direct) = {median_delta:.3f} dB ; "
        f"95e percentile de |écart| = {p95_abs:.3f} dB ; bins = {n_bins}"
    )
