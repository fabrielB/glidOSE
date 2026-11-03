"""Workflow glider : exclusion du bruit, audio reshapé et analyse spectrale OSEkit.

Étapes :
    1. Lecture des fichiers audio -> AudioDataset de data de `data_duration`.
    2. (optionnel) Rééchantillonnage.
    3. (optionnel) Exclusion des intervalles bruyants (nav + historique du pilote).
    4. (optionnel) Sélection d'un sous-ensemble par indices.
    5. Export des audios reshapés.
    6. (optionnel) Analyse spectrale : welch, spectrogrammes, matrices npz.

Utilisation (PyCharm, mode cellule) : exécuter la cellule des imports/fonctions,
modifier la cellule PARAMÈTRES, puis exécuter run_osekit_cfg(cfg) ou run_pypam_psd_analysis(cfg) au besoin.
"""

# %%
from __future__ import annotations
from collections.abc import Sequence

from dataclasses import dataclass
# from os import mkdir
from pathlib import Path
from functools import cached_property

import matplotlib as mpl
mpl.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.signal import ShortTimeFFT
from scipy.fft import next_fast_len
from scipy.signal.windows import hann

import osekit.config as config
from osekit.core.audio_data import AudioData
from osekit.core.audio_dataset import AudioDataset
from osekit.core.audio_file import AudioFile
from osekit.core.audio_item import AudioItem
from osekit.core.event import Event
from osekit.core.instrument import Instrument
from osekit.core.spectro_dataset import SpectroDataset
from osekit.core import audio_file_manager as afm
from osekit.utils.audio import Normalization

import pyhydrophone as pyhy
import pypam
import xarray as xr

from src.glider_psd_analysis.nav_analysis import compute_stw, vertical_velocity

INTERVAL_COLUMNS = ["Beginning timestamps", "End timestamps"]


# %%
######################## PARAMÈTRES (structure) ########################
@dataclass
class WorkflowConfig:
    """Tous les paramètres du workflow."""

    # --- Entrées / sorties ---
    audio_dir: Path
    output_dir: Path
    calibration_file: Path | None = None

    # --- Lecture audio ---
    strptime_format: str = r"%y%m%d_%H%M%S"
    timezone: str = "UTC"
    audio_extensions: tuple[str, ...] = (".wav",)
    data_duration: pd.Timedelta = pd.Timedelta(minutes=1)

    # None -> début/fin déduits des fichiers audio (sinon Timestamps tz-aware)
    begin: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    campain_year: int = 2026

    # --- Calibration (dB re 1V/µPa, tension pleine échelle de l'ADC en V) ---
    sensitivity_db: float = -200.2
    preamp_gain: float = 25.5
    adc_voltage: float = 2.5
    freq_calibration_max_hz: float | None = 100.0  # fréquence max jusqu'a laquelle la calibration fréquentielle est
                                                   # appliquée, None -> correction sur toute la bande.
    # Remarque : la sensibilité renseignée dans Trac correspond à la somme de la sensibilité de l'hydrophone et du preamp
    # pour pouvoir utiliser les données dans pypam il a fallu séparer les deux données pour faire correspondre la valeur de
    # sensitivity_db avec la valeur du régime établi qu'on peut trouver en traçant la courbe des data renseignés dans le
    # fichier calibration_file.

    # --- Rééchantillonnage / sous-ensemble ---
    resample_fs: float | None = None  # None -> pas de rééchantillonnage
    resample_quality: str = "MQ"  # preset soxr (up et down)
    first: int | None = None  # indice du premier AudioData (après nettoyage)
    last: int | None = None  # indice APRÈS le dernier AudioData

    # --- Exclusion du bruit (None -> pas d'exclusion pour cette source) ---
    nav_csv: Path | None = None
    noise_history_csv: Path | None = None
    nav_depth_limit: float = 100.0  # m
    nav_ascent: bool = True
    nav_descent: bool = True
    speed_interval: list[float] | None = None
    pilot_delay_s: float = 6.0
    min_duration_s: float | None = None
    pilot_noise_min_duration_s: float = 10.0
    min_populated_ratio: float = 0.9  # data gardées si ratio non-vide > seuil
    normalization: Normalization = Normalization.RAW

    # --- Analyse audio ---
    audio_export: bool = False
    audio_subtype: str | None = None  # None -> PCM 16 bits ; "FLOAT"/"DOUBLE" possibles

    # --- Analyse spectrale (tout à False -> audios reshapés uniquement) ---
    welch: bool = False
    spectrogram: bool = False
    spectrum: bool = False  # matrices Sx en npz
    win_duration_s: float = 5.0  # durée de la fenêtre de Hann
    overlap: float = 0.5  # voir note dans build_spectro_dataset

    # PyPAM SURVEY PARAMETERS


    bin_overlap: float = 0.0
    dc_subtract: bool = False
    bandwidth: list[float] | None = None
    # band_lf = [50, 500]
    # band_mf = [500, 2000]
    # band_hf = [2000, 20000]
    # band_list = [band_lf]
    # temporal_features = ["rms", "sel", "aci"]
    # frequency_features = ["third_octaves_levels"]

    # --- Tracé des figures : spectrogrammes ---
    plot_spectrogram: bool = False   # plots desired spectrograms
    plot_psd: bool = False           # plots desired psd
    start_plot: int=0                # index of first audiodata to plot
    stop_plot: int=None              # index of last audiodata to plots

    @cached_property
    def raw_fs(self) -> float:
        """Fréquence d'échantillonnage des audios bruts (lue dans le 1er fichier)."""
        first = next(
            (
                p
                for p in Path(self.audio_dir).rglob("*")
                if p.suffix.lower() in self.audio_extensions
            ),
            None,
        )
        if first is None:
            msg = f"Aucun fichier {self.audio_extensions} trouvé dans {self.audio_dir}"
            raise FileNotFoundError(msg)
        sample_rate, _, _ = afm.info(first)
        return sample_rate

    @property
    def navstate(self):
        return "all" if all([self.nav_ascent, self.nav_descent]) or self.nav_csv is None \
            else "ascent" if self.nav_ascent else "descent"

    @property
    def output_fs(self) -> float:
        """Fréquence d'échantillonnage des audios exportés."""
        return self.resample_fs if self.resample_fs is not None else self.raw_fs

    @property
    def nfft(self):
        return next_fast_len(round(self.win_duration_s * self.output_fs), real=True)

    @property
    def spectral(self) -> bool:
        return self.plot_spectrogram or self.welch or self.spectrogram or self.spectrum

    @property
    def end_to_end_db(self) -> float:
        return 20 * np.log10(self.adc_voltage) - (self.sensitivity_db + self.preamp_gain)
    @property
    def get_phase_tag(self) -> str:
        """Préfixe `n_audio` : identifiant de phase utilisable dans un nom de fichier.

        - dates begin/end si renseignées (format sans ':' ni espace, interdits sous Windows) ;
        - indices first/last si un sous-ensemble est demandé (relatifs au dataset nettoyé).
        Chaîne vide si rien n'est renseigné.
        """
        parts = []

        if self.begin is not None or self.end is not None:
            begin = (
                "start"
                if self.begin is None
                else f"{pd.Timestamp(self.begin):%Y%m%dT%H%M%S}"
            )
            end = "end" if self.end is None else f"{pd.Timestamp(self.end):%Y%m%dT%H%M%S}"
            parts.append(f"{begin}-{end}")

        if self.first is not None or self.last is not None:
            first = 0 if self.first is None else self.first
            last = "end" if self.last is None else self.last
            parts.append(f"idx{first}-{last}")

        return "_".join(parts)


# %%
######################## DÉTECTION DES INTERVALLES BRUYANTS ########################
def get_pilot_noise(noise_hist_: pd.DataFrame) -> pd.DataFrame:
    """Intervalles de bruit du pilote (Ballast / Angular / Linear non nuls)."""
    noise_hist = noise_hist_.copy()
    zeros_mask = (noise_hist[["Ballast", "Angular", "Linear"]] == 0).all(axis=1)

    # on ignore la première ligne si elle est entièrement nulle
    if zeros_mask.iloc[0]:
        noise_hist = noise_hist.iloc[1:, :]
        zeros_mask = zeros_mask.iloc[1:]

    noise_episode = zeros_mask.cumsum() + 1
    noise_episode[zeros_mask] -= 1
    noise_hist = noise_hist.assign(episode_id=noise_episode)

    grouped = noise_hist.groupby("episode_id")["Timestamp"]
    return pd.DataFrame(
        {
            INTERVAL_COLUMNS[0]: grouped.first(),
            INTERVAL_COLUMNS[1]: grouped.last(),
        },
    )


def select_episodes(
    episodes: pd.DataFrame,
    states: list[str],
    speed_interval: list[float] | None = None,
) -> pd.DataFrame:
    """Épisodes à garder : bon état de navigation et, si demandé, bonne vitesse.

    La vitesse est testée sur l'intervalle semi-ouvert [lo, hi[ : une valeur pile
    sur une borne appartient à un seul intervalle.
    """
    selected = episodes[episodes["NavState"].isin(states)]
    if speed_interval is not None:
        lo, hi = speed_interval
        selected = selected[
            (selected["Average STW"] >= lo) & (selected["Average STW"] < hi)
        ]
    return selected.sort_values(INTERVAL_COLUMNS[0]).reset_index(drop=True)


def complement_intervals(
    kept: pd.DataFrame,
    begin: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Complément de `kept` dans [begin, end] (bords inclus).

    `kept` : intervalles triés et sans recouvrement (c'est le cas des épisodes de nav).
    - Les intervalles sont bornés à [begin, end] avant le calcul.
    - Si `kept` est vide, le résultat est [begin, end] en entier.
    - Les trous de durée nulle (intervalles contigus) sont supprimés.
    """
    start_col, end_col = INTERVAL_COLUMNS
    kept = kept[[start_col, end_col]].copy()
    kept[start_col] = kept[start_col].clip(lower=begin, upper=end)
    kept[end_col] = kept[end_col].clip(lower=begin, upper=end)

    gaps = pd.DataFrame(
        {
            start_col: pd.concat([pd.Series([begin]), kept[end_col]], ignore_index=True),
            end_col: pd.concat([kept[start_col], pd.Series([end])], ignore_index=True),
        },
    )
    return gaps[gaps[end_col] > gaps[start_col]].reset_index(drop=True)


def get_nav_noise(
    nav: pd.DataFrame,
    begin: pd.Timestamp,
    end: pd.Timestamp,
    depth_lim: float = 50,
    descent: bool = True,
    ascent: bool = True,
    speed_interval: list[float] | None = None,
    min_duration_s: float | None = None,
    episodes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Intervalles bruyants de [begin, end] = tout ce qui n'est PAS un épisode retenu.

    Parameters
    ----------
    begin, end:
        Bornes de l'audio analysé (par exemple ads.begin, ads.end).
    episodes:
        Épisodes déjà calculés par get_nav_episodes (avec leur STW si speed_interval
        est utilisé). Permet de ne les calculer qu'une fois pour plusieurs configs.
    """
    assert ascent or descent, "Au moins un parmi ascent / descent doit être True"

    if episodes is None:
        episodes = get_nav_episodes(
            nav,
            depth_lim=depth_lim,
            min_duration_s=min_duration_s,
            with_stw=speed_interval is not None,
        )

    states = (["Going up"] if ascent else []) + (["Going down"] if descent else [])
    kept = select_episodes(episodes, states, speed_interval)
    return complement_intervals(kept, begin, end)

def get_nav_episodes(
    nav: pd.DataFrame,
    depth_lim: float = 50,
    min_duration_s: float | None = None,
    with_stw: bool = True
) -> pd.DataFrame:
    """Distinction des épidsode de navigation valide (going up / going down et < depth_lim)

    Parameters
    ----------
    nav: pd.DataFrame
        Paramètres de navigation (colonnes Timestamp, NavState, Depth).
    depth_lim: float
        Profondeur limite (m) : seuls les épisodes plus profonds sont retenus.

    """
    nav = nav.sort_values("Timestamp").copy()

    # Identify valid rows
    valid = (
        nav["NavState"].isin(["Going up","Going down"])
        & (nav["Depth"] < -depth_lim)
    )

    # Start a new episode when validity changes, or the navigation state changes
    state_change = nav["NavState"] != nav["NavState"].shift()
    validity_change = valid != valid.shift()
    episode_start = state_change | validity_change

    # Keep only valid rows and attach their episode IDs
    quiet_nav = nav.loc[valid].copy()
    episode_id = episode_start.loc[valid].cumsum()
    quiet_nav["episode_id"] = episode_id

    grouped = quiet_nav.groupby("episode_id")[["Timestamp","NavState"]]
    episode_ends = grouped.last().rename(columns={'Timestamp':INTERVAL_COLUMNS[1]})
    episode_starts = grouped.first().rename(columns={'Timestamp':INTERVAL_COLUMNS[0]})
    nav_episodes = pd.concat([episode_starts[INTERVAL_COLUMNS[0]], episode_ends], axis=1)
    # Retirer les épisodes de durée jugée trop courte(<min_duration_s).
    if min_duration_s is None:
        min_duration_s = nav["Timestamp"].diff().dt.total_seconds().min()

    duration_s = (
            nav_episodes[INTERVAL_COLUMNS[1]]
            - nav_episodes[INTERVAL_COLUMNS[0]]
    ).dt.total_seconds()

    nav_episodes = nav_episodes.loc[
        duration_s >= min_duration_s
        ].reset_index(drop=True)
    if with_stw:
        nav_episodes = get_episode_stw(nav, nav_episodes)
    return nav_episodes

def get_episode_stw(nav: pd.DataFrame, nav_ep: pd.DataFrame) -> pd.DataFrame:
    """Calcul la valeur absolue de la STW (pas de disctinction entre montée et descente ici"""
    nav = nav.sort_values("Timestamp").copy()
    mean_stw = []
    for i in range(nav_ep.shape[0]):
        begin = nav_ep[INTERVAL_COLUMNS[0]].iloc[i]
        end = nav_ep[INTERVAL_COLUMNS[1]].iloc[i]
        stw_ep = np.abs(compute_stw(nav.iloc[ nav["Timestamp"].searchsorted(begin, "right"):
            nav["Timestamp"].searchsorted(end, "left")]))
        mean_stw.append(np.mean(stw_ep))
    nav_ep['Average STW'] = mean_stw
    # todo détecter les vitesse NaN
    return nav_ep



def delay_noise_intervals(
    noise_intervals_: pd.DataFrame,
    delay_s: float = 6.0,
    duration_min_s: float = 10.0,
) -> pd.DataFrame:
    """Décale les intervalles (temps de réaction du détecteur) et impose une durée min."""
    noise_intervals = noise_intervals_.copy()
    delay = pd.Timedelta(delay_s, unit="s")
    duration_min = pd.Timedelta(duration_min_s, unit="s")

    noise_intervals[INTERVAL_COLUMNS[0]] -= delay * 1.3
    noise_intervals[INTERVAL_COLUMNS[1]] -= delay * 0.7

    # on allonge (symétriquement) les intervalles trop courts
    delta_t = noise_intervals[INTERVAL_COLUMNS[1]] - noise_intervals[INTERVAL_COLUMNS[0]]
    mask = delta_t < duration_min
    missing = (duration_min - delta_t.loc[mask]) / 2
    noise_intervals.loc[mask, INTERVAL_COLUMNS[1]] += missing
    noise_intervals.loc[mask, INTERVAL_COLUMNS[0]] -= missing
    return noise_intervals


def load_noise_history(
    csv: Path,
    begin: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Historique de bruit SeaExplorer, restreint à [begin, end]."""
    history = pd.read_csv(
        csv,
        parse_dates=["Timestamp"],
        date_format="%d/%m/%Y %H:%M:%S.%f",
        sep=";",
        names=["Timestamp", "Ballast", "Angular", "Linear"],
    )
    history["Timestamp"] = history["Timestamp"].dt.tz_localize("UTC")
    return history[(history["Timestamp"] > begin) & (history["Timestamp"] < end)]


def build_noisy_intervals(
    cfg: WorkflowConfig,
) -> pd.DataFrame:
    """Concatène les intervalles bruyants issus de la nav et de l'historique pilote."""
    parts = []
    if cfg.nav_csv is not None:
        nav = pd.read_csv(cfg.nav_csv, parse_dates=["Timestamp"])
        parts.append(
            get_nav_noise(
                nav,
                begin=cfg.begin,
                end=cfg.end,
                depth_lim=cfg.nav_depth_limit,
                descent=cfg.nav_descent,
                ascent=cfg.nav_ascent,
                speed_interval=cfg.speed_interval,
                min_duration_s=cfg.min_duration_s,
            ),
        )
    if cfg.noise_history_csv is not None:
        history = load_noise_history(cfg.noise_history_csv, cfg.begin, cfg.end)
        pilot = get_pilot_noise(history)
        parts.append(
            delay_noise_intervals(
                pilot,
                delay_s=cfg.pilot_delay_s,
                duration_min_s=cfg.pilot_noise_min_duration_s,
            ),
        )
    if not parts:
        return pd.DataFrame(columns=INTERVAL_COLUMNS)
    return pd.concat(parts, axis=0, ignore_index=True)


# %%
######################## EXCLUSION DU BRUIT ########################
def delete_noise(noisy_intervals: pd.DataFrame, ad: AudioData) -> None:
    """Remplace (en place) les items bruyants de `ad` par des items vides."""
    relevant = noisy_intervals[
        (noisy_intervals[INTERVAL_COLUMNS[0]] < ad.end)
        & (noisy_intervals[INTERVAL_COLUMNS[1]] > ad.begin)
    ]

    # événements à exclure, bornés à la durée de l'AudioData
    exclusion_set = [
        Event(begin=max(begin, ad.begin), end=min(end, ad.end))
        for begin, end in zip(
            relevant[INTERVAL_COLUMNS[0]],
            relevant[INTERVAL_COLUMNS[1]],
            strict=True,
        )
    ]
    if not exclusion_set:
        return

    exclusion_set = Event.remove_overlaps(exclusion_set)

    files = list(ad.files)
    items = []
    cursor = ad.begin
    for excl in exclusion_set:
        # audio conservé entre le curseur et le début de l'exclusion
        if cursor != excl.begin:
            items.extend(
                AudioData.items_from_files(files=files, begin=cursor, end=excl.begin),
            )
        # exclusion : item sans fichier -> silence
        items.append(AudioItem(file=None, begin=excl.begin, end=excl.end))
        cursor = excl.end

    if cursor != ad.end:
        items.extend(AudioData.items_from_files(files=files, begin=cursor, end=ad.end))

    ad.items = items


def clean_dataset(
    ads: AudioDataset,
    noisy_intervals: pd.DataFrame,
    min_populated_ratio: float,
) -> list[AudioData]:
    """Exclut le bruit puis retire les data trop vides. Retourne les data retirées."""
    if not noisy_intervals.empty:
        for ad in ads.data:
            delete_noise(noisy_intervals, ad)
    return ads.remove_empty_data(threshold=min_populated_ratio)


# %%
######################## CONSTRUCTION DES DATASETS ########################
def build_audio_dataset(cfg: WorkflowConfig) -> AudioDataset:
    """Lit les fichiers audio et construit l'AudioDataset (reshapé, rééchantillonné)."""
    # NB : on modifie le dict existant (et non `config.resample_quality_settings = {...}`)
    # car audio_data.py a importé ce dict par son nom au moment de l'import.

    config.resample_quality_settings.update(
        downsample=cfg.resample_quality,
        upsample=cfg.resample_quality,
    )

    audio_files = sorted(
        p
        for p in Path(cfg.audio_dir).rglob("*")
        if p.suffix.lower() in cfg.audio_extensions
    )
    if not audio_files:
        msg = f"Aucun fichier {cfg.audio_extensions} trouvé dans {cfg.audio_dir}"
        raise FileNotFoundError(msg)

    afs = [
        AudioFile(path, strptime_format=cfg.strptime_format, timezone=cfg.timezone)
        for path in audio_files
    ]

    ads = AudioDataset.from_files(
        afs,
        begin=cfg.begin if cfg.begin is not None else min(af.begin for af in afs),
        end=cfg.end if cfg.end is not None else max(af.end for af in afs),
        data_duration=cfg.data_duration,
        instrument=Instrument(end_to_end_db=cfg.end_to_end_db),
        normalization=cfg.normalization,
    )

    if cfg.resample_fs is not None:
        ads.sample_rate = cfg.resample_fs
    return ads


def build_spectro_dataset(ads: AudioDataset, cfg: WorkflowConfig) -> SpectroDataset:
    """SpectroDataset (PSD) calculé depuis l'AudioDataset.
    """
    fs = ads.sample_rate
    win_size = cfg.nfft
    hop = int((1 - cfg.overlap) * win_size)

    sft = ShortTimeFFT(
        win=hann(win_size),
        hop=hop,
        fs=fs,
        mfft=win_size,
        scale_to="psd",
    )
    return SpectroDataset.from_audio_dataset(audio_dataset=ads, fft=sft)
#%%
######################## CALIBRATION FREQUENTIELLE ########################

def apply_frequency_calibration(
    psd: xr.Dataset,
    hydrophone,
    data_vars: Sequence[str] = ("millidecade_bands",),
    frequency_coord: str = "frequency_bins",
    max_frequency: float | None = 100.0,
) -> xr.Dataset:
    """Ajoute l'incrément de calibration fréquentielle (en dB) aux PSD en bandes.

    L'incrément est évalué à la fréquence de chaque bande (`frequency_coord`).
    En dessous de ~455 Hz, les bandes hybrides font 1 Hz de large
    (Martin et al., 2021, JASA Express Lett. 1(1), 011203) : l'évaluer au centre
    de la bande est alors une bonne approximation si la courbe de calibration varie
    peu sur 1 Hz.

    Parameters
    ----------
    psd: xr.Dataset
        Résultat de `asa.hybrid_millidecade_bands(db=True, ...)`.
    hydrophone:
        Objet pyhydrophone créé avec le fichier de calibration
        (sensibilité de l'hydrophone et gain du préampli renseignés séparément).
    data_vars: Sequence[str]
        Variables de `psd` à corriger (ajoutez-y les variables de percentiles
        si vous en calculez : même gain additif, car il est constant dans le temps).
    frequency_coord: str
        Nom de la coordonnée fréquentielle (centres des bandes).
    max_frequency: float | None
        Fréquence (Hz) au-dessus de laquelle aucune correction n'est appliquée.
        None -> correction sur toute la bande.

    Returns
    -------
    xr.Dataset
        Nouveau Dataset (l'original n'est pas modifié).
    """
    freqs = np.asarray(psd[frequency_coord].to_numpy(), dtype=float)

    increment = np.zeros_like(freqs)
    to_correct = (
        np.ones_like(freqs, dtype=bool) if max_frequency is None else freqs <= max_frequency
    )
    if to_correct.any():
        cal_freqs = hydrophone.freq_cal["frequency"]
        outside = (freqs[to_correct] < cal_freqs.min()) | (freqs[to_correct] > cal_freqs.max())
        if outside.any():
            bad = freqs[to_correct][outside]
            msg = (
                f"{bad.size} bande(s) ({bad.min():g}-{bad.max():g} Hz) hors de la plage du "
                f"fichier de calibration ({cal_freqs.min():g}-{cal_freqs.max():g} Hz) : "
                "freq_cal_inc renverrait 0 sans avertissement."
            )
            raise ValueError(msg)
        increment[to_correct] = np.asarray(
            hydrophone.freq_cal_inc(freqs[to_correct])["inc_value"],
            dtype=float,
        )

    # DataArray indexé par la coordonnée fréquentielle : xarray aligne et diffuse
    # sur les autres dimensions (id, ...), contrairement à un tableau numpy brut.
    increment_da = xr.DataArray(
        increment,
        coords={frequency_coord: psd[frequency_coord]},
        dims=frequency_coord,
    )

    out = psd.copy()
    with xr.set_options(keep_attrs=True):
        for var in data_vars:
            out[var] = psd[var] + increment_da

    out.attrs["frequency_calibration"] = (
        "applied" if max_frequency is None else f"applied up to {max_frequency:g} Hz"
    )
    return out
#%%
######################## PLOTS ########################

def plot_spectro(sds: SpectroDataset,
                 cfg: WorkflowConfig,
                 ) -> None:
    if sds is None:
        return

    start_idx, stop_idx = cfg.start_plot, cfg.stop_plot
    for i, sd in enumerate(sds.data[start_idx:stop_idx]):
        fig, ax = plt.subplots()
        sd.plot(ax=ax)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlabel("Time (m/%d %H:%M)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M:%S"))
    plt.show()

# def plot_psd(sds: SpectroDataset,
#              cfg: WorkflowConfig,
#              ) -> None:
#     if sds is None:
#         return
    # to be continued....

# %% ######################## EXPORTS ########################

def get_output_folder_name(
        cfg: WorkflowConfig,
        audio: bool = False,
        welch: bool = False,
        spectrum: bool = False,
        spectrogram: bool = False,
        psd_pypam: bool = False,
) -> Path:
    """Nom de dossier des data (audios, psd, spectrogrammes) nettoyés."""

    assert any([audio, welch, spectrum, spectrogram, psd_pypam]), (
        "At least one of the parameter (audio, welch, spectrum, spectrogram, psd_pypam) should be True."
    )

    minutes = int(cfg.data_duration.total_seconds() // 60)
    n_audio = cfg.get_phase_tag
    fs = f"{cfg.output_fs / 1e3:g}kHz"

    def name(kind: str) -> str:
        """Même structure pour tous les dossiers ; `n_audio` vide est ignoré."""
        return "_".join(
            part
            for part in (
                n_audio,
                f"{minutes}min",
                kind,
                fs,
                cfg.navstate,
                f"{cfg.speed_interval[0]}-{cfg.speed_interval[1]}cm.s-1" if cfg.speed_interval is not None else "",
                str(cfg.campain_year),
            )
            if part
        )

    root = Path(cfg.output_dir)

    if audio:
        return root / "data" / "audio" / name("CleanAudio")
    if psd_pypam:
        out = root / "Resultats_PyPAM" / name("CleanAudio")
        return out
    if welch:
        return root / "processed" / name("welch")
    if spectrum:
        return root / "processed" / name("spectrum")
    if spectrogram:
        return root / "processed" / name("spectrogram")


def export_outputs(
    ads: AudioDataset,
    sds: SpectroDataset | None,
    cfg: WorkflowConfig,
) -> None:
    """Écrit les audios reshapés et les sorties spectrales si demandés."""

    # link=False : les sorties spectrales sont calculées depuis les données en mémoire
    # (flottantes), pas depuis les wav relus (PCM 16 bits par défaut).
    if cfg.audio_export:
        ads.write(folder=get_output_folder_name(cfg,audio=cfg.audio_export), subtype=cfg.audio_subtype, link=False)

    if sds is None:
        return

    if cfg.spectrum and cfg.spectrogram:
        spectrogram_folder = get_output_folder_name(cfg, spectrogram=cfg.spectrogram)
        spectrum_folder = get_output_folder_name(cfg, spectrum=cfg.spectrum)
        # Sx calculé une seule fois pour les deux sorties
        sds.save_all(
            spectrum_folder=spectrum_folder,
            spectrogram_folder=spectrogram_folder,
        )
    elif cfg.spectrogram:
        spectrogram_folder = get_output_folder_name(cfg, spectrogram=cfg.spectrogram)
        sds.save_spectrogram(folder=spectrogram_folder)
    elif cfg.spectrum:
        spectrum_folder = get_output_folder_name(cfg, spectrum=cfg.spectrum)
        sds.write(folder=spectrum_folder)

    if cfg.welch:
        welch_folder = get_output_folder_name(cfg, welch=cfg.welch)
        sds.write_welch(folder=welch_folder)


# %%
######################## WORKFLOW ########################
def run_osekit_cfg(cfg: WorkflowConfig) -> tuple[AudioDataset, SpectroDataset | None, str]:
    """Exécute le workflow de filtrage des audios de la campagne avec Osekit en se basant sur les paramètres de 'cfg'."""
    mpl.use("TkAgg")

    ads = build_audio_dataset(cfg)
    print(f"{len(ads.data)} data de {cfg.data_duration} ; fs = {ads.sample_rate} Hz")

    # Retirer les sections bruyantes ou non voulues pour l'analyse
    noisy_intervals = build_noisy_intervals(cfg)
    removed = clean_dataset(ads, noisy_intervals, cfg.min_populated_ratio)
    if not ads.data:
        raise ValueError("Aucun épisode ne satisfait les critères renseignés. Tous les datas on été retirés.")
    print(f"{len(removed)} data retirées (ratio non-vide <= {cfg.min_populated_ratio})")

    # sous-ensemble (indices relatifs au dataset nettoyé)
    ads.data = ads.data[cfg.first : cfg.last]
    print(f"{len(ads.data)} data retenues pour l'export")

    # analyse dans le domaine fréquentiel
    sds = build_spectro_dataset(ads, cfg) if cfg.spectral else None
    export_outputs(ads, sds, cfg)
    plot_spectro(sds=sds, cfg=cfg)

    return ads, sds, cfg.get_phase_tag

def run_pypam_psd_analysis(cfg: WorkflowConfig)-> None:
    """
    Execute le workflow d'analyse des spectres de puissance avec PyPAM
    """
    # Paramètres d'analyse
    binsize = cfg.data_duration.total_seconds()
    nfft = cfg.nfft
    fft_overlap = cfg.overlap
    bin_overlap = cfg.bin_overlap
    # Dossier input
    audio_folder = get_output_folder_name(cfg,audio=True)
    output_folder = get_output_folder_name(cfg,psd_pypam=True)
    output_folder.mkdir(parents=True, exist_ok=True)

    if not audio_folder.exists():
        raise FileNotFoundError(f"Audio folder {audio_folder} not found")

    # Déclarer le capteur
    hydrophone = pyhy.porpoise.Porpoise(
        name="PORPOISE",
        model="SN 348",
        serial_number=4,
        sensitivity=cfg.sensitivity_db,   # en dB re 1 V/µPa
        preamp_gain=cfg.preamp_gain,
        Vpp=cfg.adc_voltage*2,              # tension crête-à-crête de référence de l'ADC
        string_format="%Y_%m_%d_%H_%M_%S_%f%z",
        calibration_file=cfg.calibration_file,
    )

    # Initialiser l'analyse du dossier
    asa = pypam.ASA(
        hydrophone=hydrophone,
        folder_path=audio_folder,
        extension=".wav",
        include_dirs=False,
        binsize=binsize,
        bin_overlap=bin_overlap,
        nfft=nfft,
        fft_overlap=fft_overlap,
        timezone="UTC",
        channel=0,
        dc_subtract=cfg.dc_subtract,
    )

    # Calculer les bandes hybrid millidecade
    psd_hmb = asa.hybrid_millidecade_bands(
        db=True,
        method="density",
        band=cfg.bandwidth if cfg.bandwidth is not None else [1,cfg.output_fs/2],
    )
    if cfg.calibration_file is not None:
        psd_hmb = apply_frequency_calibration(
            psd=psd_hmb,
            data_vars=('millidecade_bands','percentiles'),
            hydrophone=hydrophone,
            max_frequency=cfg.freq_calibration_max_hz,
        )
        print(f"Calibration fréquentielle appliquée jusqu'a {cfg.freq_calibration_max_hz} Hz.")
    else:
        print("Calibration fréquentielle non appliquée (pas de fichier de calibration).")

    psd_hmb = psd_hmb.assign_coords(
        datetime=pd.to_datetime(
            psd_hmb["datetime"].values, utc=True
        ).tz_localize(None)
    )

    # Sauvegarde et plot de la médiane

    psd_hmb.to_netcdf(output_folder / f"PSD_hmd_{nfft}nfft_{fft_overlap}overlap.nc")


# %%
######################## PARAMÈTRES (à modifier) ########################
# Phases de la campagne : (début, fin), en UTC
PHASES = [
    ("2026-02-10 06:10:00", "2026-02-12 05:45:00"),
    ("2026-02-12 05:45:00", "2026-02-13 00:15:00"),
    ("2026-02-13 00:15:00", "2026-02-15 12:25:00"),
    ("2026-02-15 12:25:00", "2026-02-16 19:30:00"),
    ("2026-02-16 19:30:00", "2026-02-17 17:25:00"),
    ("2026-02-17 17:25:00", "2026-02-18 23:00:00"),
]
SPEED_INTERVALS = [[20,30], [30, 40], [40, 50], [50, 60]]

MISSION_DIR = Path(
    r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026",
)
PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")



# Paramètres communs à toutes les configs
common = dict(
    audio_dir=MISSION_DIR / "APRES_MISSION" / "ACOUSTIQUE" / "Data",
    output_dir=PROJECT_DIR / "audio",
    calibration_file=PROJECT_DIR / "audio" / "GTI_M36_V0.csv",
    # exclusion du bruit (None pour désactiver)
    nav_csv=MISSION_DIR / "APRES_MISSION" / "NAV" / "nav26.csv",
    noise_history_csv=MISSION_DIR / "APRES_MISSION" / "NAV" / "seaexplorer_noise_history.csv",
    resample_fs=None,  # ex. 2000 pour rééchantillonner à 2 kHz
    dc_subtract=True,
    sensitivity_db=-200.2,  # hydrophone seul
    preamp_gain=25.5,
    freq_calibration_max_hz=60,
    first=None,
    last=None,  # None, None pour tout traiter
    welch=False,
    spectrogram=False,
    spectrum=False,
    audio_export=True,
    plot_spectrogram=False,
)

cfgs_phase = [
    WorkflowConfig(
        **common,
        begin=pd.Timestamp(begin, tz="UTC"),
        end=pd.Timestamp(end, tz="UTC"),
        nav_ascent=ascent,
        nav_descent=descent,
        speed_interval=None
    )
    for i, (begin, end) in enumerate(PHASES)
    for ascent, descent in [(True, False), (False, True)]
]

cfgs_speed = [
    WorkflowConfig(
        **common,
        begin=pd.Timestamp("2026-02-10 06:10:00", tz="UTC"),
        end=pd.Timestamp("2026-02-18 23:00:00", tz="UTC"),
        nav_ascent=True,
        nav_descent=True,
        speed_interval=speed
    )
    for speed in SPEED_INTERVALS
]

# %%
if __name__ == "__main__":
    # phase_tags = []
    # for run_cfg in cfgs_phase:
    #     ads, sds, phase_tag = run_osekit_cfg(run_cfg)
    #     run_pypam_psd_analysis(run_cfg)
    #     phase_tags.append(phase_tag)

    for run_cfg in cfgs_speed:
        ads, sds, _ = run_osekit_cfg(run_cfg)
        run_pypam_psd_analysis(run_cfg)

    # # analyse des résultats par phase

    # ### plots ###
    # from scipy.signal import find_peaks
    # # # psd_hmb_data = xr.open_dataset(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\Resultats_PyPAM\100_1min_CleanAudio_96kHz_ascent_2026\PSD_hmd_480000nfft_0.5overlap.nc")
    # # # psd_hmb_data = xr.open_dataset(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\Resultats_PyPAM\PSD_hmd_all_audio_test_ascent_only.nc")
    # # psd_hmb_data = xr.open_dataset(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\Resultats_PyPAM\1000_1min_CleanAudio_96kHz_descent_2026\PSD_hmd_480000nfft_0.5overlap.nc")
    # fig1, axs1 = plt.subplots(2,3, constrained_layout=True)
    # axs1=axs1.flatten()
    # # fig2, axs2 = plt.subplots(2,3, constrained_layout=True)
    # # axs2=axs2.flatten()
    #
    # fig1.supxlabel("Frequency [Hz]")
    # fig1.supylabel("SPL [$dB re 1uPa^2/Hz$]")
    # for p, t_interval in enumerate(PHASES):
    #     for state in ("ascent","descent"):
    #         psd_hmd = xr.open_dataset(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\Resultats_PyPAM" + f"/{phase_tags[p]}_1min_CleanAudio_96kHz_{state}_2026/PSD_hmd_480000nfft_0.5overlap.nc")
    #         pypam.plots.plot_spectrum_median(
    #             psd_hmd,
    #             ax=axs1[p],
    #             show=False,
    #             log=True,
    #             data_var="millidecade_bands",
    #             frequency_coord="frequency_bins"
    #         )
    #         # plot peaks for descent only
    #         n_pks = 4 # number of peaks to detect
    #         if state == "descent":
    #             f_pks, _ = find_peaks(psd_hmd["millidecade_bands"].median(dim='id'),distance=10)
    #             axs1[p].scatter(psd_hmd["frequency"][f_pks[:n_pks]].values,
    #                        psd_hmd["millidecade_bands"].median(dim='id')[f_pks[:n_pks]].values, color="red")
    #             for f_id in f_pks[:n_pks]:
    #                 axs1[p].text(x=psd_hmd["frequency"][f_id],
    #                         y=psd_hmd["millidecade_bands"].median(dim='id')[f_id]+2,
    #                         s=f"{float(psd_hmd['frequency'][f_id].values):g} Hz",)
    #
    #     axs1[p].set_title(f"PHASE {p+1}")
    #     axs1[p].set_xlim(2.5,1000)
    #     axs1[p].set_ylim(60,140)
    #     axs1[p].set_ylabel(None)
    #     axs1[p].set_xlabel(None)
    #     ax = axs1[p]
    #     ax.set_axisbelow(True)
    #     ax.grid(
    #         True,
    #         which="major",
    #         axis="both",
    #         color="gray",
    #         linestyle="--",
    #         linewidth=0.7,
    #         alpha=0.7
    #     )
    #     ax.grid(
    #         True,
    #         which="minor",
    #         axis="x",
    #         color="gray",
    #         linestyle=":",
    #         linewidth=0.5,
    #         alpha=0.3
    #     )            # percentiles = [10, 50, 90]
    #         # spd = pypam.utils.compute_spd(
    #         #     psd_hmd, data_var="millidecade_bands", percentiles=percentiles, h=0.5,
    #         # )
    #         # pypam.plots.plot_spd(spd,
    #         #                      ax=axs2[p],
    #         #                      show=False)
    # plt.show()
    # analyse des résultats par vitesse
    # a compléter ...



    # # Plot PSD median with peaks detection
    #
    # f_pks, _ = find_peaks(psd_hmb_data["millidecade_bands"].median(dim='id'),distance=10)
    # fig, ax = plt.subplots()
    # pypam.plots.plot_spectrum_median(
    #     psd_hmb_data,
    #     ax=ax,
    #     show=False,
    #     log=False,
    #     data_var="millidecade_bands",
    #     frequency_coord="frequency_bins"
    # )
    # ax.scatter(psd_hmb_data["frequency"][f_pks[:7]].values, psd_hmb_data["millidecade_bands"].median(dim='id')[f_pks[:7]].values, color="red")
    # for f_id in f_pks[:7]:
    #     ax.text(x=psd_hmb_data["frequency"][f_id],
    #             y=psd_hmb_data["millidecade_bands"].median(dim='id')[f_id]+2,
    #             s=f"{float(psd_hmb_data['frequency'][f_id].values):g} Hz",)
    # ax.set_xlim(0,200)
    # ax.grid(True)
    # plt.show()
    #
    # # Plot the SPD with percentiles
    # # percentiles = [10, 50, 90]
    # spd = pypam.utils.compute_spd(
    #     psd_hmb_data, data_var="millidecade_bands", percentiles=percentiles, h=0.5,
    # )
    # #
    # # pypam.plots.plot_spd(spd)

