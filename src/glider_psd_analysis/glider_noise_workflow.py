"""Workflow glider : exclusion du bruit, audio reshapé et analyse spectrale OSEkit.

Étapes :
    1. Lecture des fichiers audio -> AudioDataset de data de `data_duration`.
    2. (optionnel) Rééchantillonnage.
    3. (optionnel) Exclusion des intervalles bruyants (nav + historique du pilote).
    4. (optionnel) Sélection d'un sous-ensemble par indices.
    5. Export des audios reshapés.
    6. (optionnel) Analyse spectrale : welch, spectrogrammes, matrices npz.

Utilisation (PyCharm, mode cellule) : exécuter la cellule des imports/fonctions,
modifier la cellule PARAMÈTRES, puis exécuter `run(cfg)`.
"""

# %%
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from functools import cached_property

import matplotlib as mpl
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

    # --- Calibration (dB re 1V/µPa, tension pleine échelle de l'ADC en V) ---
    sensitivity_db: float = -174.7
    adc_voltage: float = 2.5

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
    nav_descent: bool = False
    pilot_delay_s: float = 6.0
    pilot_min_duration_s: float = 10.0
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
        return 20 * np.log10(self.adc_voltage) - self.sensitivity_db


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


def get_nav_noise(
    nav: pd.DataFrame,
    depth_lim: float = 50,
    descent: bool = True,
    ascent: bool = True,
) -> pd.DataFrame:
    """Intervalles situés ENTRE deux épisodes consécutifs de montée / descente.

    Parameters
    ----------
    nav: pd.DataFrame
        Paramètres de navigation (colonnes Timestamp, NavState, Depth).
    depth_lim: float
        Profondeur limite (m) : seuls les épisodes plus profonds sont retenus.
    descent, ascent: bool
        États "Going down" / "Going up" à retenir.
    """
    assert ascent or descent, "Au moins un parmi ascent / descent doit être True"

    nav = nav.sort_values("Timestamp").copy()

    states = []
    if ascent:
        states.append("Going up")
    if descent:
        states.append("Going down")

    # Identify valid rows
    valid = (
        nav["NavState"].isin(states)
        & (nav["Depth"] < -depth_lim)
    )

    # Start a new episode when validity changes, or the navigation state changes
    state_change = nav["NavState"] != nav["NavState"].shift()
    validity_change = valid != valid.shift()

    episode_start = state_change | validity_change
    episode_id = episode_start.cumsum()

    # Keep only valid rows and attach their episode IDs
    quiet_nav = nav.loc[valid].copy()
    quiet_nav["episode_id"] = episode_id.loc[valid]

    grouped = quiet_nav.groupby("episode_id")["Timestamp"]
    episode_ends = grouped.last()
    episode_starts = grouped.first()

    interval_starts = episode_ends.iloc[:-1].reset_index(drop=True)
    interval_ends = episode_starts.iloc[1:].reset_index(drop=True)

    return pd.DataFrame({
        INTERVAL_COLUMNS[0]: interval_starts,
        INTERVAL_COLUMNS[1]: interval_ends,
    })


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
    begin: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Concatène les intervalles bruyants issus de la nav et de l'historique pilote."""
    parts = []
    if cfg.nav_csv is not None:
        nav = pd.read_csv(cfg.nav_csv, parse_dates=["Timestamp"])
        parts.append(
            get_nav_noise(
                nav,
                depth_lim=cfg.nav_depth_limit,
                descent=cfg.nav_descent,
                ascent=cfg.nav_ascent,
            ),
        )
    if cfg.noise_history_csv is not None:
        history = load_noise_history(cfg.noise_history_csv, begin, end)
        pilot = get_pilot_noise(history)
        parts.append(
            delay_noise_intervals(
                pilot,
                delay_s=cfg.pilot_delay_s,
                duration_min_s=cfg.pilot_min_duration_s,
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

# %%
######################## EXPORTS ########################
def export_outputs(
    ads: AudioDataset,
    sds: SpectroDataset | None,
    cfg: WorkflowConfig,
) -> None:
    """Écrit les audios reshapés et les sorties spectrales si demandés."""
    out = Path(cfg.output_dir)

    # link=False : les sorties spectrales sont calculées depuis les données en mémoire
    # (flottantes), pas depuis les wav relus (PCM 16 bits par défaut).
    if cfg.audio_export:
        ads.write(folder=out / f"data/audio/{int(cfg.data_duration.total_seconds()/60)}min_clean_audio_{int(cfg.raw_fs / 1e3)}kHz", subtype=cfg.audio_subtype, link=False)

    if sds is None:
        return

    spectrum_folder = out / "processed/spectrum"
    spectrogram_folder = out / "processed/spectrogram"

    if cfg.spectrum and cfg.spectrogram:
        # Sx calculé une seule fois pour les deux sorties
        sds.save_all(
            spectrum_folder=spectrum_folder,
            spectrogram_folder=spectrogram_folder,
        )
    elif cfg.spectrogram:
        sds.save_spectrogram(folder=spectrogram_folder)
    elif cfg.spectrum:
        sds.write(folder=spectrum_folder)

    if cfg.welch:
        sds.write_welch(folder=out / f"processed/{ads.data_duration}min_welch_{ads.sample_rate}")


# %%
######################## WORKFLOW ########################
def run_osekit_cfg(cfg: WorkflowConfig) -> tuple[AudioDataset, SpectroDataset | None]:
    """Exécute le workflow de filtrage des audios de la campagne avec Osekit en se basant sur les paramètres de 'cfg'."""
    mpl.use("TkAgg")

    ads = build_audio_dataset(cfg)
    print(f"{len(ads.data)} data de {cfg.data_duration} ; fs = {ads.sample_rate} Hz")

    noisy_intervals = build_noisy_intervals(cfg, begin=ads.begin, end=ads.end)
    removed = clean_dataset(ads, noisy_intervals, cfg.min_populated_ratio)
    print(f"{len(removed)} data retirées (ratio non-vide <= {cfg.min_populated_ratio})")

    # sous-ensemble (indices relatifs au dataset nettoyé)
    ads.data = ads.data[cfg.first : cfg.last]
    print(f"{len(ads.data)} data retenues pour l'export")

    sds = build_spectro_dataset(ads, cfg) if cfg.spectral else None
    export_outputs(ads, sds, cfg)
    plot_spectro(sds=sds, cfg=cfg)
    # plot_psd(sds=sds, cfg=cfg) ## decommenter lorsque la fonction plot_psd() sera complétée.
    return ads, sds

def run_pypam_psd_analysis(cfg: WorkflowConfig)-> None:
    """
    Execute le workflow d'analyse des spectres de puissance avec PyPAM
    """
    # Paramètres d'analyse
    binsize = cfg.data_duration.total_seconds()
    nfft = cfg.nfft
    fft_overlap = cfg.overlap

    # Dossier input et output
    audio_folder = Path(cfg.output_dir) / f"data/audio/{int(cfg.data_duration.total_seconds()/60)}min_clean_audio_{int(cfg.output_fs/1e3)}kHz"
    output_folder = Path(cfg.output_dir) / "Resultats_PyPAM"
    output_folder.mkdir(parents=True, exist_ok=True)

    # Déclarer le capteur
    hydrophone = pyhy.porpoise.Porpoise(
        name="PORPOISE",
        model="SN 348",
        serial_number=4,
        sensitivity=cfg.sensitivity_db,   # en dB re 1 V/µPa
        preamp_gain=0.0,
        Vpp=5.0,              # tension crête-à-crête de référence de l'ADC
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
        bin_overlap=0,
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
    psd_hmb = psd_hmb.assign_coords(
        datetime=pd.to_datetime(
            psd_hmb["datetime"].values, utc=True
        ).tz_localize(None)
    )

    # Sauvegarde et plot de la médiane
    pypam.plots.plot_spectrum_median(
        psd_hmb, data_var="millidecade_bands", frequency_coord="frequency_bins"
    )
    psd_hmb.to_netcdf(output_folder / "PSD_hmd_all_audio_ascent26.nc")

# %%
######################## PARAMÈTRES (à modifier) ########################
cfg_ = WorkflowConfig(
    audio_dir=Path(
        r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026"
        r"\APRES_MISSION\ACOUSTIQUE\Data",
    ),
    output_dir=Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio"),
    calibration_file=Path(
        r"C:\Users\bremonga\AppData\Local\Temp\bremonga\mcrCache9.9\MANTA_0\MANTA"
        r"\calibrationinformation\hydrophones\GTI\GTI_M36_V0.csv",
    ),
    # exclusion du bruit (None pour désactiver)
    nav_csv=Path(
        r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026"
        r"\APRES_MISSION\NAV\nav26.csv",
    ),
    noise_history_csv=Path(
        r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026"
        r"\APRES_MISSION\NAV\seaexplorer_noise_history.csv",
    ),
    begin=pd.Timestamp("2026-02-10 06:10:00", tz="UTC"),
    end=pd.Timestamp("2026-02-18 23:00:00", tz="UTC"),
    resample_fs=None,  # ex. 2000 pour rééchantillonner à 2 kHz
    dc_subtract=True,
    first=None,
    last=None,  # None, None pour tout traiter
    welch=False,
    spectrogram=False,
    spectrum=False,
    audio_export=True,
    plot_spectrogram=False,
    # start_plot=15,
    # stop_plot=20
)

# %%
if __name__ == "__main__":
    # ads, sds = run_osekit_cfg(cfg)
    run_pypam_psd_analysis(cfg_)
    # workflow pypam à intégrer dans le workflow (temporairement ici...)


    # import xarray
    #
    # psd_hmb_campagne26 = xarray.open_dataset(r".\audio\Resultats_PyPAM\PSD_hmd_all_audio_test_ascent_only.nc")
    # # Plot the SPD with percentiles
    # percentiles = [10, 50, 90]
    # spd = pypam.utils.compute_spd(
    #     psd_hmb_campagne26, data_var="millidecade_bands", percentiles=percentiles, h=0.5,
    # )
    # pypam.plots.plot_spd(spd)

    # psd_hmb.to_netcdf(output_folder / "PSD_hmd_full_campagn26.nc")
