"""
Glider audio preprocessing and spectral analysis workflow.

This module provides tools to preprocess acoustic recordings collected by
an autonomous underwater glider, identify and remove noisy time intervals,
select valid navigation episodes, and perform spectral analysis.

Main inputs
-----------
- Audio recordings (WAV): acoustic data acquired by the glider hydrophone.
- Navigation data (CSV): timestamps, navigation states, depth, pitch, and
  other navigation parameters.
- Pilot noise history (CSV): timestamps of ballast, angular and linear
  control operations.
- Calibration data (CSV, optional): frequency-dependent hydrophone
  sensitivity correction.

Main outputs
------------
Depending on the configuration, the workflow can generate:
- Cleaned and resampled WAV files.
- Audio metadata in JSON format.
- Welch power spectral density estimates and spectrum matrices (NPZ).
- Spectrograms (PNG).
- PyPAM hybrid millidecade PSD datasets (NetCDF).

Processing pipeline
-------------------
Audio preparation
    -> Pilot and navigation noise exclusion
    -> Navigation and speed-based selection
    -> Audio export and/or spectral analysis

Main components
---------------
config
    WorkflowConfig and campaign configuration.
nav
    Navigation episodes, noisy intervals and speed criteria.
cleaning
    AudioData cleaning and dataset filtering.
naming
    Output folder and file naming conventions.
pipelines
    OSEkit and PyPAM processing pipelines.
run_campaign
    Campaign configuration and workflow execution.

Data formats
------------

Navigation DataFrame
    Loaded from the navigation CSV file.

    Required columns:
    - Timestamp: pandas.Timestamp, timezone-aware (UTC).
    - NavState: navigation state (e.g. "Going up", "Going down").
    - Depth: depth in m, negative underwater.
    - Pitch: pitch angle in degrees.

    Additional columns required by compute_stw() or vertical_velocity()
    must also be present.

Navigation episodes DataFrame
    One row per valid navigation episode (Going up/down).

    Columns:
    - Beginning timestamps: episode start timestamp.
    - End timestamps: episode end timestamp.
    - NavState: navigation state.
    - Average STW: mean absolute speed through water (cm/s).
    - Average Pitch: mean absolute pitch angle (deg).
    - Average Vz: mean absolute vertical velocity (cm/s).

    Speed-related columns are computed when requested.

Noisy intervals DataFrame
    One row per time interval to exclude from acoustic processing.

    Columns:
    - Beginning timestamps: interval start timestamp.
    - End timestamps: interval end timestamp.

Speed parameters DataFrame
    One row per AudioData segment, indexed by its start timestamp.

    Columns:
    - stw: mean absolute speed through water (cm/s).
    - pitch: mean absolute pitch angle (deg).
    - vz: mean absolute vertical velocity (cm/s).
    - samples amount: number of navigation samples used for the estimates.

Minimal configuration example
------------------------------
>> cfg = WorkflowConfig(
...     audio_dir=Path("data/audio"),
...     output_dir=Path("results"),
...     nav_csv=Path("data/navigation.csv"),
...     audio_export=True,
...     resample_fs=500,
...     granularity="audiodata",
...     speed_criteria={"stw": (15, 30)},
... )

Glossary
--------
AudioData
    OSEkit object representing an audio segment over a defined time interval.

Episode
    Continuous navigation interval during which the glider remains in
    a valid navigation state (ascending or descending).

Noisy interval
    Time interval excluded from the acoustic analysis because of pilot
    activity or invalid navigation conditions.

Granularity
    Temporal scale at which speed criteria are evaluated:
    either over an entire navigation episode or over individual AudioData
    segments.

Speed criteria
    Minimum and maximum bounds applied to absolute speed-related
    parameters: speed through water (STW), pitch and vertical velocity (Vz).
"""


# %%
from __future__ import annotations
from collections.abc import Sequence
import copy

from dataclasses import dataclass, field
# from os import mkdir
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
import xarray as xr

# from src.glider_psd_analysis.nav_analysis_workflow import compute_stw, vertical_velocity

INTERVAL_COLUMNS = ["Beginning timestamps", "End timestamps"]
SPEED_KEYS = ("stw", "pitch", "vz")
EPISODE_COLUMNS = {"stw": "Average STW", "pitch": "Average Pitch", "vz": "Average Vz"}
SPEED_UNITS = {"stw": "cm.s-1", "pitch": "deg", "vz": "cm.s-1"}

def within(x, lo: float, hi: float):
    """Test sur l'intervalle semi-ouvert [lo, hi[ (scalaire ou Series)."""
    return (x >= lo) & (x < hi)

# %%
######################## PARAMÈTRES (structure) ########################
@dataclass
class WorkflowConfig:
    """
      Configuration parameters for the glider audio processing workflow.

      This class centralizes input/output paths, audio preprocessing settings,
      calibration parameters, noise exclusion criteria and spectral analysis
      options.

      Attributes
      ----------
      Input and output
      ----------------
      audio_dir : Path
          Root directory containing the raw audio recordings.
      output_dir : Path
          Root directory where processed data and analysis results are saved.
      audio_extensions : tuple of str, default=(".wav",)
          File extensions considered when searching for audio recordings.
      strptime_format : str, default="%y%m%d_%H%M%S"
          Timestamp format used to extract recording dates from filenames.
      timezone : str, default="UTC"
          Timezone associated with timestamps extracted from audio filenames.
      data_duration : pandas.Timedelta, default=1 minute
          Duration of each AudioData segment.
      begin, end : pandas.Timestamp or None, default=None
          Optional time boundaries of the processing period.
          Timestamps must be timezone-aware. If None, the corresponding
          boundary is inferred from the available audio files.
      campaign_year : str, default="2026"
          Campaign year used in output folder names.
      first, last : int or None, default=None
          Indices defining the AudioData subset to process after cleaning.
          The interval follows Python slicing conventions: [first, last).

      Calibration
      -----------
      calibration_file : Path or None, default=None
          Hydrophone frequency calibration file used by PyPAM.
      freq_calibration_max_hz : float or None, default=100.0
          Maximum frequency (Hz) up to which frequency-dependent calibration
          is applied. If None, correction is applied over the entire frequency
          range.
      sensitivity_db : float, default=-200.2
          Hydrophone sensitivity in dB re 1 V/µPa, excluding preamplifier gain.
      preamp_gain : float, default=25.5
          Preamplifier gain in dB.
      adc_voltage : float, default=2.5
          ADC full-scale voltage in V (peak-to-peak voltage is 2 * adc_voltage).

      Audio preprocessing
      -------------------
      resample_fs : float or None, default=None
          Target sampling frequency in Hz. If None, the original sampling
          frequency is preserved.
      resample_quality : str, default="MQ"
          SOXR resampling quality preset, used for both upsampling and
          downsampling.
      normalization : Normalization, default=Normalization.RAW
          Audio normalization mode used by OSEkit.

      Noise exclusion and navigation
      ------------------------------
      nav_csv : Path or None, default=None
          Navigation data CSV file. If None, navigation-based exclusion
          and speed filtering are disabled.
      noise_history_csv : Path or None, default=None
          Pilot noise history CSV file. If None, pilot activity is not used
          for noise exclusion.
      nav_depth_limit : float, default=100.0
          Minimum absolute depth in m required for a navigation episode
          to be considered valid. Depth is chosen to be negative underwater, so valid
          samples satisfy Depth < -nav_depth_limit. #todo inverser le signe de depth (plus logique?)
      nav_ascent, nav_descent : bool, default=True
          Whether ascending and descending navigation episodes are retained.
      speed_criteria : dict, default={"stw": None, "pitch": None, "vz": None} #todo ajouter ballast
          Optional minimum and maximum bounds for speed-related parameters.
          Supported keys are "stw", "pitch" and "vz".
          Values are expressed as (lower_bound, upper_bound), with:
          - stw: speed through water in cm/s;
          - pitch: absolute pitch angle in degrees;
          - vz: absolute vertical velocity in cm/s.
          None means that the corresponding criterion is disabled.
      granularity : {"episode", "audiodata"}, default="episode" # todo renommer episode différement (trop ambigue)
          Temporal scale used to evaluate speed criteria:
          - "episode": mean values are computed over each navigation episode.
          - "audiodata": mean values are computed over each AudioData segment.
      pilot_delay_s : float, default=6.0
          Pilot noise interval correction delay in seconds.
      min_duration_s : float or None, default=None
          Minimum navigation episode duration in seconds. If None, the
          minimum duration is inferred from the navigation sampling interval.
      pilot_noise_min_duration_s : float, default=10.0
          Minimum duration in seconds imposed on pilot noise intervals.
      min_populated_ratio : float, default=0.9
          Minimum fraction of valid audio samples required to retain an
          AudioData segment after cleaning.

      OSEkit spectral analysis
      -----------------------
      audio_export : bool, default=False
          Whether cleaned audio segments are exported as WAV files.
      audio_subtype : str or None, default=None
          WAV encoding subtype. None selects the OSEkit default (PCM 16-bit). #todo parler de subtype audio dans osekit avec Gaut
      welch : bool, default=False
          Whether Welch PSD estimates are exported as NPZ files.
      spectrogram : bool, default=False
          Whether spectrograms are exported as PNG files.
      spectrum : bool, default=False
          Whether spectrum matrices are exported as NPZ files.
      plot_spectrogram : bool, default=False
          Whether selected spectrograms are displayed.
      start_plot : int, default=0
          Index of the first spectrogram to display.
      stop_plot : int or None, default=None
          Index after the last spectrogram to display.
# todo ranger les deux prochains paramètres autrement, ils ne sont pas inhérents QUE à l'analyse spectrale osekit (pypam aussi). Possibilité de faire une catégorie qui réunie tous les paramètre vrai/faux qui dictent les actions a faire dans le pipline. Et de réunir le reste dans une catégorie anallyse spectrale commune (osekit et pypam)

      win_duration_s : float, default=1.0
          Spectral analysis window duration in seconds.
      overlap : float, default=0.0
          Fractional overlap between consecutive FFT windows.
          Must be 0.5 when Welch export is enabled, according to the
          OSEkit Welch processing convention.

      PyPAM spectral analysis
      ----------------------
      psd_pypam : bool, default=False
          Whether PyPAM hybrid millidecade PSD analysis is performed.
          Requires audio_export=True.
      bin_overlap : float, default=0.0
          Fractional overlap between consecutive PyPAM analysis bins.
      dc_subtract : bool, default=False
          Whether the DC component is removed before spectral analysis.
      bandwidth : list of float or None, default=None
          Frequency band limits in Hz used for PyPAM analysis.
          If None, the band extends from 1 Hz to the Nyquist frequency.

      Notes
      -----
      The total sensitivity used by OSEkit is computed from the hydrophone
      sensitivity, preamplifier gain and ADC voltage. The sensitivity mentionned in TRAC
      is the sum of preamplifier and hydrophone sensitivity but in order to use it in PyPAM
      for frequency dependant calibration one needs to put sensitivity_db equal to the linear
      state value in the calibration file and deduce the corresponding preamplifier sensitivity.

      The raw and output sampling frequencies are determined from the first audio
      file of the campaign and resampling settings, respectively.
      """

    # --- Input and output ---
    audio_dir: Path
    output_dir: Path
    audio_extensions: tuple[str, ...] = (".wav",)
    strptime_format: str = r"%y%m%d_%H%M%S"
    timezone: str = "UTC"
    data_duration: pd.Timedelta = pd.Timedelta(minutes=1)
    begin: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    campaign_year: str = "2026"
    first: int | None = None
    last: int | None = None

    # --- Calibration ---
    calibration_file: Path | None = None
    freq_calibration_max_hz: float | None = 100.0
    sensitivity_db: float = -200.2
    preamp_gain: float = 25.5
    adc_voltage: float = 2.5

    # --- Audio preprocessing  ---
    resample_fs: float | None = None  # None -> pas de rééchantillonnage
    resample_quality: str = "MQ"  # preset soxr (up et down)
    normalization: Normalization = Normalization.RAW

    # --- Noise exclusion and navigation ---
    nav_csv: Path | None = None
    noise_history_csv: Path | None = None
    nav_depth_limit: float = 100.0  # profondeur en m, positive = sous l'eau et inversement
    nav_ascent: bool = True
    nav_descent: bool = True
    speed_criteria: dict = field(default_factory=lambda: dict(stw=None, pitch=None, vz=None))
    granularity: str = "episode"
    #todo mettre ces valeurs en timedelta et retirer le "_s"
    pilot_delay_s: float = 6.0
    min_duration_s: float | None = None
    pilot_noise_min_duration_s: float = 10.0
    min_populated_ratio: float = 0.9

    # --- OSEkit spectral analysis ---
    audio_export: bool = False
    audio_subtype: str | None = None
    welch: bool = False
    spectrogram: bool = False
    spectrum: bool = False
    plot_spectrogram: bool = False
    start_plot: int = 0
    stop_plot: int = None
    win_duration_s: float = 1.0
    overlap: float = 0.0

    # --- PyPAM spectral analysis ---
    psd_pypam: bool = False
    bin_overlap: float = 0.0
    dc_subtract: bool = False
    bandwidth: list[float] | None = None # todo: bug pypam ?


    @cached_property
    def raw_fs(self) -> float:
        """Fréquence d'échantillonnage des audios bruts (lue dans le 1er fichier)."""
        first = next(
            (
                p for p in Path(self.audio_dir).rglob("*")
                if p.suffix.lower() in self.audio_extensions
            ),
            None,
        )
        if first is None:
            msg = f"Aucun fichier {self.audio_extensions} trouvé dans {self.audio_dir}"
            raise FileNotFoundError(msg)
        sample_rate, _, _ = afm.info(first)  # le premier argument de afm.info est la fréquence d'échantillonnage
        return sample_rate

    @cached_property
    def nav(self):
        """Création du DataFrame de nav a partir du fichier csv renseigné en config"""
        if self.nav_csv is None:
            raise ValueError("nav_csv must be set before reading navstate")
        nav_ = pd.read_csv(self.nav_csv, parse_dates=["Timestamp"])
        return nav_.sort_values("Timestamp").reset_index(drop=True)

    @property
    def navstate_tag(self):
        """Etat de navigation utile pour les fonctions de nommage"""
        return "all" if all([self.nav_ascent, self.nav_descent]) or self.nav_csv is None \
            else "ascent" if self.nav_ascent else "descent"

    @property
    def output_fs(self) -> float:
        """Fréquence d'échantillonnage des audios exportés."""
        return self.resample_fs if self.resample_fs is not None else self.raw_fs

    @property
    def nfft(self):
        """Calcul le nfft correspondant à win_duration_s optimal en termes de vitesse de calcul"""
        return next_fast_len(round(self.win_duration_s * self.output_fs), real=True)

    @property
    def spectral(self) -> bool:
        """True si la config demande de faire une analyse spectrale avec Osekit, sinon False"""
        return self.plot_spectrogram or self.welch or self.spectrogram or self.spectrum

    @property
    def end_to_end_db(self) -> float:
        """Calcul la sensibilité totale en db à partir des données de calibration de la config"""
        return 20 * np.log10(self.adc_voltage) - (self.sensitivity_db + self.preamp_gain)

    @property
    def phase_tag(self) -> str:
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

    @property
    def active_criteria(self) -> dict[str, list[float]]:
        """Seuls les critères renseignés (clé absente ou None = ignoré)."""
        return {k: v for k, v in self.speed_criteria.items() if v is not None}

    @property
    def speed_tag(self) -> str:
        return "_".join(
            f"{k}{lo}-{hi}{SPEED_UNITS[k]}"
            for k, (lo, hi) in self.active_criteria.items()
        )


    def __post_init__(self) -> None:
        """Validate configuration parameters and incompatible options."""

        # --- Time boundaries ---
        for name in ("begin", "end"):
            value = getattr(self, name)

            if value is not None:
                timestamp = pd.Timestamp(value)

                if timestamp.tz is None:
                    raise ValueError(
                        f"{name} must be timezone-aware. "
                        f"Received timezone-naive timestamp: {value!r}."
                    )

                setattr(self, name, timestamp)

        if self.begin is not None and self.end is not None:
            if self.begin >= self.end:
                raise ValueError(
                    f"'begin' must be earlier than 'end'. "
                    f"Received begin={self.begin}, end={self.end}."
                )

        # --- Speed criteria ---
        unknown = set(self.speed_criteria) - set(SPEED_KEYS)

        if unknown:
            raise ValueError(
                f"Unknown speed criteria: {sorted(unknown)}. "
                f"Allowed values are {SPEED_KEYS}."
            )

        for key, bounds in self.speed_criteria.items():
            if bounds is None:
                continue

            if len(bounds) != 2:
                raise ValueError(
                    f"Speed criterion '{key}' must contain exactly "
                    f"two values: (lower_bound, upper_bound)."
                )

            lo, hi = bounds

            if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
                raise ValueError(
                    f"Invalid bounds for '{key}': {bounds}. "
                    "Bounds must be finite and lower_bound < upper_bound."
                )

        # --- Granularity ---
        allowed_granularities = ("episode", "audiodata")

        if self.granularity not in allowed_granularities:
            raise ValueError(
                f"Invalid granularity: {self.granularity!r}. "
                f"Expected one of {allowed_granularities}."
            )

        # --- Navigation ---
        if self.active_criteria and self.nav_csv is None:
            raise ValueError(
                "'nav_csv' is required when speed criteria are enabled."
            )

        if self.nav_csv is not None and not (self.nav_ascent or self.nav_descent):
            raise ValueError(
                "At least one navigation state must be enabled: "
                "'nav_ascent' or 'nav_descent'."
            )

        # --- Spectral analysis ---
        if self.psd_pypam and not self.audio_export:
            raise ValueError(
                "'psd_pypam=True' requires 'audio_export=True' "
                "because PyPAM reads the exported WAV files."
            )

        if not 0 <= self.overlap < 1:
            raise ValueError(
                f"'overlap' must be in [0, 1). Received {self.overlap}."
            )

        if not 0 <= self.bin_overlap < 1:
            raise ValueError(
                f"'bin_overlap' must be in [0, 1). "
                f"Received {self.bin_overlap}."
            )

        # --- Durations and ratios ---
        if self.data_duration <= pd.Timedelta(0):
            raise ValueError("'data_duration' must be strictly positive.")

        if self.win_duration_s <= 0:
            raise ValueError("'win_duration_s' must be strictly positive.")

        if not 0 <= self.min_populated_ratio <= 1:
            raise ValueError(
                "'min_populated_ratio' must be between 0 and 1."
            )

        if self.first is not None and self.first < 0:
            raise ValueError("'first' must be non-negative.")

        if self.last is not None and self.last < 0:
            raise ValueError("'last' must be non-negative.")

        if (
            self.first is not None
            and self.last is not None
            and self.first >= self.last
        ):
            raise ValueError("'first' must be strictly smaller than 'last'.")



# %%
######################## FONCTIONS QUI ANALYSENT DES EPISODES DE NAVIGATION ########################

def get_pilot_noise(noise_hist: pd.DataFrame) -> pd.DataFrame:
    """Intervalles de bruit du pilote (Ballast / Angular / Linear non nuls)."""
    noise_hist = noise_hist.sort_values("Timestamp").copy()
    assert not noise_hist.empty, "Le fichier csv d'historique des bruits de pilotage doit être non vide"

    zeros_mask = (
        noise_hist[["Ballast", "Angular", "Linear"]] == 0
    ).all(axis=1)

    # Ignorer une éventuelle ligne de fin isolée au début
    if zeros_mask.iloc[0]:
        noise_hist = noise_hist.iloc[1:, :]
        zeros_mask = zeros_mask.iloc[1:]

    noise_episode = zeros_mask.cumsum() + 1
    noise_episode[zeros_mask] -= 1

    noise_hist = noise_hist.assign(episode_id=noise_episode)

    grouped = noise_hist.groupby("episode_id")["Timestamp"]

    return pd.DataFrame({
        INTERVAL_COLUMNS[0]: grouped.first(),
        INTERVAL_COLUMNS[1]: grouped.last(),
    }).reset_index(drop=True)


def select_episodes(
    episodes: pd.DataFrame,
    states: list[str],
    speed_criteria: dict | None = None,
    granularity: str | None = None,
) -> pd.DataFrame:
    """
    Épisodes à garder : bon état de navigation et, si demandé, bonne stw/pitch/vz.
    """
    selected = episodes[episodes["NavState"].isin(states)]
    if speed_criteria and granularity == "episode":
        for key, (lo, hi) in speed_criteria.items():
            selected = selected[within(selected[EPISODE_COLUMNS[key]], lo, hi)]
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

def get_nav_episodes(
    nav: pd.DataFrame,
    depth_lim: float = 50,
    min_duration_s: float | None = None,
    with_spd_criteria: bool = True
) -> pd.DataFrame:
    """Distinction des épidsode de navigation valide (going up / going down et < -depth_lim)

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
    if with_spd_criteria:
        nav_episodes = get_episode_spd_criteria(nav, nav_episodes)
    return nav_episodes

def get_episode_spd_criteria(nav, nav_ep):
    nav = nav.sort_values("Timestamp").copy()
    rows = [
        compute_speed_params(nav, b, e)[:3]
        for b, e in zip(nav_ep[INTERVAL_COLUMNS[0]], nav_ep[INTERVAL_COLUMNS[1]])
    ]
    cols = [EPISODE_COLUMNS[k] for k in SPEED_KEYS]
    nav_ep[cols] = np.array(rows).reshape(-1, 3)
    return nav_ep

def compute_speed_params(
    nav,
    begin: pd.Timestamp,
    end: pd.Timestamp,
    ):
    """
    Calcul les paramètres de vitesse : stw, vz et pitch associé à l'épisode de navigation compris
    entre begin et end.
    """
    timestamps = nav["Timestamp"]

    i_begin = timestamps.searchsorted(begin, side="right")
    i_end = timestamps.searchsorted(end, side="left")
    nav_ep = nav.iloc[i_begin:i_end]

    # ###TEST###
    # print(
    #     f"AudioData : {begin} -> {end} | "
    #     f"indices nav : {i_begin}:{i_end} | "
    #     f"nav disponible : {nav['Timestamp'].iloc[0]} -> "
    #     f"{nav['Timestamp'].iloc[-1]}"
    # )
    # ###TEST###
    if nav_ep.empty:
        raise ValueError(
            f"Aucune donnée de navigation entre {begin} et {end} "
            f"(indices {i_begin}:{i_end})."
        )

    stw_ep = np.abs(compute_stw(nav_ep))
    pitch_ep = np.abs(nav_ep["Pitch"].to_numpy())
    vz_ep = np.abs(vertical_velocity(nav_ep))

    if np.isnan(np.mean(stw_ep)) or np.isnan(np.mean(pitch_ep)) or np.isnan(np.mean(vz_ep)):
        raise ValueError(
            f"Un paramètre de vitesse est calculé à NaN entre {begin} et {end}."
        )

    return np.mean(stw_ep), np.mean(pitch_ep), np.mean(vz_ep), len(nav_ep)

def get_nav_noise(
    nav: pd.DataFrame,
    begin: pd.Timestamp,
    end: pd.Timestamp,
    episodes: pd.DataFrame | None = None,
    depth_lim: float = 50,
    descent: bool = True,
    ascent: bool = True,
    speed_criteria: dict | None = None,
    min_duration_s: float | None = None,
    granularity: str | None = None,
) -> pd.DataFrame:
    """Intervalles bruyants de [begin, end] = tout ce qui n'est PAS un épisode retenu.

    Parameters
    ----------
    begin, end:
        Bornes de l'audio analysé (par exemple ads.begin, ads.end).
    episodes:
        Épisodes déjà calculés par get_nav_episodes. Permet de ne les calculer qu'une fois pour plusieurs configs.
    """
    assert ascent or descent, "Au moins un parmi ascent / descent doit être True"

    if episodes is None:
        episodes = get_nav_episodes(
            nav,
            depth_lim=depth_lim,
            min_duration_s=min_duration_s,
            with_spd_criteria=bool(speed_criteria) and granularity == "episode",
        )

    states = (["Going up"] if ascent else []) + (["Going down"] if descent else [])
    kept = select_episodes(episodes, states, speed_criteria, granularity)
    return complement_intervals(kept, begin, end)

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
    nav_episodes: pd.DataFrame,
    begin: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Concatène les intervalles bruyants issus de la nav et de l'historique pilote."""
    parts = []
    if cfg.filtering.nav_csv is not None:
        nav = cfg.filtering.nav
        parts.append(
            get_nav_noise(
                nav,
                episodes=nav_episodes,
                begin=begin,
                end=end,
                depth_lim=cfg.filtering.nav_depth_limit,
                descent=cfg.filtering.nav_descent,
                ascent=cfg.filtering.nav_ascent,
                speed_criteria=cfg.filtering.active_criteria,
                min_duration_s=cfg.filtering.min_duration_s,
                granularity=cfg.filtering.granularity
            ),
        )
    if cfg.filtering.noise_history_csv is not None:
        history = load_noise_history(cfg.filtering.noise_history_csv, begin=begin, end=end)
        pilot = get_pilot_noise(history)
        parts.append(
            delay_noise_intervals(
                pilot,
                delay_s=cfg.filtering.pilot_delay_s,
                duration_min_s=cfg.filtering.pilot_noise_min_duration_s,
            ),
        )
    if not parts:
        return pd.DataFrame(columns=INTERVAL_COLUMNS)
    return pd.concat(parts, axis=0, ignore_index=True)


# %%
######################## EXCLUSION DU BRUIT ########################
def delete_noise(noisy_intervals: pd.DataFrame,
                 ad: AudioData,
                 ) -> None:
    """Remplace (en place) les items bruyants de `ad` par des items vides.
    Si speed_criteria est précisé dans la config tous les audiodatas qui ne respectent pas les
    criètres de vitesse requis sont considérés comme bruyants.
    """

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
    cfg: WorkflowConfig,
    ads: AudioDataset,
    noisy_intervals: pd.DataFrame,
    min_populated_ratio: float,
) -> tuple[list[AudioData], pd.DataFrame]:
    """
    Exclut le bruit puis retire les data trop vides ne respectant pas les critères de la config.
    Retourne les data retirées et les valeurs des critères de vitesse.
    """
    criteria = cfg.filtering.active_criteria
    speed_params = np.full((len(ads.data), 4), np.nan)
    if not noisy_intervals.empty or criteria:
        for i, ad in enumerate(ads.data):
            if not noisy_intervals.empty:
                delete_noise(noisy_intervals, ad)
            if (criteria and cfg.filtering.granularity == "audiodata"
                    and ad.populated_ratio > min_populated_ratio):
                stw, pitch, vz, n = compute_speed_params(cfg.filtering.nav, ad.begin, ad.end)
                speed_params[i] = stw, pitch, vz, n
                values = dict(stw=stw, pitch=pitch, vz=vz)
                if not all(within(values[k], lo, hi) for k, (lo, hi) in criteria.items()):
                    ad.items = [AudioItem(file=None, begin=ad.begin, end=ad.end)]

    df_speed_params = pd.DataFrame(
        speed_params,
        index=[ad.begin for ad in ads.data],  # avant remove_empty_data
        columns=["stw", "pitch", "vz", "samples amount"],
    )
    return ads.remove_empty_data(threshold=min_populated_ratio), df_speed_params


# %%
######################## CONSTRUCTION DES DATASETS ########################
def build_audio_dataset(cfg: WorkflowConfig) -> AudioDataset:
    """Lit les fichiers audio et construit l'AudioDataset (reshapé, rééchantillonné)."""

    # Modification des configs de resample par défaut d'Osekit
    config.resample_quality_settings.update(
        downsample=cfg.preprocessing.resample_quality,
        upsample=cfg.preprocessing.resample_quality,
    )
    audio_files = sorted(
        p
        for p in Path(cfg.audio_dir).rglob("*")
        if p.suffix.lower() in cfg.preprocessing.audio_extensions
    )
    if not audio_files:
        msg = f"Aucun fichier {cfg.preprocessing.audio_extensions} trouvé dans {cfg.audio_dir}"
        raise FileNotFoundError(msg)

    afs = [
        AudioFile(path, strptime_format=cfg.preprocessing.strptime_format, timezone=cfg.preprocessing.timezone)
        for path in audio_files
    ]

    ads = AudioDataset.from_files(
        afs,
        begin=cfg.preprocessing.begin if cfg.preprocessing.begin is not None else min(af.begin for af in afs),
        end=cfg.preprocessing.end if cfg.preprocessing.end is not None else max(af.end for af in afs),
        data_duration=cfg.preprocessing.data_duration,
        instrument=Instrument(end_to_end_db=cfg.preprocessing.end_to_end_db),
        normalization=cfg.preprocessing.normalization,
    )

    if cfg.preprocessing.resample_fs is not None:
        ads.sample_rate = cfg.preprocessing.resample_fs
    return ads


def build_spectro_dataset(ads: AudioDataset, cfg: WorkflowConfig) -> SpectroDataset:
    """SpectroDataset (PSD) calculé depuis l'AudioDataset.
    """
    fs = ads.sample_rate
    win_size = cfg.nfft
    hop = int((1 - cfg.spectral.overlap) * win_size)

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

    start_idx, stop_idx = cfg.osekit.start_plot, cfg.osekit.stop_plot
    for i, sd in enumerate(sds.data[start_idx:stop_idx]):
        fig, ax = plt.subplots()
        sd.plot(ax=ax)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlabel("Time (m/%d %H:%M)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M:%S"))
    plt.show()



# %% ######################## EXPORTS ########################

OUTPUT_KINDS = {
    "audio": (("data", "audio"), "CleanAudio"),
    "psd_pypam": (("Resultats_PyPAM",), "CleanAudio"),
    "welch": (("processed",), "welch"),
    "spectrum": (("processed",), "spectrum"),
    "spectrogram": (("processed",), "spectrogram"),
    "audio_json": (("data", "json"), "infos")
}


def get_output_folder_name(cfg: WorkflowConfig, kind: str) -> Path:
    """Chemin de sortie de type `kind` (voir OUTPUT_KINDS).

    Fonction pure : elle ne crée aucun dossier. Les appelants font le `mkdir`
    au moment d'écrire
    """
    try:
        parent, label = OUTPUT_KINDS[kind]
    except KeyError:
        msg = f"kind doit être l'un de {sorted(OUTPUT_KINDS)}, reçu {kind!r}."
        raise ValueError(msg) from None

    minutes = int(cfg.preprocessing.data_duration.total_seconds() // 60)
    parts = [
        cfg.preprocessing.phase_tag,
        f"{minutes}min",
        label,
        f"{cfg.output_fs / 1e3:g}kHz",
    ]

    if kind != "audio_json":
        parts.extend([
            cfg.filtering.navstate_tag,
            cfg.filtering.speed_tag,
            cfg.filtering.granularity,
            str(cfg.preprocessing.campaign_year),
        ])
    else:
        parts.append(str(cfg.preprocessing.campaign_year))

    name = "_".join(part for part in parts if part)
    return Path(cfg.output_dir).joinpath(*parent, name)


def export_outputs(
    ads: AudioDataset,
    sds: SpectroDataset | None,
    cfg: WorkflowConfig,
) -> None:
    """Écrit les audios reshapés et les sorties spectrales si demandés."""

    # link=False : les sorties spectrales sont calculées depuis les données en mémoire
    # (flottantes), pas depuis les wav relus (PCM 16 bits par défaut).
    if cfg.pipeline.audio_export:
        ads.write(folder=get_output_folder_name(cfg, 'audio'), subtype=cfg.osekit.audio_subtype, link=False)

    if sds is None:
        return

    if cfg.pipeline.spectrum and cfg.pipeline.spectrogram:
        spectrogram_folder = get_output_folder_name(cfg, "spectrogram")
        spectrum_folder = get_output_folder_name(cfg, "spectrum")
        # Sx calculé une seule fois pour les deux sorties
        sds.save_all(
            spectrum_folder=spectrum_folder,
            spectrogram_folder=spectrogram_folder,
        )
    elif cfg.pipeline.spectrogram:
        spectrogram_folder = get_output_folder_name(cfg, "spectrogram")
        sds.save_spectrogram(folder=spectrogram_folder)
    elif cfg.pipeline.spectrum:
        spectrum_folder = get_output_folder_name(cfg, "spectrum")
        sds.write(folder=spectrum_folder)

    if cfg.pipeline.welch:
        welch_folder = get_output_folder_name(cfg, "welch")
        sds.write_welch(folder=welch_folder)

# def print_dataset_bounds(label: str, ads: AudioDataset, cfg: WorkflowConfig):
#     print(f"\n--- {label} ---")
#     print(f"cfg.preprocessing.begin / cfg.preprocessing.end : {cfg.preprocessing.begin} -> {cfg.preprocessing.end}")
#     print(f"ads.begin / ads.end : {ads.begin} -> {ads.end}")
#     print(f"1er AudioData       : {ads.data[0].begin} -> {ads.data[0].end}")
#     print(f"Dernier AudioData   : {ads.data[-1].begin} -> {ads.data[-1].end}")
# %%
######################## WORKFLOW ########################
def run_preprocessing(cfg: WorkflowConfig,
                      write_json: bool=False,
                      ) -> tuple[AudioDataset, pd.DataFrame]:
    """Execute le workflow de préparation des audios et de sélection des épisodes d'analyse valides
    Remarque : cette fonction ne s'éxecute qu'une fois en début de projet et ne demande à être reexecuté ssi les paramètres
    suivants de la config changent :
        - begin,end
        - data_duration, resample_fs
        - nav, depth_lim
        - end_to_end_db
    """
    ads_preprocessed = build_audio_dataset(cfg)

    print(f"{len(ads_preprocessed.data)} data de {cfg.preprocessing.data_duration} ; fs = {ads_preprocessed.sample_rate} Hz")
    if cfg.filtering.nav_csv is None:
        nav_episodes = None
    else:
        nav = cfg.filtering.nav
        nav_episodes = get_nav_episodes(
            nav,
            depth_lim=cfg.filtering.nav_depth_limit,
            min_duration_s=cfg.filtering.min_duration_s,
            with_spd_criteria=True,
        )
    if write_json:
        print(f"Writing JSON in folder : {get_output_folder_name(cfg, "audio_json")}")
        ads_preprocessed.write_json(folder=get_output_folder_name(cfg, "audio_json"))
    return ads_preprocessed, nav_episodes

# def run_osekit_noise_removal(
#     cfg: WorkflowConfig,
#     ads_preprocessed: AudioDataset,
#     nav_episodes: pd.DataFrame | None = None,
# ) -> tuple[AudioDataset,pd.DataFrame]:
#
#     ads_work = copy.deepcopy(ads_preprocessed)
#
#     noisy_intervals = build_noisy_intervals(
#         cfg,
#         nav_episodes,
#         begin=ads_work.begin,
#         end=ads_work.end,
#     )
#
#     removed_ads, df_speed_params = clean_dataset(
#         cfg,
#         ads_work,
#         noisy_intervals,
#         cfg.filtering.min_populated_ratio,
#     )
#
#     if not ads_work.data:
#         print("Aucune donnée ne satisfait les critères de nettoyage.")
#         return ads_work, df_speed_params
#
#     print(f"{len(removed_ads)} datas de {cfg.preprocessing.data_duration}min retirées au total")
#     ads_work.data = ads_work.data[cfg.preprocessing.first:cfg.preprocessing.last]
#
#     # création des spectrodata si la config le demande
#     sds_work = build_spectro_dataset(ads_work, cfg) if cfg.spectral else None
#
#     # export des audios ssi la config le demande
#     print(f"{len(ads_work.data)} data retenues pour l'export")
#     export_outputs(ads_work, sds_work, cfg)
#
#     return ads_work, df_speed_params
#
# def run_osekit_frequency_analysis(cfg: WorkflowConfig,ads: AudioDataset,) -> SpectroDataset:
#     assert cfg.spectral, "La configuration ne demande aucune analyse spectrale veuillez revoir les paramètres"
#     sds = build_spectro_dataset(ads, cfg)
#     export_outputs(ads, sds, cfg)
#     plot_spectro(sds=sds, cfg=cfg)
#     return sds


def run_osekit_pipeline(
        cfg: WorkflowConfig,
        ads_preprocessed: AudioDataset,
        nav_episodes: pd.DataFrame | None = None,
        ) -> tuple[AudioDataset, pd.DataFrame]:
    """
    Runs the steps of the osekit workflow (exept run_preprocessed) based on the configuration parameters
    :param cfg:
    :return:
    """
    ads_work = copy.deepcopy(ads_preprocessed)

    noisy_intervals = build_noisy_intervals(
        cfg,
        nav_episodes,
        begin=ads_work.begin,
        end=ads_work.end,
    )

    removed_ads, df_speed_params = clean_dataset(
        cfg,
        ads_work,
        noisy_intervals,
        cfg.filtering.min_populated_ratio,
    )

    if not ads_work.data:
        print("Aucune donnée ne satisfait les critères de nettoyage.")
        return ads_work, df_speed_params

    print(f"{len(removed_ads)} datas de {cfg.preprocessing.data_duration}min retirées au total")
    ads_work.data = ads_work.data[cfg.preprocessing.first:cfg.preprocessing.last]

    # création et plot des spectrodata si la config le demande
    sds_work = build_spectro_dataset(ads_work, cfg) if cfg.pipeline.run_spectral else None
    plot_spectro(sds=sds_work, cfg=cfg)

    # export des audios ssi la config le demande
    print(f"{len(ads_work.data)} data retenues pour l'export")
    export_outputs(ads_work, sds_work, cfg)
    return ads_work, df_speed_params

def run_pypam_psd_analysis(cfg: WorkflowConfig)-> None:
    """
    Execute le workflow d'analyse des spectres de puissance avec PyPAM
    """
    # Paramètres d'analyse
    assert cfg.pipeline.audio_export and cfg.pipeline.psd_pypam, "audio and psd_pypam must be True to run correctly"

    binsize = cfg.preprocessing.data_duration.total_seconds()
    # Dossier input
    audio_folder = get_output_folder_name(cfg, 'audio')
    output_folder = get_output_folder_name(cfg, "psd_pypam")

    if not audio_folder.exists():
        raise FileNotFoundError(f"Audio folder {audio_folder} not found")
    output_folder.mkdir(parents=True, exist_ok=True)

    # Déclarer le capteur
    hydrophone = pyhy.porpoise.Porpoise(
        name="PORPOISE",
        model="SN 348",
        serial_number=4,
        sensitivity=cfg.calibration.sensitivity_db,   # en dB re 1 V/µPa
        preamp_gain=cfg.calibration.preamp_gain,
        Vpp=cfg.calibration.adc_voltage*2,              # tension crête-à-crête de référence de l'ADC
        string_format="%Y_%m_%d_%H_%M_%S_%f%z",
        calibration_file=cfg.calibration.calibration_file,
    )

    # Initialiser l'analyse du dossier
    asa = pypam.ASA(
        hydrophone=hydrophone,
        folder_path=audio_folder,
        extension=".wav",
        include_dirs=False,
        binsize=binsize,
        bin_overlap=cfg.pypam.bin_overlap,
        nfft=cfg.nfft,
        fft_overlap=cfg.spectral.overlap,
        timezone="UTC",
        channel=0,
        dc_subtract=cfg.pypam.dc_subtract,
    )

    # Calculer les bandes hybrid millidecade
    psd_hmb = asa.hybrid_millidecade_bands(
        db=True,
        method="density",
        band=cfg.pypam.bandwidth if cfg.pypam.bandwidth is not None else [1,cfg.output_fs/2],
    )
    if cfg.calibration.calibration_file is not None:
        psd_hmb = apply_frequency_calibration(
            psd=psd_hmb,
            data_vars=('millidecade_bands','percentiles'),
            hydrophone=hydrophone,
            max_frequency=cfg.calibration.freq_calibration_max_hz,
        )
        print(f"Calibration fréquentielle appliquée jusqu'a {cfg.calibration.freq_calibration_max_hz} Hz.")
    else:
        print("Calibration fréquentielle non appliquée (pas de fichier de calibration).")

    psd_hmb = psd_hmb.assign_coords(
        datetime=pd.to_datetime(
            psd_hmb["datetime"].values, utc=True
        ).tz_localize(None)
    )

    # Sauvegarde et plot de la médiane
    psd_hmb.to_netcdf(output_folder / f"PSD_hmd_{cfg.nfft}nfft_{cfg.spectral.overlap}overlap.nc")

def run_tag(cfg: WorkflowConfig,
            folder_name: str = None,
            ):
    """
    Renvoie les noms des tags de phase ou de vitesse selon ce qu'éxecute la configuration. Possibilité de renvoyer
    le nom des fichiers écrits sur disque en renseignant le kind voulu.
    """
    output_folder = None
    if folder_name is not None:
        output_folder = get_output_folder_name(cfg, kind=folder_name)
    return cfg.preprocessing.phase_tag, cfg.filtering.speed_tag, cfg.filtering.navstate_tag, output_folder

# %%
######################## CHEMINS D'ACCES DE LA CAMPAGNE ########################

def run_config_dir(df_campaign: pd.DataFrame, year: str):  #todo changer en get_config_dir ?
    year_short = year[-2:]
    campaign_ = df_campaign.loc[df_campaign["year"] == year]

    mission_num = campaign_["mission_number"].iloc[0]
    MISSION_NAME = f"MISSION_{mission_num}_OHAGEODAMS_{year}"
    MISSION_DIR_ = Path(
        r"L:\acoustock\DATASETS\GLIDER\DATA") / MISSION_NAME
    AUDIO_PATH_ = Path("APRES_MISSION/SCIENCE/AUDIO")
    NAV_PATH_ = Path(f"APRES_MISSION/NAV/nav{year_short}.csv")
    return MISSION_DIR_, AUDIO_PATH_, NAV_PATH_

def read_campaign_info(csv_path: Path, year: str)-> dict:
    if not csv_path.exists():
        dico_campaign = dict(
            year=('2024','2025','2026'),
            mission_number=(58,60,62),
            begin_cpg=(pd.Timestamp("2024-02-24 10:00:00", tz="UTC"),pd.Timestamp("2025-01-19 00:10:00", tz="UTC"),pd.Timestamp("2026-02-10 06:10:00", tz="UTC")),
            end_cpg=(pd.Timestamp("2024-03-01 05:10:00", tz="UTC"),pd.Timestamp("2025-01-28 20:10:00", tz="UTC"),pd.Timestamp("2026-02-18 23:00:00", tz="UTC")),
        )
        df_campaign = pd.DataFrame(dico_campaign)
        df_campaign.to_csv(csv_path, index=False)
    else:
        print("Reading campaign infos from info_campaigns.csv file in folder")
        df_campaign = pd.read_csv(csv_path, dtype={"year": str})
        df_campaign["begin_cpg"] = pd.to_datetime(df_campaign["begin_cpg"], utc=True)
        df_campaign["end_cpg"] = pd.to_datetime(df_campaign["end_cpg"], utc=True)
    campaign = df_campaign.loc[df_campaign["year"] == year]

    return dict(mission_dir=run_config_dir(df_campaign, year)[0],
                audio_path=run_config_dir(df_campaign, year)[1],
                nav_path=run_config_dir(df_campaign, year)[2],
                campaign_ = df_campaign.loc[df_campaign["year"] == year],
                begin_cpg=campaign["begin_cpg"].iloc[0],
                end_cpg=campaign["end_cpg"].iloc[0])


# %%
if __name__ == "__main__":
    csv_path = Path(r"../../../../exports/info_campaigns.csv")
    year = input("Année de la campagne : ")
    PROJECT_DIR = Path(r"/")

    info_cpg = read_campaign_info(csv_path, year)
    MISSION_DIR = info_cpg["mission_dir"]
    AUDIO_PATH = info_cpg["audio_path"]
    NAV_PATH = info_cpg["nav_path"]
    begin_cpg = info_cpg["begin_cpg"]
    end_cpg = info_cpg["end_cpg"]
    # Phases de la campagne : (début, fin), en UTC
    PHASES = [
        ("2026-02-10 06:10:00", "2026-02-12 05:45:00"),
        ("2026-02-12 05:45:00", "2026-02-13 00:15:00"),
        ("2026-02-13 00:15:00", "2026-02-15 12:25:00"),
        ("2026-02-15 12:25:00", "2026-02-16 19:30:00"),
        ("2026-02-16 19:30:00", "2026-02-17 17:25:00"),
        ("2026-02-17 17:25:00", "2026-02-18 23:00:00"),
    ]

    SPEED_INTERVALS = [[spd0,spd0+3] for spd0 in range(15,65,3) ]
    fs_rspl = 500 # Hz
    ovlp = 0.85 # in %
    window_duration = 1 # in s
    spectro_bool = True
    psd_pypam_bool = False
    audio_export_bool = False
    welch_bool = False
    spectrum_bool = False

    ### Paramètres communs à toutes les configs ###
    common = dict(
        audio_dir=MISSION_DIR / AUDIO_PATH,
        output_dir=PROJECT_DIR / "audio",
        calibration_file=PROJECT_DIR / "audio" / "GTI_M36_V0.csv",
        # exclusion du bruit (None pour désactiver)
        nav_csv=MISSION_DIR / NAV_PATH,
        noise_history_csv=MISSION_DIR / "APRES_MISSION" / "NAV" / "seaexplorer_noise_history.csv",
        campaign_year=year,
        dc_subtract=True,
        sensitivity_db=-200.2,  # hydrophone seul
        preamp_gain=25.5,
        freq_calibration_max_hz=60,
        first=None,
        last=None,  # None, None pour tout traiter
        min_populated_ratio=0.9,
        plot_spectrogram=False,
    )

    ### Setup Config ###
    # Utiliser cette config pour verifier la validité des spectro utilisées pour l'analyse
    cfg_verif = WorkflowConfig(
                    **common,
                    begin=begin_cpg,
                    end=end_cpg,
                    nav_ascent=True,
                    nav_descent=True,
                    resample_fs=fs_rspl,  # ex. 2000 pour rééchantillonner à 2 kHz
                    overlap=ovlp,
                    win_duration_s=window_duration,
                    granularity="audiodata",
                    welch=welch_bool,
                    spectrogram=spectro_bool,
                    spectrum=spectrum_bool,
                    psd_pypam=psd_pypam_bool,
                    audio_export=audio_export_bool,
                )

    # Utiliser cette config pour analyse la campagne par phase
    cfgs_phase = [
        WorkflowConfig(
            **common,
            begin=pd.Timestamp(begin, tz="UTC"),
            end=pd.Timestamp(end, tz="UTC"),
            nav_ascent=ascent,
            nav_descent=descent,
        )
        for i, (begin, end) in enumerate(PHASES)
        for ascent, descent in [(True, False), (False, True)]
    ]

    ####################################### Execution des configs ######################################################
    job = input("Choisissez la config (verif, speed ou phase): ")   # "verif" ou "phase"
    if job == "verif":
        ### Run verification de spectro ###
        ads_preprocessed_, nav_epi = run_preprocessing(
            cfg_verif,
        )
        ads_clean, _ = run_osekit_noise_removal(
            cfg_verif,
            ads_preprocessed_,
            nav_epi,
        )

    elif job == "phase":
        ads_preprocessed_, nav_epi = run_preprocessing(
            cfgs_phase[0],
        )
        for run_cfg in cfgs_phase:
            ads_clean, _ = run_osekit_noise_removal(
                run_cfg,
                ads_preprocessed_,
                nav_epi,
            )
            if run_cfg.pipeline.psd_pypam:
                run_pypam_psd_analysis(run_cfg)



