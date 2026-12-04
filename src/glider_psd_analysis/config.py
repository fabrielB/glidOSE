

# %%
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from functools import cached_property

import numpy as np
import pandas as pd
from scipy.fft import next_fast_len

from osekit.core import audio_file_manager as afm
from osekit.utils.audio import Normalization

SPEED_UNITS = {"stw": "cm.s-1", "pitch": "deg", "vz": "cm.s-1", "ballast": "mL"}
EXPORT_KEYS = {"audio", "processed", "psd_pypam"}
SPEED_KEYS = ("stw", "pitch", "vz", "ballast")
PILOT_KEYS = ("auto_all", "manual_all", "auto_ballast", "auto_pitch")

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
      pilot_state: str or None, default=None
          Either manual or automatic. Supported keys are "auto_all", "manual_all", "auto_ballast" and "auto_pitch".
      speed_criteria : dict, default={"stw": None, "pitch": None, "vz": None, "ballast": None}
          Optional minimum and maximum bounds for speed-related parameters.
          Supported keys are "stw", "pitch", "vz" and "ballast".
          Values are expressed as (lower_bound, upper_bound), with:
          - stw: speed through water in cm/s;
          - pitch: absolute pitch angle in degrees;
          - vz: absolute vertical velocity in cm/s.
          - ballast: absolute ballast in mL.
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
    export_folder_names: dict[str, str] = field(default_factory=dict)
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
    nav_pilot_state: str | None = None
    speed_criteria: dict[str, tuple[float, float] | None] = field(
        default_factory=lambda: dict(stw=None, pitch=None, vz=None, ballast=None)
    )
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
    stop_plot: int | None = None
    win_duration_s: float = 1.0
    overlap: float = 0.0

    # --- PyPAM spectral analysis ---
    psd_pypam: bool = False
    bin_overlap: float = 0.0
    dc_subtract: bool = False
    bandwidth: list[float] | None = None # todo: bug pypam ?


    @cached_property
    def raw_fs(self) -> float:
        """Raw audios'sampling frequency (read from the 1st file of the audio folder)."""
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
    def nav(self)-> pd.DataFrame:
        """Creation of the navigation DataFrame from the nav_csv dir attribute"""
        if self.nav_csv is None:
            raise ValueError("nav_csv must be set before reading navstate")
        nav_ = pd.read_csv(self.nav_csv, parse_dates=["Timestamp"])
        return nav_.sort_values("Timestamp").reset_index(drop=True)

    @property
    def navstate_tag(self):
        """State of navigation, useful for naming methods"""
        return "all" if all([self.nav_ascent, self.nav_descent]) or self.nav_csv is None \
            else "ascent" if self.nav_ascent else "descent"

    @property
    def pilot_state_tag(self):
        """State of pilot, useful for naming methods"""
        return "all" if self.nav_pilot_state is None or self.nav_csv is None \
            else self.nav_pilot_state

    @property
    def output_fs(self) -> float:
        """Sample frequency of exported audios."""
        return self.resample_fs if self.resample_fs is not None else self.raw_fs

    @property
    def nfft(self) -> int:
        """Calculation of optimal FFT length superior or equal to win_duration_s's corresponding sample length (computation speed wise)"""
        return next_fast_len(round(self.win_duration_s * self.output_fs), real=True)

    @property
    def spectral(self) -> bool:
        """True if Osekit spectral analysis is required by configuration attributes"""
        return self.plot_spectrogram or self.welch or self.spectrogram or self.spectrum

    @property
    def end_to_end_db(self) -> float:
        """Computation of total sensitivity in dB, based on calibration information."""
        return 20 * np.log10(self.adc_voltage) - (self.sensitivity_db + self.preamp_gain)

    @property
    def phase_tag(self) -> str:
        """Temporal phase id useful in file naming :
            - dates begin/end if informed in config,
            - index first/last if subset of clean dataset is asked,
        empty otherwise.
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
        """ONLY informed criteria as config attributes (absent key or None = ignored)."""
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
        # --- Export folders' name ---
        unknown = set(self.export_folder_names) - set(EXPORT_KEYS)

        if unknown:
            raise ValueError(
                f"Unknown export folder key: {sorted(unknown)}. "
                f"Allowed values are {EXPORT_KEYS}."
            )
        # Check that folder names are non-empty strings.
        invalid = {
            key: value
            for key, value in self.export_folder_names.items()
            if not isinstance(value, str) or not value.strip()
        }

        if invalid:
            raise ValueError(
                f"Export folder names must be non-empty strings. "
                f"Invalid entries: {invalid}."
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

        # --- Pilot state ---
        if (
                self.nav_pilot_state is not None
                and self.nav_pilot_state not in PILOT_KEYS
        ):
            raise ValueError(
                f"Unknown pilot state: {self.nav_pilot_state!r}. "
                f"Allowed values are {PILOT_KEYS}."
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

        if self.nav_pilot_state and self.nav_csv is None:
            raise ValueError(
                "'nav_csv' is required when pilot state selection is enabled."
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