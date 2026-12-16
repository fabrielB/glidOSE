"""Configuration dataclasses for the glider audio-processing workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import next_fast_len

from osekit.core import audio_file_manager as afm
from osekit.utils.audio import Normalization


SPEED_UNITS = {
    "stw": "cm.s-1",
    "pitch": "deg",
    "vz": "cm.s-1",
    "ballast": "mL",
}
EXPORT_KEYS = {"audio", "processed", "psd_pypam"}
SPEED_KEYS = tuple(SPEED_UNITS)
PILOT_KEYS = ("auto_all", "manual_all", "auto_ballast", "auto_pitch")
GRANULARITIES = ("episode", "audiodata")


@dataclass
class CalibrationData:
    """
    Hydrophone, preamplifier and ADC calibration settings.

    Attributes
    ----------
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

    Notes
      -----
      The total sensitivity used by OSEkit is computed from the hydrophone
      sensitivity, preamplifier gain and ADC voltage. The sensitivity mentionned in TRAC
      is the sum of preamplifier and hydrophone sensitivity but in order to use it in PyPAM
      for frequency dependant calibration one needs to put sensitivity_db equal to the linear
      state value in the calibration file and deduce the corresponding preamplifier sensitivity.
    """

    calibration_file: Path | None = None
    freq_calibration_max_hz: float | None = 100.0
    sensitivity_db: float = -200.2
    preamp_gain: float = 25.5
    adc_voltage: float = 2.5

    def __post_init__(self) -> None:
        if self.calibration_file is not None:
            self.calibration_file = Path(self.calibration_file)

        if (
            self.freq_calibration_max_hz is not None
            and (
                not np.isfinite(self.freq_calibration_max_hz)
                or self.freq_calibration_max_hz <= 0
            )
        ):
            raise ValueError("'freq_calibration_max_hz' must be positive or None.")

        if not np.isfinite(self.sensitivity_db):
            raise ValueError("'sensitivity_db' must be finite.")

        if not np.isfinite(self.preamp_gain):
            raise ValueError("'preamp_gain' must be finite.")

        if not np.isfinite(self.adc_voltage) or self.adc_voltage <= 0:
            raise ValueError("'adc_voltage' must be finite and strictly positive.")

    @property
    def end_to_end_db(self) -> float:
        """Total sensitivity in dB, including preamplifier gain and ADC voltage."""
        return 20 * np.log10(self.adc_voltage) - (
            self.sensitivity_db + self.preamp_gain
        )


@dataclass
class PipelineData:
    """
    Processing actions and output products requested from the pipeline.

    Attributes
    ----------
    audio_export : bool, default=False
      Whether cleaned audio segments are exported as WAV files.
    run_welch : bool, default=False
      Whether Welch PSD estimates are exported as NPZ files.
    run_spectrogram : bool, default=False
      Whether spectrograms are exported as PNG files.
    run_spectrum : bool, default=False
      Whether spectrum matrices are exported as NPZ files.
    plot_spectrogram : bool, default=False
      Whether selected spectrograms are displayed.
    run_psd_pypam : bool, default=False
      Whether PyPAM hybrid millidecade PSD analysis is performed.
      Requires audio_export=True.
    """

    audio_export: bool = False
    run_welch: bool = False
    run_spectrogram: bool = False
    run_spectrum: bool = False
    plot_spectrogram: bool = False
    run_psd_pypam: bool = False

    @property
    def run_spectral(self) -> bool:
        """Whether at least one spectral-analysis product is requested."""
        return self.run_welch or self.run_spectrogram or self.run_spectrum or self.plot_spectrogram


@dataclass
class OsekitData:
    """Settings specific to OSEkit audio export plotting.

    Attributes
    ----------
    audio_subtype : str or None, default=None
      WAV encoding subtype. None selects the OSEkit default (PCM 16-bit). #todo parler de subtype audio dans osekit avec Gautier
    start_plot : int, default=0
      Index of the first spectrogram to display.
    stop_plot : int or None, default=None
      Index after the last spectrogram to display.
    """

    audio_subtype: str | None = None
    start_plot: int = 0
    stop_plot: int | None = None


    def __post_init__(self) -> None:
        if self.start_plot < 0:
            raise ValueError("'start_plot' must be non-negative.")

        if self.stop_plot is not None and self.stop_plot < 0:
            raise ValueError("'stop_plot' must be non-negative or None.")

        if (
            self.stop_plot is not None
            and self.start_plot >= self.stop_plot
        ):
            raise ValueError("'start_plot' must be strictly smaller than 'stop_plot'.")

@dataclass
class SpectralData:
    """Common settings for spectral analysis.

    Attributes
    ----------
    win_duration_s : float, default=1.0
        Spectral analysis window duration in seconds.
    overlap : float, default=0.0
        Fractional overlap between consecutive FFT windows.
    """

    win_duration_s: float = 1.0
    overlap: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.win_duration_s) or self.win_duration_s <= 0:
            raise ValueError(
                "'win_duration_s' must be finite and strictly positive."
            )

        if not np.isfinite(self.overlap) or not 0 <= self.overlap < 1:
            raise ValueError(
                f"'overlap' must be finite and in [0, 1). Received {self.overlap}."
            )

@dataclass
class PypamData:
    """
    Settings specific to PyPAM hybrid millidecade PSD analysis.

    Attributes
    ----------
    bin_overlap : float, default=0.0
        Fractional overlap between consecutive PyPAM psd analysis temporal bins.
        A temporal bin is the total duration over which the welch computation is performed
        (to obtain the PSD, averages of welchs over temporal bins is computed).
    dc_subtract : bool, default=False
        Whether the DC component is removed before spectral analysis.
    bandwidth : list of float or None, default=None
        Frequency band limits in Hz used for PyPAM analysis.
        If None, the band extends from 1 Hz to the Nyquist frequency.
    """

    bin_overlap: float = 0.0
    dc_subtract: bool = False
    bandwidth: list[float] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.bin_overlap) or not 0 <= self.bin_overlap < 1:
            raise ValueError(
                f"'bin_overlap' must be in [0, 1). Received {self.bin_overlap}."
            )

        if self.bandwidth is not None:
            if len(self.bandwidth) != 2:
                raise ValueError("'bandwidth' must contain exactly two frequency limits.")

            low, high = self.bandwidth
            if (
                not np.isfinite(low)
                or not np.isfinite(high)
                or low < 0
                or low >= high
            ):
                raise ValueError(
                    "'bandwidth' must contain finite limits satisfying 0 <= low < high."
                )


@dataclass
class PreprocessingData:
    """
    Audio-file parsing, time selection, segmentation and resampling settings.

    Attributes
    ----------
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
    resample_fs : float or None, default=None
        Target sampling frequency in Hz. If None, the original sampling
        frequency is preserved.
    resample_quality : str, default="MQ"
        SOXR resampling quality preset, used for both upsampling and
        downsampling.
    normalization : Normalization, default=Normalization.RAW
        Audio normalization mode used by OSEkit.
    """

    audio_extensions: tuple[str, ...] = (".wav",)
    strptime_format: str = r"%y%m%d_%H%M%S"
    timezone: str = "UTC"
    data_duration: pd.Timedelta = pd.Timedelta(minutes=1)
    begin: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    campaign_year: str = "2026"
    first: int | None = None
    last: int | None = None
    resample_fs: float | None = None
    resample_quality: str = "MQ"
    normalization: Normalization = Normalization.RAW

    def __post_init__(self) -> None:
        # Normalize time boundaries and ensure that they are timezone-aware.
        for name in ("begin", "end"):
            value = getattr(self, name)
            if value is None:
                continue

            timestamp = pd.Timestamp(value)
            if timestamp.tz is None:
                raise ValueError(
                    f"{name} must be timezone-aware. "
                    f"Received timezone-naive timestamp: {value!r}."
                )
            setattr(self, name, timestamp)

        if self.begin is not None and self.end is not None and self.begin >= self.end:
            raise ValueError(
                f"'begin' must be earlier than 'end'. "
                f"Received begin={self.begin}, end={self.end}."
            )

        if self.data_duration <= pd.Timedelta(0):
            raise ValueError("'data_duration' must be strictly positive.")

        if self.resample_fs is not None and (
            not np.isfinite(self.resample_fs) or self.resample_fs <= 0
        ):
            raise ValueError("'resample_fs' must be finite and strictly positive or None.")

        if not self.audio_extensions:
            raise ValueError("'audio_extensions' must contain at least one extension.")

        if self.first is not None and self.first < 0:
            raise ValueError("'first' must be non-negative.")

        if self.last is not None and self.last < 0:
            raise ValueError("'last' must be non-negative.")

        if self.first is not None and self.last is not None and self.first >= self.last:
            raise ValueError("'first' must be strictly smaller than 'last'.")

    @property
    def phase_tag(self) -> str:
        """Time-range and/or post-cleaning index range used in output names."""
        parts = []

        if self.begin is not None or self.end is not None:
            begin = (
                "start"
                if self.begin is None
                else f"{self.begin:%Y%m%dT%H%M%S}"
            )
            end = "end" if self.end is None else f"{self.end:%Y%m%dT%H%M%S}"
            parts.append(f"{begin}-{end}")

        if self.first is not None or self.last is not None:
            first = 0 if self.first is None else self.first
            last = "end" if self.last is None else self.last
            parts.append(f"idx{first}-{last}")

        return "_".join(parts)


@dataclass
class FilterData:
    """Navigation, pilot-noise and audio-segment filtering settings.

    Attributes
    ----------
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
    nav_pilot_state: str or None, default=None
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
    """

    nav_csv: Path | None = None
    noise_history_csv: Path | None = None
    nav_depth_limit: float = 100.0  # Depth is positive underwater.
    nav_ascent: bool = True
    nav_descent: bool = True
    nav_pilot_state: str | None = None
    speed_criteria: dict[str, tuple[float, float] | None] = field(
        default_factory=lambda: {
            "stw": None,
            "pitch": None,
            "vz": None,
            "ballast": None,
        }
    )
    granularity: str = "episode"
    pilot_delay_s: float = 6.0
    min_duration_s: float | None = None
    pilot_noise_min_duration_s: float = 10.0
    min_populated_ratio: float = 0.9

    def __post_init__(self) -> None:
        if self.nav_csv is not None:
            self.nav_csv = Path(self.nav_csv)

        if self.noise_history_csv is not None:
            self.noise_history_csv = Path(self.noise_history_csv)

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
                    f"Speed criterion '{key}' must contain exactly two values: "
                    "(lower_bound, upper_bound)."
                )

            low, high = bounds
            if (
                not np.isfinite(low)
                or not np.isfinite(high)
                or low >= high
            ):
                raise ValueError(
                    f"Invalid bounds for '{key}': {bounds}. "
                    "Bounds must be finite and lower_bound < upper_bound."
                )

        if self.nav_pilot_state is not None and self.nav_pilot_state not in PILOT_KEYS:
            raise ValueError(
                f"Unknown pilot state: {self.nav_pilot_state!r}. "
                f"Allowed values are {PILOT_KEYS}."
            )

        if self.granularity not in GRANULARITIES:
            raise ValueError(
                f"Invalid granularity: {self.granularity!r}. "
                f"Expected one of {GRANULARITIES}."
            )

        if not np.isfinite(self.nav_depth_limit) or self.nav_depth_limit < 0:
            raise ValueError("'nav_depth_limit' must be finite and non-negative.")

        if not (self.nav_ascent or self.nav_descent) and self.nav_csv is not None:
            raise ValueError(
                "At least one navigation state must be enabled: "
                "'nav_ascent' or 'nav_descent'."
            )

        if self.pilot_delay_s < 0:
            raise ValueError("'pilot_delay_s' must be non-negative.")

        if self.min_duration_s is not None and self.min_duration_s <= 0:
            raise ValueError("'min_duration_s' must be strictly positive or None.")

        if self.pilot_noise_min_duration_s < 0:
            raise ValueError("'pilot_noise_min_duration_s' must be non-negative.")

        if not 0 <= self.min_populated_ratio < 1:
            raise ValueError("'min_populated_ratio' must be between 0 and 1.")

        if (self.active_criteria or self.nav_pilot_state is not None) and self.nav_csv is None:
            raise ValueError(
                "'nav_csv' is required when speed criteria or pilot-state "
                "selection are enabled."
            )

    @cached_property
    def nav(self) -> pd.DataFrame:
        """Load and sort the navigation CSV by timestamp."""
        if self.nav_csv is None:
            raise ValueError("'nav_csv' must be set before loading navigation data.")

        nav = pd.read_csv(self.nav_csv, parse_dates=["Timestamp"])
        return nav.sort_values("Timestamp").reset_index(drop=True)

    @property
    def active_criteria(self) -> dict[str, tuple[float, float]]:
        """Return only speed criteria whose bounds have been provided."""
        return {
            key: bounds
            for key, bounds in self.speed_criteria.items()
            if bounds is not None
        }

    @property
    def navstate_tag(self) -> str:
        """Navigation state identifier used in output names."""
        if self.nav_csv is None or (self.nav_ascent and self.nav_descent):
            return "all"
        return "ascent" if self.nav_ascent else "descent"

    @property
    def pilot_state_tag(self) -> str:
        """Pilot state identifier used in output names."""
        return (
            "all"
            if self.nav_pilot_state is None or self.nav_csv is None
            else self.nav_pilot_state
        )

    @property
    def speed_tag(self) -> str:
        """Speed-criterion identifier used in output names."""
        return "_".join(
            f"{key}{low}-{high}{SPEED_UNITS[key]}"
            for key, (low, high) in self.active_criteria.items()
        )


@dataclass
class WorkflowConfig:
    """Top-level configuration for the glider audio-processing workflow.

    Each nested dataclass groups and validates settings for one part of the
    workflow. This class validates only dependencies between those groups.

    Attributes
    ----------
    audio_dir : Path
        Root directory containing the raw audio recordings.
    output_dir : Path
        Root directory where processed data and analysis results are saved.
    export_folder_names: dict[str, str], default=dict()
        Non-mandatory names of output folders. If empty default name is given
        (see `get_output_folder_name` in `glidose.psd_analysis.naming`).
    calibration, pipeline, osekit, pypam, preprocessing, filtering
        See subclass docstrings

    Notes
    -----
    The raw and output sampling frequencies are determined from the first audio
    file of the campaign and resampling settings, respectively.
    """

    audio_dir: Path
    output_dir: Path
    export_folder_names: dict[str, str] = field(default_factory=dict)

    calibration: CalibrationData = field(default_factory=CalibrationData)
    osekit: OsekitData = field(default_factory=OsekitData)
    pypam: PypamData = field(default_factory=PypamData)
    spectral: SpectralData = field(default_factory=SpectralData)

    pipeline: PipelineData = field(default_factory=PipelineData)
    preprocessing: PreprocessingData = field(default_factory=PreprocessingData)
    filtering: FilterData = field(default_factory=FilterData)

    def __post_init__(self) -> None:
        self.audio_dir = Path(self.audio_dir)
        self.output_dir = Path(self.output_dir)

        unknown = set(self.export_folder_names) - EXPORT_KEYS
        if unknown:
            raise ValueError(
                f"Unknown export folder key: {sorted(unknown)}. "
                f"Allowed values are {EXPORT_KEYS}."
            )

        invalid = {
            key: value
            for key, value in self.export_folder_names.items()
            if not isinstance(value, str) or not value.strip()
        }
        if invalid:
            raise ValueError(
                "Export folder names must be non-empty strings. "
                f"Invalid entries: {invalid}."
            )

        # PyPAM reads the WAV files exported by the audio-processing pipeline.
        if self.pipeline.run_psd_pypam and not self.pipeline.audio_export:
            raise ValueError(
                "'pipeline.run_psd_pypam=True' requires 'pipeline.audio_export=True' "
                "because PyPAM reads the exported WAV files."
            )

    @cached_property
    def raw_fs(self) -> float:
        """Sampling frequency read from the first raw audio file."""
        first_file = next(
            (
                path
                for path in self.audio_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower() in self.preprocessing.audio_extensions
            ),
            None,
        )
        if first_file is None:
            raise FileNotFoundError(
                f"No audio file with extensions "
                f"{self.preprocessing.audio_extensions} found in {self.audio_dir}."
            )

        sample_rate, _, _ = afm.info(first_file)
        return sample_rate

    @property
    def output_fs(self) -> float:
        """Sampling frequency of exported audio files."""
        return (
            self.preprocessing.resample_fs
            if self.preprocessing.resample_fs is not None
            else self.raw_fs
        )

    @property
    def nfft(self) -> int:
        """Fast FFT length for the configured analysis-window duration."""
        return next_fast_len(
            round(self.spectral.win_duration_s * self.output_fs),
            real=True,
        )

    @property
    def phase_tag(self) -> str:
        """Convenience access to the preprocessing time/index identifier."""
        return self.preprocessing.phase_tag
