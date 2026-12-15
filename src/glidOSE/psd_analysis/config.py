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
    """Hydrophone, preamplifier and ADC calibration settings."""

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
    """Processing actions and output products requested from the pipeline."""

    audio_export: bool = False
    welch: bool = False
    spectrogram: bool = False
    spectrum: bool = False
    plot_spectrogram: bool = False
    psd_pypam: bool = False

    @property
    def spectral(self) -> bool:
        """Whether at least one spectral-analysis product is requested."""
        return self.welch or self.spectrogram or self.spectrum or self.plot_spectrogram


@dataclass
class OsekitData:
    """Settings specific to OSEkit audio export and spectral processing."""

    audio_subtype: str | None = None
    start_plot: int = 0
    stop_plot: int | None = None
    win_duration_s: float = 1.0
    overlap: float = 0.0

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

        if not np.isfinite(self.win_duration_s) or self.win_duration_s <= 0:
            raise ValueError("'win_duration_s' must be finite and strictly positive.")

        if not np.isfinite(self.overlap) or not 0 <= self.overlap < 1:
            raise ValueError(f"'overlap' must be in [0, 1). Received {self.overlap}.")


@dataclass
class PypamData:
    """Settings specific to PyPAM hybrid millidecade PSD analysis."""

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
    """Audio-file parsing, time selection, segmentation and resampling settings."""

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
    """Navigation, pilot-noise and audio-segment filtering settings."""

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
    """

    audio_dir: Path
    output_dir: Path
    export_folder_names: dict[str, str] = field(default_factory=dict)

    calibration: CalibrationData = field(default_factory=CalibrationData)
    pipeline: PipelineData = field(default_factory=PipelineData)
    osekit: OsekitData = field(default_factory=OsekitData)
    pypam: PypamData = field(default_factory=PypamData)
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
        if self.pipeline.psd_pypam and not self.pipeline.audio_export:
            raise ValueError(
                "'pipeline.psd_pypam=True' requires 'pipeline.audio_export=True' "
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
            round(self.osekit.win_duration_s * self.output_fs),
            real=True,
        )

    @property
    def phase_tag(self) -> str:
        """Convenience access to the preprocessing time/index identifier."""
        return self.preprocessing.phase_tag
