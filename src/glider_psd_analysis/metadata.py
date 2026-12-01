from __future__ import annotations

import json
from pathlib import Path

from glider_psd_analysis.config import WorkflowConfig


PREPROCESSING_METADATA_VERSION = 1
NAV_EPISODES_ALGORITHM_VERSION = 1


def _file_info(path: Path | None) -> dict | None:
    """Return basic source-file information for provenance and cache validation."""
    if path is None:
        return None

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    stat = path.stat()

    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "modified_time_ns": stat.st_mtime_ns,
    }


def build_preprocessing_metadata(cfg: WorkflowConfig) -> dict:
    """Build metadata describing campaign-level preprocessing."""
    return {
        "metadata_version": PREPROCESSING_METADATA_VERSION,
        "campaign": {
            "year": cfg.campaign_year,
            "audio_source": str(Path(cfg.audio_dir).resolve()),
            "navigation_source": _file_info(cfg.nav_csv),
        },
        "audio": {
            "begin": None if cfg.begin is None else cfg.begin.isoformat(),
            "end": None if cfg.end is None else cfg.end.isoformat(),
            "data_duration_s": cfg.data_duration.total_seconds(),
            "raw_fs_hz": cfg.raw_fs,
            "output_fs_hz": cfg.output_fs,
            "resample_quality": cfg.resample_quality,
            "normalization": str(cfg.normalization),
            "calibration": {
                "sensitivity_db": cfg.sensitivity_db,
                "preamp_gain_db": cfg.preamp_gain,
                "adc_voltage_v": cfg.adc_voltage,
            },
        },
        "navigation_episodes": {
            "algorithm_version": NAV_EPISODES_ALGORITHM_VERSION,
            "depth_limit_m": cfg.nav_depth_limit,
            "min_duration_s": cfg.min_duration_s,
            "speed_parameters": ["stw", "pitch", "vz", "ballast"],
        },
    }

def build_nav_episodes_metadata(cfg: WorkflowConfig) -> dict:
    """Build metadata used to validate the navigation episodes cache."""
    return {
        "algorithm_version": NAV_EPISODES_ALGORITHM_VERSION,
        "navigation_source": _file_info(cfg.nav_csv),
        "depth_limit_m": cfg.nav_depth_limit,
        "min_duration_s": cfg.min_duration_s,
        "speed_parameters": ["stw", "pitch", "vz", "ballast"],
    }

def is_nav_episodes_cache_valid(
    metadata_path: Path,
    cfg: WorkflowConfig,
) -> bool:
    """Check whether cached navigation episodes match the current configuration."""
    if not metadata_path.exists():
        return False

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    cached = metadata.get("navigation_episodes")
    expected = build_nav_episodes_metadata(cfg)

    return cached == expected

def write_metadata(metadata: dict, path: Path) -> None:
    """Write metadata to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)