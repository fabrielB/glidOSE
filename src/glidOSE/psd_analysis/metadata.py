from __future__ import annotations

import hashlib
import json

from pathlib import Path
import pandas as pd
import numpy as np
from glidOSE.psd_analysis.config import WorkflowConfig
from glidOSE.psd_analysis.naming import get_preprocessed_folder, get_output_folder_name

PREPROCESSING_METADATA_VERSION = 1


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
            "year": cfg.preprocessing.campaign_year,
            "audio_source": str(Path(cfg.audio_dir).resolve()),
        },
        "audio": {
            "begin": None if cfg.preprocessing.begin is None else cfg.preprocessing.begin.isoformat(),
            "end": None if cfg.preprocessing.end is None else cfg.preprocessing.end.isoformat(),
            "data_duration_s": cfg.preprocessing.data_duration.total_seconds(),
            "raw_fs_hz": cfg.raw_fs,
            "output_fs_hz": cfg.output_fs,
            "resample_quality": cfg.preprocessing.resample_quality,
            "normalization": cfg.preprocessing.normalization.value,
            "end_to_end_db": cfg.preprocessing.end_to_end_db,
        },
    }

def build_nav_episodes_metadata(cfg: WorkflowConfig) -> dict:
    """Build metadata used to validate the navigation episodes cache."""
    return {
        "navigation_source": _file_info(cfg.filtering.nav_csv),
        "depth_limit_m": cfg.filtering.nav_depth_limit,
        "min_duration_s": cfg.filtering.min_duration_s,
        "speed_parameters": ["stw", "pitch", "vz", "ballast"],
    }

def build_cleanaudio_metadata(
    cfg: WorkflowConfig,
    audio_counts: dict,
) -> dict:
    """Build metadata describing the clean audio cache."""

    return {
        "preprocessing_parent": str(
            get_preprocessed_folder(cfg) / "metadata.json"
        ),
        "cleaning_criteria": {
            "navstate": {
                "ascent": cfg.filtering.nav_ascent,
                "descent": cfg.filtering.nav_descent,
            },
            "pilotstate": cfg.filtering.nav_pilot_state,
            "speed_criteria": cfg.filtering.speed_criteria,
            "granularity": cfg.filtering.granularity,
        },
        "audio_subset": {
            "first": cfg.preprocessing.first,
            "last": cfg.preprocessing.last,
        },
        "audio_counts": audio_counts,
    }

def build_psdpypam_metadata(cfg: WorkflowConfig) -> dict:
    """Build metadata describing the psd run in pypamm (audio parent + spectral analysis parameters."""
    return {
        "audio_parent": str(
            get_output_folder_name(cfg,"audio") / "metadata.json"
        ),
        "spectral_params": {
            "window_duration": cfg.spectral.win_duration_s,
            "nfft": cfg.nfft,
            "overlap": cfg.spectral.overlap,
            # "band": "hybrid millidecade" # todo implémenter un nouveau paramètre pour choisir le type de bande fréquentielle utilisée.
        }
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

def is_audio_dataset_cache_valid(
    metadata_path: Path,
    ads_json_path: Path,
    cfg: WorkflowConfig,
) -> bool:
    if not ads_json_path.exists() or not metadata_path.exists():
        return False

    with ads_json_path.open("r", encoding="utf-8") as f:
        ads_metadata = json.load(f)
    with metadata_path.open("r", encoding="utf-8") as f:
        preprocess_metadata = json.load(f)

    data = ads_metadata.get("data", {})
    audio_metadata = preprocess_metadata.get("audio")

    if not data or not audio_metadata:
        return False

    # Expected values will be compared with the OSEkit metadata.
    try:
        first_data = next(iter(data.values()))
        last_data = next(reversed(data.values()))

        cached_begin = pd.to_datetime(first_data["begin"], utc=True)
        cached_end = pd.to_datetime(last_data["end"], utc=True)

    except (KeyError, ValueError, TypeError, StopIteration):
        return False

    if audio_metadata["resample_quality"] != cfg.preprocessing.resample_quality:
        return False
    # Step 1: Check campaign boundaries.
    if cached_begin >= cached_end:
        return False

    if cfg.preprocessing.begin is not None:
        if cached_begin != pd.to_datetime(cfg.preprocessing.begin, utc=True):
            return False

    if cfg.preprocessing.end is not None:
        if cached_end != pd.to_datetime(cfg.preprocessing.end, utc=True):
            return False

    if cfg.preprocessing.begin is None and cfg.preprocessing.end is None:
        if str(cached_begin.year) != str(cfg.preprocessing.campaign_year):
            return False

    # Step 2: Check valid data_duration on first data.
    cached_data_duration = (
            pd.to_datetime(first_data["end"], utc=True)
            - pd.to_datetime(first_data["begin"], utc=True)
    )

    if cached_data_duration != cfg.preprocessing.data_duration:
        return False

    # Step 3: Check valid resampling frequency on first data.
    if first_data["sample_rate"] != cfg.output_fs:
        return False

    # Step 4: Check valid end_to_end_db on first data.
    if not np.isclose(
            first_data["instrument"]["end_to_end_db"],
            cfg.preprocessing.end_to_end_db,
    ):
        return False

    # Step 5: Check valid normalization state on first data.
    if first_data["normalization"] != cfg.preprocessing.normalization.value:
        return False

    return True

def write_metadata(metadata: dict, path: Path) -> None:
    """Write metadata to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

def compute_metadata_hash(metadata: dict) -> str:
    """Compute a stable hash from metadata."""
    serialized = json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:8]

def find_matching_cache(
    root: Path,
    metadata: dict,
) -> Path | None:
    """Find a cache directory matching the requested metadata.

    Parameters
    ----------
    root : Path
        Root directory containing the cache directories.
    metadata : dict
        Metadata describing the requested configuration.

    Returns
    -------
    Path or None
        Matching cache directory, or None if no valid cache is found.
    """
    cache_id = compute_metadata_hash(metadata)
    cache_folder = root / cache_id
    metadata_path = cache_folder / "metadata.json"

    if not metadata_path.is_file():
        return None

    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            cached_metadata = json.load(file)
    except (json.JSONDecodeError, OSError):
        return None

    if cached_metadata != metadata:
        return None

    return cache_folder

