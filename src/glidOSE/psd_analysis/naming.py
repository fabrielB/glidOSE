

from __future__ import annotations

from pathlib import Path
from glidOSE.psd_analysis.config import WorkflowConfig

OUTPUT_KINDS = {
    "audio": (("data", "audio"), "CleanAudio", "audio"),
    "psd_pypam": (("data", "pypam"), "PypamPSD", "psd_pypam"),
    "welch": (("data", "osekit_processed"), "welch", "processed"),
    "spectrum": (("data", "osekit_processed"), "spectrum", "processed"),
    "spectrogram": (("data", "osekit_processed"), "spectrogram", "processed"),
}

def get_output_folder_name(
    cfg: WorkflowConfig,
    kind: str,
) -> Path:
    """
    Return the output path corresponding to the given output kind.
    """
    try:
        parent, default_name, name_key = OUTPUT_KINDS[kind]
    except KeyError:
        msg = f"kind must be one of {sorted(OUTPUT_KINDS)}, received {kind!r}."
        raise ValueError(msg) from None
    default_name = '_'.join([default_name,cfg.filtering.speed_tag,cfg.filtering.navstate_tag,cfg.preprocessing.campaign_year]) \
        if any(value is not None for value in cfg.filtering.speed_criteria.values()) \
        else '_'.join([default_name,cfg.filtering.navstate_tag,cfg.preprocessing.campaign_year])
    name = cfg.export_folder_names.get(name_key) or default_name

    return Path(cfg.output_dir).joinpath(*parent, name)

def get_preprocessed_folder(cfg: WorkflowConfig) -> Path:
    """Return the campaign-level preprocessed data folder."""
    return Path(cfg.output_dir) / "data" / "preprocessed" / cfg.preprocessing.campaign_year

def get_preprocessed_cache_folder(
    cfg: WorkflowConfig,
    cache_id: str,
) -> Path:
    """Return the folder associated with a preprocessing cache."""
    return get_preprocessed_folder(cfg) / cache_id

def get_navigation_cache_folder(cfg: WorkflowConfig) -> Path:
    """Return the campaign-level navigation cache folder."""
    return get_preprocessed_folder(cfg) / "navigation"

def run_tag(cfg: WorkflowConfig,
            folder_name: str | None = None,
            ):
    #todo mettre cette fonction a jour si encore utile
    """
    Returns the various tags/folder names of the given configuration without running anything else.
    """
    output_folder = None
    if folder_name is not None:
        output_folder = get_output_folder_name(cfg, kind=folder_name)
    return cfg.preprocessing.phase_tag, cfg.filtering.speed_tag, cfg.filtering.navstate_tag, output_folder