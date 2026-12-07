

from __future__ import annotations

from pathlib import Path
from glider_psd_analysis.config import WorkflowConfig

OUTPUT_KINDS = {
    "audio": (("data", "audio"), "CleanAudio", "audio"),
    "psd_pypam": (("data", "pypam"), "PypamPSD", "psd_pypam"),
    "welch": (("data", "osekit_processed"), "welch", "processed"),
    "spectrum": (("data", "osekit_processed"), "spectrum", "processed"),
    "spectrogram": (("data", "osekit_processed"), "spectrogram", "processed"),
}

# def get_output_folder_name(cfg: WorkflowConfig, kind: str) -> Path:
#     """
#     Returns the output path corresponding to the given "kind" parameter.
#     """
#     try:
#         parent, label = OUTPUT_KINDS[kind]
#     except KeyError:
#         msg = f"kind must be one of {sorted(OUTPUT_KINDS)}, received {kind!r}."
#         raise ValueError(msg) from None
#
#     minutes = int(cfg.data_duration.total_seconds() // 60)
#     parts = [
#         cfg.phase_tag,
#         f"{minutes}min",
#         label,
#         f"{cfg.output_fs / 1e3:g}kHz",
#     ]
#
#     parts.append(str(cfg.campaign_year))
#
#     name = "_".join(part for part in parts if part)
#     return Path(cfg.output_dir).joinpath(*parent, name)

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

    name = cfg.export_folder_names.get(name_key) or default_name

    return Path(cfg.output_dir).joinpath(*parent, name)

def get_preprocessed_folder(cfg: WorkflowConfig) -> Path:
    """Return the campaign-level preprocessed data folder."""
    return Path(cfg.output_dir) / "data" / "preprocessed" / cfg.campaign_year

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
    return cfg.phase_tag, cfg.speed_tag, cfg.navstate_tag, output_folder