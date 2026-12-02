

from __future__ import annotations

from pathlib import Path
from glider_psd_analysis.config import WorkflowConfig

OUTPUT_KINDS = {
    "audio": (("data", "audio"), "CleanAudio"),
    "psd_pypam": (("data", "pypam",), "CleanAudio"),
    "welch": (("data", "processed",), "welch"),
    "spectrum": (("data", "processed",), "spectrum"),
    "spectrogram": (("data", "processed",), "spectrogram"),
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

def get_output_folder_name(cfg: WorkflowConfig, kind: str = None) -> str:
    """
    Returns the output path corresponding to the given "kind" parameter.
    """
    try:
        parent, label = OUTPUT_KINDS[kind]
    except KeyError:
        msg = f"kind must be one of {sorted(OUTPUT_KINDS)}, received {kind!r}."
        raise ValueError(msg) from None

    name = label if cfg.names is None else cfg.names
    return Path(cfg.output_dir).joinpath(*parent, name)


def get_preprocessed_folder(cfg: WorkflowConfig) -> Path:
    """Return the campaign-level preprocessed data folder."""
    return Path(cfg.output_dir) / "data" / "preprocessed" / cfg.campaign_year

def run_tag(cfg: WorkflowConfig,
            folder_name: str = None,
            ):
    """
    Returns the various tags/folder names of the given configuration without running anything else.
    """
    output_folder = None
    if folder_name is not None:
        output_folder = get_output_folder_name(cfg, kind=folder_name)
    return cfg.phase_tag, cfg.speed_tag, cfg.navstate_tag, output_folder