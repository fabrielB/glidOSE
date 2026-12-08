"""Configuration de campagne partagée par speed_data_analysis.py et correlation_analysis.py.

C'est le seul endroit à modifier pour changer d'année, de chemins ou de calibration.
"""
from __future__ import annotations

from pathlib import Path

from glider_psd_analysis.campaign import read_campaign_info

from speed_data_tools import AnalysisSettings

YEAR = "2026"
PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glidOSE")  # todo rendre ce path absolu
CFG_OUT_DIR = PROJECT_DIR / "audio"
CSV_PATH = CFG_OUT_DIR / "info_campaigns.csv"
DEPTH_LIM = 100.0

### Paramètres de calibration ###
SENSITIVITY_DB = -200.2  # hydrophone seul
PREAMP_GAIN = 25.5  # dB
ADC_VOLTAGE = 2.5  # V
FREQ_CALIBRATION_MAX = 100 # Hz

WINDOW_DURATION = 5
OVLP = 0.5
DC_SUBSTRACT = True
### Paramètre d'analyse spectrale ###
FS_RSPL = 2000  # Hz


def make_settings(
        fixed_criteria: str,
        ranges: list[list[float]] | None = None,
        force_recompute: bool = False,
) -> AnalysisSettings:
    """Construit les AnalysisSettings de la campagne pour un critère fixe donné."""
    info_cpg = read_campaign_info(CSV_PATH, YEAR)
    common_config = dict(
        # --- Entrées / sorties ---
        audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
        output_dir=CFG_OUT_DIR,
        calibration_file=PROJECT_DIR / "audio" / "GTI_M36_V0.csv",
        # --- Infos campagne ---
        begin=info_cpg["begin_cpg"],
        end=info_cpg["end_cpg"],
        campaign_year=YEAR,
        # --- Calibration ---
        sensitivity_db=SENSITIVITY_DB,
        preamp_gain=PREAMP_GAIN,
        adc_voltage=ADC_VOLTAGE,
        freq_calibration_max_hz=FREQ_CALIBRATION_MAX,
        # --- Exclusion du bruit ---
        nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
        nav_depth_limit=DEPTH_LIM,
        noise_history_csv=info_cpg["mission_dir"] / "APRES_MISSION" / "NAV" / "seaexplorer_noise_history.csv",
        # --- Analyse spectrale ---
        win_duration_s=WINDOW_DURATION,
        overlap=OVLP,
        # --- PyPAM SURVEY PARAMETERS ---
        dc_subtract=DC_SUBSTRACT,
    )
    return AnalysisSettings(
        year=YEAR,
        fixed_criteria=fixed_criteria,
        common_config=common_config,
        results_root=CFG_OUT_DIR / "data" / "speed_data",
        correlation_root=CFG_OUT_DIR / "data" / "correlation_data",
        fs_rspl=FS_RSPL,
        ranges=ranges,
        force_recompute=force_recompute,
    )
