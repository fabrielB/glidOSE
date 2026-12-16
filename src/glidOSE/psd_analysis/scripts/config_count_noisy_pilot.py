"""
WorkflowConfiguration that allows one to count the amount of pilot noise for a given depth limit as a function of pilot
and navigation state.
"""

from pathlib import Path

from glidOSE.psd_analysis.navigation import load_noise_history
from glidOSE.psd_analysis.count_noise import count_noise_state
from glidOSE.psd_analysis.config import WorkflowConfig
from glidOSE.psd_analysis.campaign import read_campaign_info

### Paramètre de config communs ###
year = '2024'
csv_path = Path(r"/audio/info_campaigns.csv")

PROJECT_DIR = Path(r"/")

info_cpg = read_campaign_info(csv_path, year)

### Paramètres d'exclusion du bruit ###
# depth_min = -5
# depth_max = 100
depth_min = None
depth_max = None

nav_ascent = True,
nav_descent = True,

### Paramètre de calibration ###
sensitivity_db = -200.2        # hydrophone seul
preamp_gain = 25.5             # dB
adc_voltage = 2.5              # V

### Paramètre d'analyse spectrale ###
fs_rspl = None                 # Hz

### Paramètres communs à toutes les configs ###
common = dict(
    # --- Entrées / sorties ---
    audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
    output_dir=PROJECT_DIR / "exports",
    # --- Infos campagne ---
    begin=info_cpg["begin_cpg"],
    end=info_cpg["end_cpg"],
    campaign_year=year,
    # --- Calibration ---
    sensitivity_db=sensitivity_db,  # hydrophone seul
    preamp_gain=preamp_gain,
    adc_voltage=adc_voltage,
    # --- Exclusion du bruit
    nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
    nav_ascent=True,
    nav_descent=True,
    noise_history_csv=info_cpg["mission_dir"] /
                      "APRES_MISSION" / "NAV" /
                      "seaexplorer_noise_history.csv",

)

if __name__ == "__main__":
    cfg = WorkflowConfig(
        **common,
        granularity="audiodata",
        resample_fs=fs_rspl,
    )
    noise_history = load_noise_history(cfg.filtering.noise_history_csv,cfg.preprocessing.begin,cfg.preprocessing.end)
    noise_count_df = count_noise_state(cfg.filtering.nav,noise_history, depth_min=depth_min, depth_max=depth_max)

    noise_count_df_selection = noise_count_df[
        noise_count_df["NavState"].isin(["Going up", "Going down"])
        & noise_count_df["Pilot_state"].isin(["auto_all", "manual_all"])
        ]
    stop=1
