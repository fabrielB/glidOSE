"""
WorkflowConfiguration that allows one to count the amount of pilot noise as a function of pilot
and navigation state.
"""

from pathlib import Path

from glider_psd_analysis.navigation import count_noise_state, load_noise_history
from src.glider_psd_analysis.config import WorkflowConfig
from src.glider_psd_analysis.pipelines import run_preprocessing, run_pypam_psd_analysis, run_osekit_pipeline
from src.glider_psd_analysis.campaign import read_campaign_info

### Paramètre de config communs ###
year = '2024'
csv_path = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\info_campaigns.csv")

PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")

info_cpg = read_campaign_info(csv_path, year)

### Paramètres d'exclusion du bruit ###
depth_lim = 100.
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
    output_dir=PROJECT_DIR / "audio",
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
    nav_depth_limit=depth_lim,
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
    noise_history = load_noise_history(cfg.noise_history_csv,cfg.begin,cfg.end)
    noise_count_df = count_noise_state(cfg.nav,noise_history)
    stop=1
