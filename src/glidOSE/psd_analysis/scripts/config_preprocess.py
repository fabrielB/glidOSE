"""Minimalist WorkflowConfig to realise the preprocessing of data outside of the main pipline"""


from pathlib import Path
from glidOSE.psd_analysis.config import WorkflowConfig
from glidOSE.psd_analysis.pipelines import run_preprocessing
from glidOSE.psd_analysis.campaign import read_campaign_info

year = '2026'
csv_path = Path(r"/audio/info_campaigns.csv")

PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glidOSE")
info_cpg = read_campaign_info(csv_path, year)
depth_lim = 25
new_fs = 2000
config_preprocessing = WorkflowConfig(
    # --- Entrées / sorties ---
    audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
    output_dir=PROJECT_DIR / "exports",
    # --- Infos campagne ---
    begin=info_cpg["begin_cpg"],
    end=info_cpg["end_cpg"],
    campaign_year=year,
    nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
    #
    granularity="audiodata",
    nav_depth_limit=depth_lim,
    resample_fs=new_fs
)
if __name__ == "__main__":
    run_preprocessing(config_preprocessing)