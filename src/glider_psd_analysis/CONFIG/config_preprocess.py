from pathlib import Path
from src.glider_psd_analysis.config import WorkflowConfig
from src.glider_psd_analysis.pipelines import run_preprocessing, run_pypam_psd_analysis, run_osekit_pipeline
from src.glider_psd_analysis.campaign import read_campaign_info

### Paramètre de config communs ###
year = '2026'
csv_path = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\info_campaigns.csv")

PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")
info_cpg = read_campaign_info(csv_path, year)
profondeur_lim = 100
new_fs = 2000
config_preprocessing = WorkflowConfig(
    # --- Entrées / sorties ---
    audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
    output_dir=PROJECT_DIR / "audio",
    # --- Infos campagne ---
    begin=info_cpg["begin_cpg"],
    end=info_cpg["end_cpg"],
    campaign_year=year,
    nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
    #
    granularity="audiodata",
    nav_depth_limit=profondeur_lim,
    resample_fs=new_fs
)
if __name__ == "__main__":
    run_preprocessing(config_preprocessing)