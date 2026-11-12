import src.glider_psd_analysis.glider_noise_workflow as gnw
import pandas as pd
import numpy as np
from pathlib import Path

### Paramètre de config communs ###
year = '2026'
csv_path = Path(r"../../audio/info_campaigns.csv")
PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")

info_cpg = gnw.read_campaign_info(csv_path, year)

### Paramètres communs à toutes les configs ###
common_test = dict(
                audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
                output_dir=PROJECT_DIR / "audio",
                calibration_file=PROJECT_DIR / "audio" / "GTI_M36_V0.csv",
                nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
                campain_year=year,
                dc_subtract=True,
                sensitivity_db=-200.2,  # hydrophone seul
                preamp_gain=25.5,
                freq_calibration_max_hz=60,
                begin=info_cpg["begin_cpg"],
                end=info_cpg["end_cpg"],
                nav_ascent=True,
                nav_descent=True,
)