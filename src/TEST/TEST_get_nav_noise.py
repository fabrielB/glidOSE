from src.glider_psd_analysis.glider_noise_workflow import get_nav_noise,get_nav_episodes
import pandas as pd
from pathlib import Path

from src.glider_psd_analysis.glider_noise_workflow import get_nav_episodes

nav_csv = Path(
    r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026/APRES_MISSION/NAV/nav26.csv",
)
nav = pd.read_csv(nav_csv, parse_dates=["Timestamp"])

nav_ep = get_nav_episodes(nav,100)
nav_noise = get_nav_noise(nav,100, descent=False)

a = 1