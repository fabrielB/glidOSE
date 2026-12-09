
# from src.glider_psd_analysis.glider_noise_workflow import get_nav_noise,get_nav_episodes
import glidOSE.psd_analysis.old.glider_noise_workflow as gnw
import pandas as pd
from pathlib import Path


nav_csv = Path(
    r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026/APRES_MISSION/NAV/nav26.csv",
)
nav = pd.read_csv(nav_csv, parse_dates=["Timestamp"])

nav_epi = gnw.get_nav_episodes(nav,100)
nav_noise = gnw.get_nav_noise(nav,100, descent=False)

# def make(states, depths):
#     t = pd.date_range("2026-02-10", periods=len(states), freq="10s", tz="UTC")
#     return pd.DataFrame({"Timestamp": t, "NavState": states, "Depth": depths})
#
# U, D = "Going up", "Going down"
# A = make([U]*7, [-10, -10, -10, -120, -10, -10, -10])   # 1 ligne valide isolée
# B = make([U]*3 + [D] + [U]*3, [-120]*7)                 # blip d'état
# C = make([U]*10, [-120, -120, -120, -10, -120, -120, 10,10,10,-120])
# gnw.get_nav_episodes(C,100)

# nav_epi = gnw.get_episode_stw(nav,100)
## TEST speed interval selection of episodes ##
SPEED_INTERVALS = [[20,30], [30, 40], [40, 50], [50, 60]]
print(nav_epi["Average STW"].describe())
for lo, hi in SPEED_INTERVALS:
    sel = nav_epi[(nav_epi["Average STW"] >= lo) & (nav_epi["Average STW"] < hi)]
    dur = (sel[gnw.INTERVAL_COLUMNS[1]] - sel[gnw.INTERVAL_COLUMNS[0]]).sum()
    print((lo, hi), len(sel), dur)

a = 1