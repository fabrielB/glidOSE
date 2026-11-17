# """ Objectif : créer un script qui se base sur le workflow et qui permet d'analyser les critères de vitesse selon
# certains filtres et leur corrélation les uns aux autres.
# Pour chaque tranche de pitch (ex: pitch=[14,16]), les histogrammes des cas "up" (ascent only) et "down"
# (descent only) sont superposés sur la même figure, avec des bornes de classes communes.
# Un tableau récapitulatif (moyenne, médiane, écart-type, percentiles au choix) est exporté en CSV.
# """
# from pathlib import Path
#
# import matplotlib as mpl
#
# mpl.use("TkAgg")  # avant l'import de pyplot
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
#
# import src.glider_psd_analysis.glider_noise_workflow as gnw
#
#
# def pitch_label(pitch: list[int]) -> str:
#     return f"{pitch[0]}-{pitch[1]}"
#
#
# def make_config(pitch: list[int], direction: str) -> "gnw.WorkflowConfig":
#     """Config du workflow pour une tranche de pitch et un sens ('up' ou 'down' ou 'both')."""
#     return gnw.WorkflowConfig(
#         **common_test,
#         speed_criteria=dict(pitch=pitch),
#         granularity="audiodata",
#         resample_fs=fs_rspl,
#         **DIRECTIONS[direction],
#     )
#
#
# # todo: faire en sorte que l'utilisateur choisisse la variable fixe (stw, vz, pitch) et adapter le code en fonction
#
# PITCHES = [[ptch0, ptch0 + 2] for ptch0 in range(14, 22, 2)]
#
# ### Paramètres de tracé / statistiques ###
# SPD_CRITERIAS = ["stw", "vz", "pitch"]           # colonnes de df_speed_params à tracer (une colonne de figure par critère)
# SPD_CRITERIAS = SPD_CRITERIAS[:2]
# UNITS = {"stw": "cm/s", "vz": "cm/s", "pitch": "°"}
# N_BINS = 40                             # nombre de classes (bornes communes aux deux sens)
# PERCENTILES = [5, 95]                   # percentiles exportés dans le tableau récapitulatif
# COLORS = {"up": "tab:blue", "down": "tab:orange"}
# DIRECTIONS = {
#     "up": dict(nav_ascent=True, nav_descent=False),
#     "down": dict(nav_ascent=False, nav_descent=True),
#     # "both": dict(nav_ascent=True, nav_descent=True),
# }
#
# ### Paramètre de config communs ###
# year = '2026'
# csv_path = Path(r"../../audio/info_campaigns.csv")
# # csv_path = Path(r"./audio/info_campaigns.csv")
#
# PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")
# OUT_DIR = PROJECT_DIR / "audio"
# info_cpg = gnw.read_campaign_info(csv_path, year)
# depth_lim = 100.
#
# ### Paramètre de calibration ###
# sensitivity_db = -200.2        # hydrophone seul
# preamp_gain = 25.5             # dB
# adc_voltage = 2.5              # V
#
# ### Paramètre d'analyse spectrale ###
# fs_rspl = None                 # Hz
#
# ### Paramètres communs à toutes les configs ###
# common_test = dict(
#     # --- Entrées / sorties ---
#     audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
#     output_dir=OUT_DIR,
#     # --- Infos campagne ---
#     begin=info_cpg["begin_cpg"],
#     end=info_cpg["end_cpg"],
#     campain_year=year,
#     # --- Calibration ---
#     sensitivity_db=sensitivity_db,  # hydrophone seul
#     preamp_gain=preamp_gain,
#     adc_voltage=adc_voltage,
#     # --- Exclusion du bruit
#     nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
#     nav_depth_limit=depth_lim,
#     noise_history_csv=info_cpg["mission_dir"] /
#                       "APRES_MISSION" / "NAV" /
#                       "seaexplorer_noise_history.csv",
# )
#
#
# ### Prétraitement : une seule fois (construction des audiodata d'une minute) ###
# ads_preprocessed, nav_epi = gnw.run_preprocessing(make_config(PITCHES[0], "up"))
#
# ### Sélection des audios pour chaque (sens, tranche de pitch) ###
# speed_data = {}   # (direction, pitch_label) -> DataFrame des paramètres de vitesse
# counts = {}       # (direction, pitch_label) -> nombre d'audiodata
#
# for direction in DIRECTIONS:
#     for pitch in PITCHES:
#         print(f"[{direction}] Selection des audios avec un pitch dans {pitch} deg.")
#         cfg = make_config(pitch, direction)
#         ads_work, df_speed_params = gnw.run_osekit_noise_removal(cfg, ads_preprocessed, nav_epi)
#
#         key = (direction, pitch_label(pitch))
#         counts[key] = len(ads_work.data)
#         if not ads_work.data:
#             continue
#
#         df = df_speed_params.loc[[ad.begin for ad in ads_work.data]]
#         # le sens est dans le nom du fichier : pas d'écrasement entre up et down
#         df.to_csv(OUT_DIR / f"speed_data_{cfg.get_speed_tag}_{direction}_{year}.csv")
#         speed_data[key] = df
#
# (pd.Series(counts, name="nb_audio_data")
#  .rename_axis(["direction", "pitch"])
#  .to_csv(OUT_DIR / f"results_{pitch_label(PITCHES[0])}_{pitch_label(PITCHES[-1])}_{year}.csv"))
#
# ### Tracé : une figure par tranche de pitch, up et down superposés ###
# stats_rows = []
#
# for pitch in PITCHES:
#     label = pitch_label(pitch)
#     present = {d: speed_data[(d, label)] for d in DIRECTIONS if (d, label) in speed_data}
#     if not present:
#         print(f"Aucune donnée pour pitch={label}, figure ignorée.")
#         continue
#
#     fig, axs = plt.subplots(
#         1, len(SPD_CRITERIAS),
#         figsize=(5 * len(SPD_CRITERIAS), 4),
#         constrained_layout=True,
#         squeeze=False,
#     )
#     fig.suptitle(f"pitch {label} deg")
#
#     for ax, criteria in zip(axs[0], SPD_CRITERIAS):
#         values = {d: df[criteria].dropna() for d, df in present.items()}
#
#         # Bornes de classes communes à tous les sens -> histogrammes comparables
#         edges = np.histogram_bin_edges(
#             np.concatenate([v.to_numpy() for v in values.values()]),
#             bins=N_BINS,
#         )
#
#         for direction, v in values.items():
#             ax.hist(
#                 v, bins=edges, density=True, histtype="step", linewidth=1.5,
#                 color=COLORS[direction], label=f"{direction} (n={len(v)})",
#             )
#             ax.axvline(v.median(), color=COLORS[direction], linestyle="--", linewidth=1)
#
#             stats_rows.append(
#                 {"pitch": label, "direction": direction, "criteria": criteria,
#                  "n": len(v), "mean": v.mean(), "median": v.median(), "std": v.std()}
#                 | {f"p{p}": np.percentile(v, p) for p in PERCENTILES}
#             )
#
#         unit = UNITS.get(criteria, "")
#         ax.set_xlabel(f"{criteria} [{unit}]")
#         ax.set_ylabel("densité")
#         ax.legend()
#
# pd.DataFrame(stats_rows).to_csv(OUT_DIR / f"speed_stats_{year}.csv", index=False)
# plt.show()
""" Objectif : créer un script qui se base sur le workflow et qui permet d'analyser les critères de vitesse selon
certains filtres et leur corrélation les uns aux autres.
Le critère "fixe" (FIXED_CRITERIA : stw, vz ou pitch) est découpé en tranches (ex: pitch=[14,16]).
Pour chaque tranche, les histogrammes des deux autres critères sont tracés, avec les cas "up" (ascent only)
et "down" (descent only) superposés sur la même figure, avec des bornes de classes communes.
Un tableau récapitulatif (moyenne, médiane, écart-type, percentiles au choix) est exporté en CSV.
"""
from pathlib import Path

import matplotlib as mpl

mpl.use("TkAgg")  # avant l'import de pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.glider_psd_analysis.glider_noise_workflow as gnw


def make_ranges(start: float, stop: float, step: float) -> list[list[float]]:
    """Tranches [lo, lo+step] consécutives de start à stop."""
    nb = round((stop - start) / step)
    return [[start + i * step, start + (i + 1) * step] for i in range(nb)]


def range_label(bounds: list[float]) -> str:
    return f"{bounds[0]:g}-{bounds[1]:g}"


def make_config(bounds: list[float], direction: str) -> "gnw.WorkflowConfig":
    """Config du workflow pour une tranche du critère fixe et un sens ('up', 'down' ou 'both')."""
    return gnw.WorkflowConfig(
        **common_test,
        speed_criteria={FIXED_CRITERIA: bounds},
        granularity="audiodata",
        resample_fs=fs_rspl,
        **DIRECTIONS[direction],
    )


### Choix du critère fixe et des tranches ###
ALL_CRITERIAS = ["stw", "vz", "pitch"]
FIXED_CRITERIA = "pitch"        # critère découpé en tranches : "stw", "vz" ou "pitch"

# Tranches par critère. Valeurs de stw et vz = EXEMPLES à adapter à tes données
RANGES_BY_CRITERIA = {
    "pitch": make_ranges(14, 22, 2),   # deg
    "stw": make_ranges(15, 66, 3),     # cm/s
    "vz": make_ranges(5, 25, 5),       # cm/s
}

if FIXED_CRITERIA not in ALL_CRITERIAS:
    raise ValueError(f"FIXED_CRITERIA doit être dans {ALL_CRITERIAS}, reçu '{FIXED_CRITERIA}'.")

RANGES = RANGES_BY_CRITERIA[FIXED_CRITERIA]
PLOTTED_CRITERIAS = [c for c in ALL_CRITERIAS if c != FIXED_CRITERIA]   # colonnes de df_speed_params à tracer

### Paramètres de tracé / statistiques ###
UNITS = {"stw": "cm/s", "vz": "cm/s", "pitch": "°"}
N_BINS = 40                             # nombre de classes (bornes communes aux deux sens)
PERCENTILES = [5, 95]                   # percentiles exportés dans le tableau récapitulatif
COLORS = {"up": "tab:blue", "down": "tab:orange"}
DIRECTIONS = {
    "up": dict(nav_ascent=True, nav_descent=False),
    "down": dict(nav_ascent=False, nav_descent=True),
    # "both": dict(nav_ascent=True, nav_descent=True),
}

### Paramètre de config communs ###
year = '2026'
csv_path = Path(r"../../audio/info_campaigns.csv")
# csv_path = Path(r"./audio/info_campaigns.csv")

PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")
OUT_DIR = PROJECT_DIR / "audio" / FIXED_CRITERIA / year
info_cpg = gnw.read_campaign_info(csv_path, year)
depth_lim = 100.

### Paramètre de calibration ###
sensitivity_db = -200.2        # hydrophone seul
preamp_gain = 25.5             # dB
adc_voltage = 2.5              # V

### Paramètre d'analyse spectrale ###
fs_rspl = None                 # Hz

### Paramètres communs à toutes les configs ###
common_test = dict(
    # --- Entrées / sorties ---
    audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
    output_dir=OUT_DIR,
    # --- Infos campagne ---
    begin=info_cpg["begin_cpg"],
    end=info_cpg["end_cpg"],
    campain_year=year,
    # --- Calibration ---
    sensitivity_db=sensitivity_db,  # hydrophone seul
    preamp_gain=preamp_gain,
    adc_voltage=adc_voltage,
    # --- Exclusion du bruit
    nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
    nav_depth_limit=depth_lim,
    noise_history_csv=info_cpg["mission_dir"] /
                      "APRES_MISSION" / "NAV" /
                      "seaexplorer_noise_history.csv",
)


### Prétraitement : une seule fois (construction des audiodata d'une minute) ###
ads_preprocessed, nav_epi = gnw.run_preprocessing(make_config(RANGES[0], "up"))

### Sélection des audios pour chaque (sens, tranche) ###
speed_data = {}   # (direction, range_label) -> DataFrame des paramètres de vitesse
counts = {}       # (direction, range_label) -> nombre d'audiodata

for direction in DIRECTIONS:
    for bounds in RANGES:
        print(f"[{direction}] Selection des audios avec {FIXED_CRITERIA} dans {bounds} {UNITS[FIXED_CRITERIA]}.")
        cfg = make_config(bounds, direction)
        ads_work, df_speed_params = gnw.run_osekit_noise_removal(cfg, ads_preprocessed, nav_epi)

        key = (direction, range_label(bounds))
        counts[key] = len(ads_work.data)
        if not ads_work.data:
            continue

        df = df_speed_params.loc[[ad.begin for ad in ads_work.data]]
        # le sens est dans le nom du fichier : pas d'écrasement entre up et down
        df.to_csv(OUT_DIR / f"speed_data_{cfg.get_speed_tag}_{direction}_{year}.csv")
        speed_data[key] = df

a = (pd.Series(counts, name="nb_audio_data")
 .rename_axis(["direction", FIXED_CRITERIA])
 .to_csv(OUT_DIR / f"results_{FIXED_CRITERIA}_[{RANGES[0][0]}-{RANGES[-1][-1]}]_{year}.csv"))

### Tracé : une figure par tranche, up et down superposés, un panneau par critère tracé ###
stats_rows = []

for bounds in RANGES:
    label = range_label(bounds)
    present = {d: speed_data[(d, label)] for d in DIRECTIONS if (d, label) in speed_data}
    if not present:
        print(f"Aucune donnée pour {FIXED_CRITERIA}={label}, figure ignorée.")
        continue

    fig, axs = plt.subplots(
        1, len(PLOTTED_CRITERIAS),
        figsize=(5 * len(PLOTTED_CRITERIAS), 4),
        constrained_layout=True,
        squeeze=False,
    )
    fig.suptitle(f"{FIXED_CRITERIA} {label} {UNITS[FIXED_CRITERIA]}")

    for ax, criteria in zip(axs[0], PLOTTED_CRITERIAS):
        values = {d: df[criteria].dropna() for d, df in present.items()}

        # Bornes de classes communes à tous les sens -> histogrammes comparables
        edges = np.histogram_bin_edges(
            np.concatenate([v.to_numpy() for v in values.values()]),
            bins=N_BINS,
        )

        for direction, v in values.items():
            ax.hist(
                v, bins=edges, density=True, histtype="step", linewidth=1.5,
                color=COLORS[direction], label=f"{direction} (n={len(v)})",
            )
            ax.axvline(v.median(), color=COLORS[direction], linestyle="--", linewidth=1)

            stats_rows.append(
                {"fixed_criteria": FIXED_CRITERIA, "range": label, "direction": direction,
                 "criteria": criteria, "n": len(v), "mean": v.mean(), "median": v.median(), "std": v.std()}
                | {f"p{p}": np.percentile(v, p) for p in PERCENTILES}
            )

        ax.set_xlabel(f"{criteria} [{UNITS.get(criteria, '')}]")
        ax.set_ylabel("densité")
        ax.legend()

pd.DataFrame(stats_rows).to_csv(OUT_DIR / f"speed_stats_{FIXED_CRITERIA}_{year}.csv", index=False)
plt.show()