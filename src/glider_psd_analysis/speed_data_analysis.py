""" Objectif : analyser les critères de vitesse (stw, vz, pitch et ballast) selon certains filtres et
leur corrélation.

Le critère "fixe" (FIXED_CRITERIA : stw, vz, pitch ou ballast) est découpé en tranches (ex: pitch=[14,16]).
Pour chaque tranche, les histogrammes des deux autres critères sont tracés, avec les cas "up" (ascent only)
et "down" (descent only) superposés sur la même figure, avec des bornes de classes communes.
Un tableau récapitulatif (moyenne, médiane, écart-type, percentiles au choix) est exporté en CSV.

Deux cas, gérés automatiquement pour chaque sens (up / down) :
    1) l'analyse n'a jamais été faite : elle est lancée et les données sont sauvegardées dans RESULTS_DIR ;
    2) l'analyse a déjà été faite : les données sont relues depuis RESULTS_DIR, seul le tracé est effectué.
Le fichier results_{sens}_... (nombre d'audiodata par tranche, y compris les tranches vides) est écrit en dernier :
c'est lui qui sert de marqueur "analyse terminée". Mettre FORCE_RECOMPUTE = True pour tout recalculer (dans le cas ou
depth_lim change par exemple).
"""
from pathlib import Path

import matplotlib as mpl

from glider_psd_analysis.pipelines import run_osekit_pipeline

mpl.use("TkAgg")  # avant l'import de pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from glider_psd_analysis.config import WorkflowConfig
from glider_psd_analysis.campaign import read_campaign_info
from glider_psd_analysis.pipelines import run_preprocessing, run_osekit_pipeline


# (direction, range_label) -> DataFrame des paramètres de vitesse
SpeedData = dict[tuple[str, str], pd.DataFrame]

# ========================================== FUNCTIONS ==================================================
### Nommage ###
def range_label(bounds: list[float]) -> str:
    return f"{bounds[0]:g}-{bounds[1]:g}"


def make_config(bounds: list[float], direction: str, fixed_criteria: str) -> "WorkflowConfig":
    """Config du workflow pour une tranche du critère fixe et un sens (clé de DIRECTIONS)."""
    return WorkflowConfig(
        **common_test,
        speed_criteria={fixed_criteria: bounds},
        granularity="audiodata",
        resample_fs=fs_rspl,
        **DIRECTIONS[direction],
    )


def speed_csv_name(bounds: list[float], direction: str, fixed_criteria: str, year_: str) -> str:
    """Nom du csv des paramètres de vitesse pour une tranche et un sens."""
    cfg = make_config(bounds, direction, fixed_criteria)
    return f"speed_data_{cfg.speed_tag}_{direction}_{year_}.csv"


def results_csv_name(direction: str, fixed_criteria: str, ranges: list[list[float]], year_: str) -> str:
    """Nom du csv qui résume le nombre d'audiodata par tranche pour un sens."""
    return f"results_{direction}_{fixed_criteria}_[{ranges[0][0]:g}-{ranges[-1][-1]:g}]_{year_}.csv"


### Cas 2 : relecture d'une analyse déjà faite ###
def read_counts(
        direction: str,
        ranges: list[list[float]],
        fixed_criteria: str,
        year_: str,
        results_dir: Path,
) -> dict[tuple[str, str], int] | None:
    """Nombre d'audiodata par (sens, tranche) écrit par run_analysis, ou None si le fichier n'existe pas."""
    path = results_dir / results_csv_name(direction, fixed_criteria, ranges, year_)
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=["direction", "range"])["nb_audio_data"].to_dict()


def is_analysis_done(
        direction: str,
        ranges: list[list[float]],
        fixed_criteria: str,
        year_: str,
        results_dir: Path,
) -> bool:
    """True si le fichier results existe ET couvre toutes les tranches demandées."""
    counts = read_counts(direction, ranges, fixed_criteria, year_, results_dir)
    if counts is None:
        return False
    return all((direction, range_label(bounds)) in counts for bounds in ranges)


def load_analysis(
        directions: list[str],
        ranges: list[list[float]],
        fixed_criteria: str,
        year_: str,
        results_dir: Path,
) -> SpeedData:
    """Relit les csv de paramètres de vitesse écrits par run_analysis."""
    speed_data = {}
    for direction in directions:
        counts = read_counts(direction, ranges, fixed_criteria, year_, results_dir)
        if counts is None:
            raise FileNotFoundError(f"Aucun fichier results pour le sens '{direction}' dans {results_dir}.")
        for bounds in ranges:
            key = (direction, range_label(bounds))
            if counts.get(key, 0) == 0:  # tranche vide (ou non analysée) : rien à relire
                continue
            csv = results_dir / speed_csv_name(bounds, direction, fixed_criteria, year_)
            speed_data[key] = pd.read_csv(csv, index_col=0, parse_dates=True)
    return speed_data


### Cas 1 : analyse jamais faite ###
def run_analysis(
        directions: list[str],
        ranges: list[list[float]],
        fixed_criteria: str,
        year_: str,
        results_dir: Path,
) -> SpeedData:
    """Lance la sélection des audios pour chaque (sens, tranche) et sauvegarde les résultats."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # Prétraitement : une seule fois (construction des audiodata d'une minute)
    # TODO: relire le json du prétraitement (write_json=True) une fois le stockage de nav_epi réglé :
    #  tant que nav_epi n'est pas relu en même temps, il faut refaire le prétraitement complet.
    cfg_prep = make_config(ranges[0], directions[0], fixed_criteria)
    ads_preprocessed, nav_epi = run_preprocessing(cfg_prep, write_json=False)

    speed_data = {}
    for direction in directions:
        counts = {}  # (direction, range_label) -> nombre d'audiodata
        for bounds in ranges:
            print(f"[{direction}] Selection des audios avec {fixed_criteria} dans {bounds} {UNITS[fixed_criteria]}.")
            cfg = make_config(bounds, direction, fixed_criteria)
            ads_work, df_speed_params = run_osekit_pipeline(cfg, ads_preprocessed, nav_epi)

            key = (direction, range_label(bounds))
            counts[key] = len(ads_work.data)
            if not ads_work.data:
                continue

            df = df_speed_params.loc[[ad.begin for ad in ads_work.data]]
            df.to_csv(results_dir / speed_csv_name(bounds, direction, fixed_criteria, year_))
            speed_data[key] = df

        # Écrit en dernier : marqueur "analyse terminée" pour ce sens (inclut les tranches vides)
        (pd.Series(counts, name="nb_audio_data")
         .rename_axis(index=["direction", "range"])
         .to_csv(results_dir / results_csv_name(direction, fixed_criteria, ranges, year_)))

    return speed_data


def get_speed_data(
        directions: list[str],
        ranges: list[list[float]],
        fixed_criteria: str,
        year_: str,
        results_dir: Path,
        force_recompute: bool = False,
) -> SpeedData:
    """Relit les résultats des sens déjà analysés et lance l'analyse des autres."""
    speed_data = {}
    to_run = []
    for direction in directions:
        if not force_recompute and is_analysis_done(direction, ranges, fixed_criteria, year_, results_dir):
            print(f"[{direction}] Analyse déjà faite : lecture depuis {results_dir}.")
            speed_data |= load_analysis([direction], ranges, fixed_criteria, year_, results_dir)
        else:
            to_run.append(direction)

    if to_run:
        speed_data |= run_analysis(to_run, ranges, fixed_criteria, year_, results_dir)
    return speed_data


### Tracé : une figure par tranche, up et down superposés, un panneau par critère tracé ###
def plot_results(
        speed_data: SpeedData,
        directions: list[str],
        ranges: list[list[float]],
        fixed_criteria: str,
        plotted_criterias: list[str],
        results_dir: Path,
        year_: str,
        save_figures: bool = False,
) -> None:
    stats_rows = []
    for bounds in ranges:
        label = range_label(bounds)
        present = {d: speed_data[(d, label)] for d in directions if (d, label) in speed_data}
        if not present:
            print(f"Aucune donnée pour {fixed_criteria}={label}, figure ignorée.")
            continue

        fig, axs = plt.subplots(
            1, len(plotted_criterias),
            figsize=(5 * len(plotted_criterias), 4),
            constrained_layout=True,
            squeeze=False,
        )
        fig.suptitle(f"{fixed_criteria} {label} {UNITS[fixed_criteria]}")

        for ax, criteria in zip(axs[0], plotted_criterias):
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
                    {"fixed_criteria": fixed_criteria, "range": label, "direction": direction,
                     "criteria": criteria, "n": len(v), "mean": v.mean(), "median": v.median(), "std": v.std()}
                    | {f"p{p}": np.percentile(v, p) for p in PERCENTILES}
                )

            ax.set_xlabel(f"{criteria} [{UNITS.get(criteria, '')}]")
            ax.set_ylabel("densité")
            ax.legend()

        if save_figures:
            (results_dir / "fig").mkdir(parents=True, exist_ok=True)
            fig.savefig(results_dir / "fig" / f"hist_{fixed_criteria}_{label}_{year_}.png", dpi=150)
    check = pd.DataFrame(stats_rows)
    pd.DataFrame(stats_rows).to_csv(results_dir / f"speed_stats_{fixed_criteria}_{year_}.csv", index=False)
    plt.show()

def compute_speed_stats() -> pd.DataFrame:
    stats_rows = []
    for bounds in ranges:

        stats_rows.append(
            {"fixed_criteria": fixed_criteria, "range": label, "direction": direction,
             "criteria": criteria, "n": len(v), "mean": v.mean(), "median": v.median(), "std": v.std()}
            | {f"p{p}": np.percentile(v, p) for p in PERCENTILES}
        )
### Choix du critère fixe et des tranches ###
ALL_CRITERIAS = ["stw", "vz", "pitch", "ballast"]
FIXED_CRITERIA = "pitch"        # critère découpé en tranches : "stw", "vz", "pitch" ou "ballast"
# FIXED_CRITERIA = "stw"            # critère découpé en tranches : "stw", "vz", "pitch" ou "ballast"
# FIXED_CRITERIA = "ballast"            # critère découpé en tranches : "stw", "vz", "pitch" ou "ballast"
# FIXED_CRITERIA = "vz"            # critère découpé en tranches : "stw", "vz", "pitch" ou "ballast"

FORCE_RECOMPUTE = False           # True : relance l'analyse même si les résultats existent déjà
SAVE_FIGURES = False              # True : enregistre aussi les figures en png dans RESULTS_DIR


def make_ranges(start: float, stop: float, step: float) -> list[list[float]]:
    """Tranches [lo, lo+step] consécutives de start à stop."""
    nb = round((stop - start) / step)
    return [[start + i * step, start + (i + 1) * step] for i in range(nb)]


# Tranches par critère. Valeurs de stw et vz = EXEMPLES à adapter à tes données
RANGES_BY_CRITERIA = {
    "pitch": make_ranges(10, 28, 2),   # deg
    "stw": make_ranges(15, 66, 3),     # cm/s
    "vz": make_ranges(2, 35, 3),       # cm/s
    "ballast": make_ranges(70,570 , 100)   # mL
}

if FIXED_CRITERIA not in ALL_CRITERIAS:
    raise ValueError(f"FIXED_CRITERIA doit être dans {ALL_CRITERIAS}, reçu '{FIXED_CRITERIA}'.")

RANGES = RANGES_BY_CRITERIA[FIXED_CRITERIA]
PLOTTED_CRITERIAS = [c for c in ALL_CRITERIAS if c != FIXED_CRITERIA]   # colonnes de df_speed_params à tracer

### Paramètres de tracé / statistiques ###
UNITS = {"stw": "cm/s", "vz": "cm/s", "pitch": "°", "ballast": "mL"}
N_BINS = 40                             # nombre de classes (bornes communes aux deux sens)
PERCENTILES = [5, 95]                   # percentiles exportés dans le tableau récapitulatif
COLORS = {"up": "tab:blue", "down": "tab:orange"}   # ajouter "both" si le sens "both" est activé
DIRECTIONS = {
    "up": dict(nav_ascent=True, nav_descent=False),
    "down": dict(nav_ascent=False, nav_descent=True),
    # "all": dict(nav_ascent=True, nav_descent=True),
}

### Paramètre de config communs ###
year = '2026'
csv_path = Path(r"../../audio/info_campaigns.csv")
# csv_path = Path(r"./audio/info_campaigns.csv")

PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")
CFG_OUT_DIR = PROJECT_DIR / "audio"
RESULTS_DIR = CFG_OUT_DIR / "data" / "speed_data" / FIXED_CRITERIA / year

info_cpg = read_campaign_info(csv_path, year)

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
    output_dir=CFG_OUT_DIR,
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
    noise_history_csv=info_cpg["mission_dir"] /
                      "APRES_MISSION" / "NAV" /
                      "seaexplorer_noise_history.csv",
)


if __name__ == "__main__":
        directions_to_use = list(DIRECTIONS)

        speed_data_all = get_speed_data(
            directions_to_use, RANGES, FIXED_CRITERIA, year, RESULTS_DIR,
            force_recompute=FORCE_RECOMPUTE,
        )
        plot_results(
            speed_data_all, directions_to_use, RANGES, FIXED_CRITERIA, PLOTTED_CRITERIAS,
            RESULTS_DIR, year, save_figures=SAVE_FIGURES,
        )