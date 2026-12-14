""" Objectif : analyser les critères de vitesse (stw, vz, pitch et ballast) selon certains filtres et
leur corrélation.

Le critère "fixe" (FIXED_CRITERIA : stw, vz, pitch ou ballast) est découpé en tranches (ex: pitch=[14,16]).
Pour chaque tranche, les histogrammes des autres critères sont tracés, avec les cas "up" (ascent only)
et "down" (descent only) superposés sur la même figure, avec des bornes de classes communes.
Un tableau récapitulatif (moyenne, médiane, écart-type, percentiles au choix) est exporté en CSV.

Ce fichier ne contient plus que le choix de l'analyse et le tracé :
    - fonctions génériques / cache  -> speed_data_tools.py
    - paramètres de campagne        -> campaign_settings.py
"""
import matplotlib as mpl

mpl.use("TkAgg")  # avant l'import de pyplot
import matplotlib.pyplot as plt
import numpy as np

from glidOSE.speed_analysis.campaign_settings import make_settings
from glidOSE.speed_analysis.speed_data_tools import (
    COLORS,
    UNITS,
    AnalysisSettings,
    SpeedData,
    compute_speed_stats,
    get_speed_data,
    range_label,
)

# ============================== CHOIX DE L'ANALYSE ==============================
FIXED_CRITERIA = "ballast"  # critère découpé en tranches : "stw", "vz", "pitch" ou "ballast"
FORCE_RECOMPUTE = False  # True : relance l'analyse même si les résultats existent déjà
SAVE_FIGURES = True  # True : enregistre aussi les figures en png dans results_dir

### Paramètres de tracé / statistiques ###
N_BINS = 40  # nombre de classes (bornes communes aux deux sens)
PERCENTILES = [5, 95]  # percentiles exportés dans le tableau récapitulatif


# ============================== TRACE ==============================
def plot_results(
        settings: AnalysisSettings,
        speed_data: SpeedData,
        directions: list[str],
        save_figures: bool = False,
) -> None:
    """Une figure par tranche, up et down superposés, un panneau par critère tracé."""
    criterias = settings.plotted_criterias

    for bounds in settings.ranges:
        label = range_label(bounds)
        present = {d: speed_data[(d, label)] for d in directions if (d, label) in speed_data}
        if not present:
            print(f"Aucune donnée pour {settings.fixed_criteria}={label}, figure ignorée.")
            continue

        fig, axs = plt.subplots(
            1, len(criterias), figsize=(5 * len(criterias), 4), constrained_layout=True, squeeze=False,
        )
        fig.suptitle(f"{settings.fixed_criteria} {label} {UNITS[settings.fixed_criteria]}")

        for ax, criteria in zip(axs[0], criterias):
            values = {d: df[criteria].dropna() for d, df in present.items()}

            # Bornes de classes communes à tous les sens -> histogrammes comparables
            edges = np.histogram_bin_edges(np.concatenate([v.to_numpy() for v in values.values()]), bins=N_BINS)

            for direction, v in values.items():
                ax.hist(v, bins=edges, density=True, histtype="step", linewidth=1.5,
                        color=COLORS[direction], label=f"{direction} (n={len(v)})")
                ax.axvline(v.median(), color=COLORS[direction], linestyle="--", linewidth=1)

            ax.set_xlabel(f"{criteria} [{UNITS.get(criteria, '')}]")
            ax.set_ylabel("densité")
            ax.legend()

        if save_figures:
            fig_dir = settings.results_dir / "fig"
            fig_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(fig_dir / f"hist_{settings.fixed_criteria}_{label}_{settings.year}.png", dpi=150)

    plt.show()


if __name__ == "__main__":
    settings = make_settings(FIXED_CRITERIA, force_recompute=FORCE_RECOMPUTE)
    directions_to_use = list(settings.directions)

    speed_data_all = get_speed_data(settings, directions_to_use)

    stats = compute_speed_stats(settings, speed_data_all, directions_to_use, PERCENTILES)
    stats.to_csv(settings.results_dir / f"speed_stats_{settings.fixed_criteria}_{settings.year}.csv", index=False)

    plot_results(settings, speed_data_all, directions_to_use, save_figures=SAVE_FIGURES)
