"""Outils génériques pour l'analyse des critères de vitesse (stw, vz, pitch, ballast).

Ce module ne contient AUCUNE configuration de campagne (chemins, calibration, année...) :
tout ce qui est propre à une analyse arrive via un objet AnalysisSettings.
Il est utilisé par :
    - speed_data_analysis.py  (histogrammes par tranche)
    - correlation_analysis.py (corrélation niveau de bruit / critères de vitesse)

Mécanisme de cache (inchangé) : le fichier results_{sens}_... (nombre d'audiodata par tranche,
tranches vides comprises) est écrit en dernier et sert de marqueur "analyse terminée".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from glider_psd_analysis.config import WorkflowConfig
from glider_psd_analysis.pipelines import run_osekit_pipeline, run_preprocessing

# (direction, range_label) -> DataFrame des paramètres de vitesse
SpeedData = dict[tuple[str, str], pd.DataFrame]

# ============================== PARAMETRES DE BASE (communs à toutes les analyses) ==============================
ALL_CRITERIAS = ["stw", "vz", "pitch", "ballast"]
UNITS = {"stw": "cm/s", "vz": "cm/s", "pitch": "°", "ballast": "mL"}
COLORS = {"up": "tab:blue", "down": "tab:orange"}
DIRECTIONS = {
    "up": dict(nav_ascent=True, nav_descent=False),
    "down": dict(nav_ascent=False, nav_descent=True),
    # "all": dict(nav_ascent=True, nav_descent=True),  # ajouter "all" dans COLORS si activé
}


def make_ranges(start: float, stop: float, step: float) -> list[list[float]]:
    """Tranches [lo, lo+step] consécutives de start à stop."""
    nb = round((stop - start) / step)
    return [[start + i * step, start + (i + 1) * step] for i in range(nb)]


# Tranches par défaut. Valeurs de stw et vz = EXEMPLES à adapter à tes données
DEFAULT_RANGES = {
    "pitch": make_ranges(10, 28, 2),  # deg
    "stw": make_ranges(15, 66, 3),  # cm/s
    "vz": make_ranges(2, 35, 3),  # cm/s
    "ballast": make_ranges(70, 570, 100),  # mL
}


@dataclass
class AnalysisSettings:
    """Tout ce dont les fonctions ont besoin (remplace les variables globales du script d'origine).

    Parameters
    ----------
    year: campagne analysée.
    fixed_criteria: critère découpé en tranches ("stw", "vz", "pitch" ou "ballast").
    common_config: arguments communs de WorkflowConfig (ancien `common_test`).
    results_root: dossier racine des données de vitesse (ancien CFG_OUT_DIR / "data").
    correlation_root: dossier racine des données de corrélation (CFG_OUT_DIR / "correlation_data").
    fs_rspl: fréquence de rééchantillonnage (None = pas de rééchantillonnage).
    directions: sens analysés, au format de DIRECTIONS.
    ranges: tranches du critère fixe (None = DEFAULT_RANGES[fixed_criteria]).
    force_recompute: True pour tout recalculer (ex : si depth_lim change).
    """

    year: str
    fixed_criteria: str
    common_config: dict
    results_root: Path
    correlation_root: Path | None = None
    fs_rspl: float | None = None
    directions: dict[str, dict] = field(default_factory=lambda: dict(DIRECTIONS))
    ranges: list[list[float]] | None = None
    force_recompute: bool = False

    def __post_init__(self) -> None:
        if self.fixed_criteria not in ALL_CRITERIAS:
            raise ValueError(f"fixed_criteria doit être dans {ALL_CRITERIAS}, reçu '{self.fixed_criteria}'.")
        if self.ranges is None:
            self.ranges = DEFAULT_RANGES[self.fixed_criteria]

    @property
    def results_dir(self) -> Path:
        """Dossier des csv de vitesse : <results_root>/<critère>/<année>."""
        return self.results_root / self.fixed_criteria / self.year

    @property
    def correlation_dir(self) -> Path:
        """Dossier des résultats de corrélation : <correlation_root>/<critère>/<année>."""
        if self.correlation_root is None:
            raise ValueError("correlation_root n'est pas défini dans AnalysisSettings.")
        return self.correlation_root / self.fixed_criteria / self.year

    @property
    def plotted_criterias(self) -> list[str]:
        """Critères autres que le critère fixe."""
        return [c for c in ALL_CRITERIAS if c != self.fixed_criteria]


# ================================================ NOMMAGE ================================================
def range_label(bounds: list[float]) -> str:
    return f"{bounds[0]:g}-{bounds[1]:g}"


def make_config(settings: AnalysisSettings, bounds: list[float], direction: str) -> WorkflowConfig:
    """Config du workflow pour une tranche du critère fixe et un sens (clé de settings.directions)."""
    return WorkflowConfig(
        **settings.common_config,
        speed_criteria={settings.fixed_criteria: bounds},
        granularity="audiodata",
        resample_fs=settings.fs_rspl,
        **settings.directions[direction],
    )


def speed_csv_name(settings: AnalysisSettings, bounds: list[float], direction: str) -> str:
    """Nom du csv des paramètres de vitesse pour une tranche et un sens."""
    cfg = make_config(settings, bounds, direction)
    return f"speed_data_{cfg.speed_tag}_{direction}_{settings.year}.csv"


def results_csv_name(settings: AnalysisSettings, direction: str) -> str:
    """Nom du csv qui résume le nombre d'audiodata par tranche pour un sens."""
    ranges = settings.ranges
    return (
        f"results_{direction}_{settings.fixed_criteria}_"
        f"[{ranges[0][0]:g}-{ranges[-1][-1]:g}]_{settings.year}.csv"
    )


# ================================== CAS 2 : RELECTURE D'UNE ANALYSE FAITE ==================================
def read_counts(settings: AnalysisSettings, direction: str) -> dict[tuple[str, str], int] | None:
    """Nombre d'audiodata par (sens, tranche) écrit par run_analysis, ou None si le fichier n'existe pas."""
    path = settings.results_dir / results_csv_name(settings, direction)
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=["direction", "range"])["nb_audio_data"].to_dict()


def is_analysis_done(settings: AnalysisSettings, direction: str) -> bool:
    """True si le fichier results existe ET couvre toutes les tranches demandées."""
    counts = read_counts(settings, direction)
    if counts is None:
        return False
    return all((direction, range_label(bounds)) in counts for bounds in settings.ranges)


def load_analysis(settings: AnalysisSettings, directions: list[str]) -> SpeedData:
    """Relit les csv de paramètres de vitesse écrits par run_analysis."""
    speed_data = {}
    for direction in directions:
        counts = read_counts(settings, direction)
        if counts is None:
            raise FileNotFoundError(f"Aucun fichier results pour le sens '{direction}' dans {settings.results_dir}.")
        for bounds in settings.ranges:
            key = (direction, range_label(bounds))
            if counts.get(key, 0) == 0:  # tranche vide (ou non analysée) : rien à relire
                continue
            csv = settings.results_dir / speed_csv_name(settings, bounds, direction)
            speed_data[key] = pd.read_csv(csv, index_col=0, parse_dates=True)
    return speed_data


# ================================== CAS 1 : ANALYSE JAMAIS FAITE ==================================
def run_analysis(settings: AnalysisSettings, directions: list[str]) -> SpeedData:
    """Lance la sélection des audios pour chaque (sens, tranche) et sauvegarde les résultats."""
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    # Prétraitement : une seule fois (construction des audiodata d'une minute)
    # TODO: relire le json du prétraitement (write_json=True) une fois le stockage de nav_epi réglé :
    #  tant que nav_epi n'est pas relu en même temps, il faut refaire le prétraitement complet.
    cfg_prep = make_config(settings, settings.ranges[0], directions[0])
    ads_preprocessed, nav_epi = run_preprocessing(cfg_prep, write_json=False)

    speed_data = {}
    for direction in directions:
        counts = {}  # (direction, range_label) -> nombre d'audiodata
        for bounds in settings.ranges:
            print(
                f"[{direction}] Selection des audios avec {settings.fixed_criteria} "
                f"dans {bounds} {UNITS[settings.fixed_criteria]}."
            )
            cfg = make_config(settings, bounds, direction)
            ads_work, df_speed_params = run_osekit_pipeline(cfg, ads_preprocessed, nav_epi)

            key = (direction, range_label(bounds))
            counts[key] = len(ads_work.data)
            if not ads_work.data:
                continue

            df = df_speed_params.loc[[ad.begin for ad in ads_work.data]]
            df.to_csv(settings.results_dir / speed_csv_name(settings, bounds, direction))
            speed_data[key] = df

        # Écrit en dernier : marqueur "analyse terminée" pour ce sens (inclut les tranches vides)
        (
            pd.Series(counts, name="nb_audio_data")
            .rename_axis(index=["direction", "range"])
            .to_csv(settings.results_dir / results_csv_name(settings, direction))
        )

    return speed_data


def get_speed_data(settings: AnalysisSettings, directions: list[str] | None = None) -> SpeedData:
    """Relit les résultats des sens déjà analysés et lance l'analyse des autres."""
    directions = list(settings.directions) if directions is None else directions
    speed_data = {}
    to_run = []
    for direction in directions:
        if not settings.force_recompute and is_analysis_done(settings, direction):
            print(f"[{direction}] Analyse déjà faite : lecture depuis {settings.results_dir}.")
            speed_data |= load_analysis(settings, [direction])
        else:
            to_run.append(direction)

    if to_run:
        speed_data |= run_analysis(settings, to_run)
    return speed_data


# ================================================ STATISTIQUES ================================================
def compute_speed_stats(
        settings: AnalysisSettings,
        speed_data: SpeedData,
        directions: list[str],
        percentiles: list[float],
) -> pd.DataFrame:
    """Moyenne, médiane, écart-type et percentiles de chaque critère tracé, par tranche et par sens.

    (Extrait de l'ancien plot_results : le calcul est désormais indépendant du tracé.)
    """
    rows = []
    for bounds in settings.ranges:
        label = range_label(bounds)
        for direction in directions:
            if (direction, label) not in speed_data:
                continue
            df = speed_data[(direction, label)]
            for criteria in settings.plotted_criterias:
                v = df[criteria].dropna()
                rows.append(
                    {"fixed_criteria": settings.fixed_criteria, "range": label, "direction": direction,
                     "criteria": criteria, "n": len(v), "mean": v.mean(), "median": v.median(), "std": v.std()}
                    | {f"p{p}": np.percentile(v, p) for p in percentiles}
                )
    return pd.DataFrame(rows)
