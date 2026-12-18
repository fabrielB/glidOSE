"""Outils pour corréler le niveau de bruit (par bande de fréquence) aux critères de vitesse.

Chaîne de traitement :
    1) build_correlation_tables : pour chaque (sens, tranche), lit les PSD, calcule le niveau dans
       chaque bande et l'associe aux critères de vitesse de la même audiodata (1 min).
       -> un fichier csv PAR BANDE dans settings.correlation_dir  (index "begin").
    2) read_band_tables         : relit ces fichiers.
    3) compute_correlations     : un coefficient (r, p, n) par bande, critère et sens.
    4) plot_scatter / plot_correlation_vs_frequency : nuages de points et courbe r(f).

"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from glidOSE.psd_analysis.config import WorkflowConfig
from glidOSE.speed_analysis.speed_data_tools import (
    ALL_CRITERIAS,
    COLORS,
    UNITS,
    AnalysisSettings,
    get_speed_data,
    make_config,
    range_label,
)

Band = tuple[float, float]  # (f_min, f_max) en Hz, f_min inclus, f_max exclu

# Noms des dimensions de la DataArray de PSD renvoyée par load_psd() -> A ADAPTER à ton netcdf
TIME_DIM = "datetime"
FREQ_DIM = "frequency_bins"

LEVEL_COLUMN = "level_db"  # dB re 1 µPa²/Hz
MATCH_TOLERANCE = "1s"  # écart max entre le début d'une audiodata (nav) et le temps de la PSD
MIN_SAMPLES = 10  # nombre minimal d'audiodata pour calculer un coefficient

# Nom des variables du netcdf
PSD_VAR = "millidecade_bands"

# ================================================ BANDES ================================================
def make_bands(f_start: float, f_stop: float, step: float) -> list[Band]:
    """Bandes consécutives [lo, lo+step[ de f_start à f_stop.

    Les bandes hybrid millidécade sont centrées sur des entiers jusqu'à 455 Hz et larges de 1 Hz
    (Martin et al., 2021) : make_bands(0.5, 100.5, 1.0) donne donc une bande = un bin de 1 à 100 Hz.
    """
    nb = round((f_stop - f_start) / step)
    return [(f_start + i * step, f_start + (i + 1) * step) for i in range(nb)]

def make_decidecade_bands(f_pivot: float, nb: int) -> list[Band]:
    # return[(10**(n/10)*f_pivot, 10**(n/10)*f_pivot) for n in range(nb)]
    return[(10**(-1/20)*(10**(n/10)*f_pivot), 10**(+1/20)*(10**(n/10)*f_pivot)) for n in range(nb)]

def band_label(band: Band) -> str:
    return f"{band[0]:g}-{band[1]:g}Hz"


def nearest_band(bands: list[Band], f_hz: float) -> Band:
    """Bande dont le centre est le plus proche de f_hz."""
    return min(bands, key=lambda b: abs((b[0] + b[1]) / 2 - f_hz))


def band_csv_path(settings: AnalysisSettings, band: Band) -> Path:
    return settings.correlation_dir / f"band_{band_label(band)}_{settings.year}.csv"


# ================================================ NIVEAUX PAR BANDE ================================================
def to_naive_utc(index: pd.Index | np.ndarray) -> pd.DatetimeIndex:
    """Index temporel naïf en UTC (pour comparer des temps de sources différentes)."""
    idx = pd.DatetimeIndex(index)
    return idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx


def band_levels(psd_data: xr.Dataset, bands: list[Band]) -> pd.DataFrame:
    """Average PSD level (dB re 1 µPa²/Hz) in each band, for each psd time bin.

    La moyenne est faite en puissance linéaire puis reconvertie en dB,
    comme recommandé par Martin et al. (2021).
    """
    psd_db = psd_data.copy()[PSD_VAR]
    psd_time_bins = psd_data[TIME_DIM].values
    freqs = psd_db[FREQ_DIM]
    power = 10.0 ** (psd_db / 10.0)
    columns = {}
    for lo, hi in bands:
        in_band = (freqs >= lo) & (freqs < hi)
        if not bool(in_band.any()):
            continue
        mean_power = power.where(in_band, drop=True).mean(FREQ_DIM)
        columns[(lo, hi)] = 10.0 * np.log10(mean_power.values)
    return pd.DataFrame(columns, index=to_naive_utc(psd_time_bins))


# ================================================ CONSTRUCTION DES TABLEAUX ================================================
def build_correlation_tables(
        settings: AnalysisSettings,
        bands: list[Band],
        load_psd: Callable[[WorkflowConfig], xr.DataSet],
        directions: list[str] | None = None,
) -> None:
    """Writes one csv file for each frequency band: speed_criteria + noise level for each audiodata.
    Only freq bands which files doesn't exist are recomputed, except if settings.force_recompute is True.
    PSD of each (direction, range) combination are read once for the computation of all freq bands

    Parameters
    ----------
    load_psd: cfg -> PSD Dataset.
        function in charge of loading/creating the PSD data from netcdf files created by run_pypam_psd_analysis
    """
    directions = list(settings.directions) if directions is None else directions
    todo = bands if settings.force_recompute else [b for b in bands if not band_csv_path(settings, b).exists()]
    if not todo:
        print(f"Tous les fichiers de bande existent déjà dans {settings.correlation_dir}.")
        return

    speed_data = get_speed_data(settings, directions)
    bounds_by_label = {range_label(b): b for b in settings.ranges}
    parts: dict[Band, list[pd.DataFrame]] = {band: [] for band in todo}

    for (direction, label), speed_df in speed_data.items():
        cfg = make_config(settings, bounds_by_label[label], direction, audio_export=True)
        levels = band_levels(load_psd(cfg), todo).sort_index()

        speed = speed_df.copy()
        speed.index = to_naive_utc(speed.index)
        speed = speed.sort_index()
        # Diagnostic appariement temporel
        # print(f"\n========== DIAGNOSTIC {direction} | {label} ==========")
        #
        # for name, idx in [("SPEED", speed.index), ("PSD", levels.index)]:
        #     print(f"\n{name}")
        #     print(f"  Nombre       : {len(idx)}")
        #     print(f"  Début        : {idx.min()}")
        #     print(f"  Fin          : {idx.max()}")
        #     print(f"  Timezone     : {idx.tz}")
        #     print(f"  Trié         : {idx.is_monotonic_increasing}")
        #     print(f"  Doublons     : {idx.has_duplicates}")
        #     print(f"  Premières dates : {idx[:5].tolist()}")
        #
        # if len(speed) and len(levels):
        #     comparison = pd.merge_asof(
        #         pd.DataFrame({"speed_time": speed.index.astype("datetime64[ns]")}),
        #         pd.DataFrame({"psd_time": levels.index}),
        #         left_on="speed_time",
        #         right_on="psd_time",
        #         direction="nearest",
        #     )
        #     delta = (
        #         comparison["psd_time"] - comparison["speed_time"]
        #     ).dt.total_seconds()
        #
        #     print("\nÉCARTS TEMPORELS")
        #     print(delta.abs().describe())
        #     print(f"  Appariements à 1 s : {(delta.abs() <= 1).sum()}/{len(delta)}")
        #     print("  Premiers écarts :", delta.head(10).tolist())


        # Aligns timstamps index of band levels in levels dataframe with speed_df timestamps (tolerance 1s)
        aligned = levels.reindex(speed.index, method="nearest", tolerance=pd.Timedelta(MATCH_TOLERANCE))
        # Check if begining timestamps of speed_df are the same as those of psd computation (should be the same within 1s tolerance for good correlation analysis)
        nb_matched = int(aligned.notna().any(axis=1).sum()) if not aligned.empty else 0
        print(f"[{direction}] {settings.fixed_criteria} {label} : {nb_matched}/{len(speed)} audiodata appariées.")

        for band in todo:
            if band not in aligned.columns:
                continue
            table = speed.assign(direction=direction, range=label, **{LEVEL_COLUMN: aligned[band].to_numpy()})
            parts[band].append(table.dropna(subset=[LEVEL_COLUMN]))

    settings.correlation_dir.mkdir(parents=True, exist_ok=True)
    for band, tables in parts.items():
        if not tables:
            continue
        pd.concat(tables).sort_index().rename_axis("begin").to_csv(band_csv_path(settings, band))


def read_band_tables(settings: AnalysisSettings, bands: list[Band]) -> dict[Band, pd.DataFrame]:
    """Relit les csv de bande déjà écrits (les bandes absentes sont signalées et ignorées)."""
    tables = {}
    for band in bands:
        path = band_csv_path(settings, band)
        if not path.exists():
            print(f"Fichier absent pour la bande {band_label(band)} : ignoré.")
            continue
        tables[band] = pd.read_csv(path, index_col="begin", parse_dates=True)
    return tables


# ================================================ CORRELATION ================================================
def compute_correlations(
        tables: dict[Band, pd.DataFrame],
        method: str = "pearson",
        by_slice: bool = False,
) -> pd.DataFrame:
    """Coefficient de corrélation entre le niveau de bruit et chaque critère, par bande et par sens.

    Parameters
    ----------
    method: "pearson" (relation linéaire) ou "spearman" (corrélation de rang).
    by_slice: si True, un coefficient par tranche du critère fixe (colonne "range") en plus du sens.
    """
    corr_functions = {"pearson": stats.pearsonr, "spearman": stats.spearmanr}
    if method not in corr_functions:
        raise ValueError(f"method doit être dans {list(corr_functions)}, reçu '{method}'.")
    corr = corr_functions[method]

    group_cols = ["direction"] + (["range"] if by_slice else [])
    rows = []
    for (lo, hi), table in tables.items():
        criteria = [c for c in ALL_CRITERIAS if c in table.columns]
        for keys, group in table.groupby(group_cols):
            keys = keys if isinstance(keys, tuple) else (keys,)
            for criterion in criteria:
                sub = group[[criterion, LEVEL_COLUMN]].dropna()
                if len(sub) < MIN_SAMPLES or sub[criterion].nunique() < 2:
                    continue
                r, p = corr(sub[criterion], sub[LEVEL_COLUMN])
                rows.append(
                    {"f_lo": lo, "f_hi": hi, "f_center": (lo + hi) / 2, "criterion": criterion,
                     "method": method, "n": len(sub), "r": r, "p": p} | dict(zip(group_cols, keys))
                )
    return pd.DataFrame(rows)


# ================================================ TRACES ================================================
def plot_scatter(table: pd.DataFrame, band: Band, criteria: list[str]) -> plt.Figure:
    """Nuage de points niveau de bruit vs chaque critère, un panneau par critère, up/down superposés."""
    criteria = [c for c in criteria if c in table.columns]
    fig, axs = plt.subplots(1, len(criteria), figsize=(5 * len(criteria), 4), constrained_layout=True, squeeze=False)
    fig.suptitle(f"Bande {band_label(band)}")
    for ax, criterion in zip(axs[0], criteria):
        for direction, group in table.groupby("direction"):
            ax.scatter(group[criterion], group[LEVEL_COLUMN], s=4, alpha=0.4,
                       color=COLORS[direction], label=f"{direction} (n={len(group)})")
        ax.set_xlabel(f"{criterion} [{UNITS.get(criterion, '')}]")
        ax.set_ylabel("niveau [dB re 1 µPa²/Hz]")
        ax.set_xscale("log");
        ax.legend()
    return fig

def plot_scatter_all_bands(
    tables: dict[Band,pd.DataFrame], bands: list[Band], criteria: str) -> plt.Figure:
    """Scatter plots of band level vs speed criteria, one ax per band, up/down overlapped"""
    fig, axs = plt.subplots(int(np.ceil(len(bands)/3)), 3, figsize=(5 * len(criteria), 4), constrained_layout=True, squeeze=False)
    axs = axs.flatten()
    print(axs)
    fig.supxlabel(f"{criteria} [{UNITS.get(criteria, '')}]")
    fig.supylabel("niveau [dB re 1 µPa²/Hz]")
    for i, band in enumerate(bands):
        ax = axs[i]
        table = tables[band]
        if criteria not in table.columns:
            continue
        for direction, group in table.groupby("direction"):
            ax.scatter(group[criteria], group[LEVEL_COLUMN], s=4, alpha=0.4,
                       color=COLORS[direction], label=f"{direction} (n={len(group)})")
        ax.legend()
        ax.set_xscale("log");
        ax.set_title(f"{band_label(band)} [{UNITS.get(band, '')}]")
    return fig

def plot_correlation_vs_frequency(
        corr_df: pd.DataFrame,
        criteria: list[str],
        log_freq: bool = True,
        reference_hz: float | None = None,
) -> plt.Figure:
    """Coefficient de corrélation en fonction de la fréquence, un panneau par critère.

    Si corr_df contient une colonne "range" (by_slice=True), une courbe par (sens, tranche).
    reference_hz : trace une ligne verticale (ex : 20 Hz) comme repère.
    """
    method = corr_df["method"].iloc[0]
    criteria = [c for c in criteria if c in set(corr_df["criterion"])]
    fig, axs = plt.subplots(
        1, len(criteria), figsize=(5 * len(criteria), 4), constrained_layout=True, squeeze=False, sharey=True,
    )
    group_cols = ["direction"] + (["range"] if "range" in corr_df.columns else [])

    for ax, criterion in zip(axs[0], criteria):
        sub_df = corr_df[corr_df["criterion"] == criterion]
        for keys, group in sub_df.groupby(group_cols):
            keys = keys if isinstance(keys, tuple) else (keys,)
            group = group.sort_values("f_center")
            ax.plot(group["f_center"], group["r"], color=COLORS[keys[0]], linewidth=1.2,
                    label=" ".join(map(str, keys)))
        ax.axhline(0.0, color="k", linewidth=0.5)
        if reference_hz is not None:
            ax.axvline(reference_hz, color="grey", linestyle="--", linewidth=1)
        if log_freq:
            ax.set_xscale("log")
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlabel("fréquence [Hz]")
        ax.set_ylabel(f"coefficient de corrélation ({method})")
        ax.set_title(f"niveau vs {criterion}")
        ax.legend()
    return fig
