"""Workflow d'analyse des données de navigation du glider (disclose).

Organisation, calquée sur le workflow audio :

- ``NavConfig``   : tous les paramètres d'une campagne (chemins, filtres, résolutions).
- ``NavOutput``   : flags pour choisir quelles analyses lancer (comme ``OutputType``).
- fonctions pures : calculs sans effet de bord (vitesse, STW, état pilote, histogrammes...).
- ``NavAnalysis`` : charge les données (paresseusement) et expose les méthodes ``run_*``.
- ``run()``       : point d'entrée.

Exemple
-------
>> from nav_workflow import CAMPAIGN_2025, NavOutput, run
>> run(CAMPAIGN_2025, NavOutput.POSITIVE_BY_DEPTH | NavOutput.GPS_TRACK)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Flag, auto
from functools import cached_property, reduce
from math import ceil
from operator import or_
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from pandas import (
    DataFrame,
    Series,
    Timedelta,
    concat,
    merge_asof,
    read_csv,
    to_datetime,
)

from disclose.utils.glider import plot_detections_with_nav_data
from disclose.utils.visualisation import timeline

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 9,
    },
)


# --------------------------------------------------------------------------- #
# Fonctions pures
# --------------------------------------------------------------------------- #
def elapsed_seconds(timestamps: Series, t0=None) -> np.ndarray:
    """Secondes écoulées depuis ``t0`` (par défaut le premier timestamp)."""
    t0 = timestamps.iloc[0] if t0 is None else t0
    return (timestamps - t0).dt.total_seconds().to_numpy()


def vertical_velocity(nav: DataFrame) -> np.ndarray:
    """Vitesse verticale (cm/s), dérivée de la profondeur (m) par rapport au temps."""
    return np.gradient(nav["Depth"].to_numpy(float), elapsed_seconds(nav["Timestamp"])) * 1e2


def compute_stw(nav: DataFrame, min_abs_pitch_deg: float = 0.0) -> np.ndarray:
    """Speed through water (cm/s), première approximation : |Vz| / sin(pitch)."""
    pitch_deg = nav["Pitch"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        stw = np.abs(vertical_velocity(nav)) / np.sin(np.deg2rad(pitch_deg))
    stw[np.abs(pitch_deg) <= min_abs_pitch_deg] = np.nan
    return stw


def horizontal_velocity(nav: DataFrame) -> np.ndarray:
    """Vitesse horizontale (cm/s) à partir des positions GPS/estimées."""
    from geodistpy import geodist

    coords = nav[["Lat", "Lon"]].to_numpy()
    steps = geodist(coords[:-1], coords[1:], metric="meter")
    cumulated = np.concatenate(([0.0], np.cumsum(steps)))
    return np.gradient(cumulated, elapsed_seconds(nav["Timestamp"])) * 1e2


def get_cauchy_like_nav(nav: DataFrame, time_win: float = 10.0, margin_s: float = 10.0) -> DataFrame:
    """Sélectionne ``time_win`` minutes par heure (échantillonnage type Cauchy 2026)."""
    if not 0 < time_win < 60:
        msg = "time_win must be between 0 and 60 minutes"
        raise ValueError(msg)
    elapsed = elapsed_seconds(nav["Timestamp"])
    return nav[elapsed % 3600 <= time_win * 60 + margin_s]


def _interp_on_nav(nav: DataFrame, timestamps: Series, values: np.ndarray) -> np.ndarray:
    """Interpole ``values`` (définies sur nav) aux instants ``timestamps``."""
    t0 = nav["Timestamp"].iloc[0]
    return np.interp(
        elapsed_seconds(timestamps, t0),
        elapsed_seconds(nav["Timestamp"], t0),
        values,
    )


def _positives_by_bin(
    detections: DataFrame,
    nav: DataFrame,
    values: np.ndarray,
    edges: np.ndarray,
) -> DataFrame:
    """Nombre de détections par tranche de ``values``, pour chaque label."""
    table = DataFrame({"bin_start": edges[:-1]})
    for label, group in detections.groupby("label"):
        at_detection = _interp_on_nav(nav, group["start_datetime"], values)
        at_detection = at_detection[np.isfinite(at_detection)]
        table[label] = np.histogram(at_detection, bins=edges)[0]
    return table


def positives_by_depth(
    detections: DataFrame,
    nav: DataFrame,
    min_depth: float = 0.0,
    max_depth: float = 1000.0,
    resolution: float = 100.0,
    wave_depth: float = 3.0,
) -> DataFrame:
    """Nombre de 10-min positives par tranche de profondeur (m, positive vers le bas)."""
    starts = np.arange(min_depth, max_depth, resolution)
    edges = np.append(starts, max_depth)
    if edges[0] == 0:
        edges[0] = -wave_depth  # incertitude de la vague en surface
    table = _positives_by_bin(detections, nav, -nav["Depth"].to_numpy(float), edges)
    table["bin_start"] = starts
    return table.rename(columns={"bin_start": "Depth"})


def positives_by_speed(
    detections: DataFrame,
    nav: DataFrame,
    resolution: float = 5.0,
    max_speed: float = 70.0,
    min_abs_pitch_deg: float = 0.0,
) -> DataFrame:
    """Nombre de 10-min positives par tranche de STW (cm/s)."""
    starts = np.arange(0, max_speed, resolution)
    edges = np.append(starts, max_speed)
    stw = np.abs(compute_stw(nav, min_abs_pitch_deg))
    stw = np.where(np.isfinite(stw), stw, np.nan)
    # np.interp ne gère pas les NaN : on interpole sur les points valides seulement
    valid = np.isfinite(stw)
    table = _positives_by_bin(detections, nav[valid], stw[valid], edges)
    return table.rename(columns={"bin_start": "Speed"})


def positives_by_navstate(detections: DataFrame, nav: DataFrame) -> DataFrame:
    """Nombre de détections en montée / descente, pour chaque label."""
    matched = merge_asof(
        detections[["start_datetime", "label"]].sort_values("start_datetime"),
        nav[["Timestamp", "NavState"]].sort_values("Timestamp"),
        left_on="start_datetime",
        right_on="Timestamp",
        direction="nearest",
    )
    state = matched["NavState"].fillna("").astype(str)
    matched["phase"] = np.select(
        [state.str.contains("up"), state.str.contains("down")],
        ["ascent", "descent"],
        default="other",
    )
    counts = matched.groupby(["label", "phase"]).size().unstack(fill_value=0)
    return counts.reindex(columns=["ascent", "descent"], fill_value=0)


def _classify_pilot(message: str) -> str | None:
    """Classe l'état du pilote à partir d'un message $SEANAV."""
    try:
        values = [abs(float(x)) for x in message.split(",")[3:7]]
    except ValueError:
        return None
    pitch, ballast = values[:2], values[2:]
    if all(v >= 1000 for v in values):
        return "Auto all"
    if all(v <= 1000 for v in values):
        return "Manual all"
    if any(v >= 1000 for v in pitch):
        return "Pitch auto"
    if any(v >= 1000 for v in ballast):
        return "Ballast auto"
    return None


def get_pilot_state(command_log: DataFrame, min_cycle: int = 5) -> DataFrame:
    """État du pilote (auto/manuel) de chaque yo, d'après le log console."""
    seanav = command_log[
        command_log["Message"].str.contains("$SEANAV", regex=False)
        & (command_log["Cycle"] > min_cycle)
    ]
    seanav = seanav.drop_duplicates(subset="Cycle", keep="last").copy()
    seanav["Pilot_state"] = seanav["Message"].map(_classify_pilot)
    return seanav[["Cycle", "Pilot_state"]]


def get_surfacings(nav: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Épisodes 'Transmitting' : une ligne par surfacing (première/dernière position).

    Returns
    -------
    surfacings: DataFrame
        Index ``episode_id`` ; colonnes yo, t_first, t_last, lat/lon_first, lat/lon_last,
        drift_m (dérive en surface), since_previous_m (distance depuis le surfacing précédent).
    transmitting: DataFrame
        Lignes de nav appartenant à un épisode 'Transmitting'.
    """
    from geodistpy import geodist

    is_tx = nav["NavState"].eq("Transmitting")
    episode = (is_tx != is_tx.shift()).cumsum()
    transmitting = nav[is_tx].assign(episode_id=episode[is_tx])
    grouped = transmitting.groupby("episode_id")

    surf = DataFrame(
        {
            "yo": grouped["yo"].first(),
            "t_first": grouped["Timestamp"].first(),
            "t_last": grouped["Timestamp"].last(),
            "lat_first": grouped["Lat"].first(),
            "lon_first": grouped["Lon"].first(),
            "lat_last": grouped["Lat"].last(),
            "lon_last": grouped["Lon"].last(),
        },
    )
    first = surf[["lat_first", "lon_first"]].to_numpy()
    last = surf[["lat_last", "lon_last"]].to_numpy()
    surf["drift_m"] = geodist(first, last, metric="meter")
    # last_i -> first_{i+1} : trajet entre deux surfacings
    surf["since_previous_m"] = np.concatenate(
        ([np.nan], geodist(last[:-1], first[1:], metric="meter")),
    )
    return surf, transmitting


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class NavOutput(Flag):
    """Analyses à lancer (combinables avec ``|``)."""

    TIMELINE = auto()
    DETECTIONS_DEPTH = auto()
    POSITIVE_BY_DEPTH = auto()
    POSITIVE_BY_SPEED = auto()
    NAVSTATE = auto()
    GPS_TRACK = auto()
    SURFACE_DRIFT = auto()
    SPEED_PROFILE = auto()


ALL_OUTPUTS = reduce(or_, NavOutput)


@dataclass
class NavConfig:
    """Paramètres d'une campagne glider.

    Parameters
    ----------
    name: str
        Nom de la campagne (préfixe des figures exportées).
    nav_csv: Path
        Fichier de navigation (colonnes Timestamp, Lat, Lon, Depth, Pitch, yo, NavState).
    detections_csv: Path | None
        Détections au format APLOSE (start_datetime, end_datetime, label).
    console_csv: Path | None
        Log console du glider (séparateur ``;``, colonnes Date, Time, Cycle, Message).
        Sert à déterminer l'état du pilote (auto/manuel).
    bathy_tif: Path | None
        Grille bathymétrique GEBCO (raster), pour le profil du fond.
    contours_shp: Path | None
        Shapefile de contours bathymétriques pour la carte.
    contours_utm_zone, contours_southern: int, bool
        CRS du shapefile (UTM) : doit correspondre à son fichier .prj.
    yo_min, yo_max: int | None
        Intervalle de yo analysé pour les vitesses (bornes incluses).
    map_extent: tuple
        (lon_min, lon_max, lat_min, lat_max) de la carte.
    depth_resolution, max_depth, wave_depth: float
        Tranches de profondeur (m) ; ``wave_depth`` absorbe l'incertitude en surface.
    speed_resolution, max_speed: float
        Tranches de vitesse (cm/s).
    min_abs_pitch_deg: float
        Les points avec |pitch| <= ce seuil donnent une STW NaN (division par sin(pitch)).
    min_cycle_pilot: int
        Cycles ignorés pour l'état du pilote (cycle <= valeur).
    detection_label: str | None
        Label tracé dans DETECTIONS_DEPTH (None = tous).
    ticks: Timedelta
        Pas des ticks de ``plot_detections_with_nav_data``.
    depth_ylim: tuple | None
        Limites y de DETECTIONS_DEPTH. None = (fond min, 50).
    cauchy_like: bool
        Si True, les vitesses sont calculées sur 10 min/heure (cf. ``get_cauchy_like_nav``).
    no_surfacing_yos: tuple[int, ...]
        yo sans remontée en surface (zones grisées sur le tracé de dérive).
    output_dir: Path | None
        Si renseigné, les figures sont sauvegardées en png dans ce dossier.
    show: bool
        Afficher les figures (sinon elles sont fermées après sauvegarde).
    """

    name: str
    nav_csv: Path
    detections_csv: Path | None = None
    console_csv: Path | None = None
    bathy_tif: Path | None = None
    contours_shp: Path | None = None
    contours_utm_zone: int = 37
    contours_southern: bool = True
    yo_min: int | None = None
    yo_max: int | None = None
    map_extent: tuple[float, float, float, float] = (77.0, 78.5, -38.0, -37.0)
    depth_resolution: float = 250.0
    max_depth: float = 1000.0
    wave_depth: float = 3.0
    speed_resolution: float = 5.0
    max_speed: float = 70.0
    min_abs_pitch_deg: float = 0.0
    min_cycle_pilot: int = 5
    detection_label: str | None = "Australian pygmy blue whale song"
    ticks: Timedelta = Timedelta("1D")
    depth_ylim: tuple[float, float] | None = None
    cauchy_like: bool = False
    no_surfacing_yos: tuple[int, ...] = ()
    output_dir: Path | None = None
    show: bool = True


# --------------------------------------------------------------------------- #
# Analyse
# --------------------------------------------------------------------------- #
class NavAnalysis:
    """Charge les données d'une campagne et expose les analyses ``run_*``."""

    _RUNNERS = (
        (NavOutput.TIMELINE, "run_timeline"),
        (NavOutput.DETECTIONS_DEPTH, "run_detections_depth"),
        (NavOutput.POSITIVE_BY_DEPTH, "run_positive_by_depth"),
        (NavOutput.POSITIVE_BY_SPEED, "run_positive_by_speed"),
        (NavOutput.NAVSTATE, "run_navstate"),
        (NavOutput.GPS_TRACK, "run_gps_track"),
        (NavOutput.SURFACE_DRIFT, "run_surface_drift"),
        (NavOutput.SPEED_PROFILE, "run_speed_profile"),
    )

    def __init__(self, config: NavConfig) -> None:
        self.config = config
        self.results: dict[str, DataFrame] = {}
        if config.output_dir is not None:
            config.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- données -------------------------------------------------------- #
    @cached_property
    def command_log(self) -> DataFrame | None:
        if self.config.console_csv is None:
            return None
        log = read_csv(self.config.console_csv, sep=";")
        log["Timestamp"] = to_datetime(
            log["Date"] + " " + log["Time"],
            format="%d/%m/%Y %H:%M:%S",
        )
        return log.drop(columns=["Date", "Time"])

    @cached_property
    def nav(self) -> DataFrame:
        nav = (
            read_csv(self.config.nav_csv, parse_dates=["Timestamp"])
            .sort_values("Timestamp")
            .reset_index(drop=True)
        )
        if self.command_log is not None:
            states = get_pilot_state(self.command_log, self.config.min_cycle_pilot)
            mapping = dict(zip(states["Cycle"], states["Pilot_state"], strict=True))
            nav["Pilot_state"] = nav["yo"].map(mapping).fillna("None")
        return nav

    @cached_property
    def detections(self) -> DataFrame:
        if self.config.detections_csv is None:
            msg = "detections_csv must be set in the NavConfig for this analysis."
            raise ValueError(msg)
        return read_csv(
            self.config.detections_csv,
            parse_dates=["start_datetime", "end_datetime"],
        )

    @cached_property
    def nav_interval(self) -> DataFrame:
        """Nav restreinte aux yo [yo_min, yo_max] (et à 10 min/h si cauchy_like)."""
        nav, cfg = self.nav, self.config
        if cfg.yo_min is not None:
            nav = nav[nav["yo"] >= cfg.yo_min]
        if cfg.yo_max is not None:
            nav = nav[nav["yo"] <= cfg.yo_max]
        return get_cauchy_like_nav(nav) if cfg.cauchy_like else nav

    @cached_property
    def seafloor(self) -> np.ndarray:
        """Profondeur du fond (m, négative) sous chaque point de nav.

        GEBCO Compilation Group (2026) GEBCO 2026 Grid
        (doi: 10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa)
        """
        import rasterio

        if self.config.bathy_tif is None:
            msg = "bathy_tif must be set in the NavConfig for this analysis."
            raise ValueError(msg)
        coords = list(zip(self.nav["Lon"], self.nav["Lat"]))
        with rasterio.open(self.config.bathy_tif) as src:  # un seul appel sample()
            return np.array([v[0] for v in src.sample(coords)])

    @cached_property
    def surfacings(self) -> tuple[DataFrame, DataFrame]:
        return get_surfacings(self.nav)

    # ---- utilitaires de figure ------------------------------------------ #
    def _finish(self, fig: plt.Figure, name: str) -> None:
        cfg = self.config
        if cfg.output_dir is not None:
            fig.savefig(cfg.output_dir / f"{cfg.name}_{name}.png", dpi=150)
        if cfg.show:
            plt.show()
        else:
            plt.close(fig)

    @staticmethod
    def _small_multiples(table: DataFrame, x: str, width: float, xlabel: str) -> plt.Figure:
        labels = [c for c in table.columns if c != x]
        ncols = 4
        fig, axs = plt.subplots(ceil(len(labels) / ncols), ncols, layout="constrained", squeeze=False)
        axs = axs.ravel()
        for ax, label in zip(axs, labels, strict=False):
            ax.bar(table[x], table[label], width=width)
            ax.set_title(label)
        for ax in axs[len(labels):]:
            ax.set_visible(False)
        fig.supxlabel(xlabel)
        fig.supylabel("positive 10-min")
        return fig

    @staticmethod
    def _grouped_bars(table: DataFrame, x: str, xlabel: str) -> plt.Figure:
        fig, ax = plt.subplots(layout="constrained")
        res = ax.grouped_bar(table.drop(columns=x), tick_labels=table[x], group_spacing=0.5)
        for container in res.bar_containers:
            ax.bar_label(container, padding=3)
        ax.set_ylabel("positive 10-min")
        ax.set_xlabel(xlabel)
        ax.legend()
        return fig

    # ---- analyses --------------------------------------------------------- #
    def run_timeline(self) -> None:
        fig, ax = plt.subplots(1, 1)
        timeline(self.detections, ax=ax)
        ax.set_title(f"Results {self.config.name}")
        fig.tight_layout()
        self._finish(fig, "timeline")

    def run_detections_depth(self) -> None:
        cfg = self.config
        det = self.detections
        if cfg.detection_label is not None:
            det = det[det["label"] == cfg.detection_label]
        plot_detections_with_nav_data(df=det, nav=self.nav, criterion="Depth", ticks=cfg.ticks)
        fig = plt.gcf()
        ax = fig.gca()
        if cfg.bathy_tif is not None:
            sea = self.seafloor
            ax.plot(self.nav["Timestamp"], sea, "--k", label="fond marin")
            ax.fill_between(self.nav["Timestamp"], np.nanmin(sea), sea, color="red", alpha=0.2)
            ax.set_ylim(cfg.depth_ylim or (np.nanmin(sea), 50))
        ax.legend()
        self._finish(fig, "detections_depth")

    def run_positive_by_depth(self) -> DataFrame:
        cfg = self.config
        table = positives_by_depth(
            self.detections,
            self.nav,
            max_depth=cfg.max_depth,
            resolution=cfg.depth_resolution,
            wave_depth=cfg.wave_depth,
        )
        self.results["positive_by_depth"] = table
        self._finish(self._grouped_bars(table, "Depth", "Depth [m]"), "positive_depth_grouped")
        fig = self._small_multiples(table, "Depth", cfg.depth_resolution, "Depth [m]")
        self._finish(fig, "positive_depth")
        return table

    def run_positive_by_speed(self) -> DataFrame:
        cfg = self.config
        table = positives_by_speed(
            self.detections,
            self.nav,
            resolution=cfg.speed_resolution,
            max_speed=cfg.max_speed,
            min_abs_pitch_deg=cfg.min_abs_pitch_deg,
        )
        self.results["positive_by_speed"] = table
        self._finish(self._grouped_bars(table, "Speed", "Speed [cm/s]"), "positive_speed_grouped")
        fig = self._small_multiples(table, "Speed", cfg.speed_resolution / 2, "Speed [cm/s]")
        self._finish(fig, "positive_speed")
        return table

    def run_navstate(self) -> DataFrame:
        counts = positives_by_navstate(self.detections, self.nav)
        self.results["navstate"] = counts
        ncols = 4
        fig, axs = plt.subplots(ceil(len(counts) / ncols), ncols, layout="constrained", squeeze=False)
        axs = axs.ravel()
        for ax, (label, row) in zip(axs, counts.iterrows(), strict=False):
            ax.pie(row.to_numpy(), labels=row.index, autopct="%1.1f%%")
            ax.set_title(label)
        for ax in axs[len(counts):]:
            ax.set_visible(False)
        self._finish(fig, "navstate")
        return counts

    def run_gps_track(self) -> None:
        import cartopy.crs as ccrs
        import cartopy.io.shapereader as shpreader
        from cartopy.feature import ShapelyFeature

        cfg = self.config
        surf, _ = self.surfacings
        projection = ccrs.PlateCarree()

        fig, ax = plt.subplots(subplot_kw={"projection": projection}, figsize=(10, 5))
        if cfg.contours_shp is not None:
            geometries = list(shpreader.Reader(str(cfg.contours_shp)).geometries())
            crs = ccrs.UTM(zone=cfg.contours_utm_zone, southern_hemisphere=cfg.contours_southern)
            ax.add_feature(
                ShapelyFeature(geometries, crs, facecolor="none", edgecolor="black", linewidth=0.3),
            )
        ax.plot(self.nav["Lon"], self.nav["Lat"], c="red", alpha=0.5, transform=projection,
                label="estimation+gps")
        # points GPS : première et dernière position de chaque surfacing
        gps = concat(
            [
                surf[["t_first", "lat_first", "lon_first"]].set_axis(["t", "Lat", "Lon"], axis=1),
                surf[["t_last", "lat_last", "lon_last"]].set_axis(["t", "Lat", "Lon"], axis=1),
            ],
        ).sort_values("t").drop_duplicates(subset=["Lat", "Lon"])
        ax.scatter(gps["Lon"], gps["Lat"], s=10, c="black", marker="o", transform=projection)
        ax.plot(gps["Lon"], gps["Lat"], "--", c="black", transform=projection, label="gps only")
        ax.set_extent(cfg.map_extent, crs=projection)
        ax.coastlines(resolution="50m")
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        ax.legend()
        self._finish(fig, "gps_track")

    def run_surface_drift(self) -> DataFrame:
        surf, _ = self.surfacings
        self.results["surfacings"] = surf
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 4), constrained_layout=True)

        ax1.scatter(surf["yo"], surf["since_previous_m"], color="r", marker="*")
        for i, yo in enumerate(self.config.no_surfacing_yos):
            ax1.axvspan(yo - 0.5, yo + 0.5, color="grey", alpha=0.3,
                        label="no surfacing" if i == 0 else None)
        ax1.set_ylabel("Distance (m)")
        ax1.set_xlabel("n° de yo")
        ax1.set_title("Distance entre chaque surfacing")
        ax1.grid()
        if self.config.no_surfacing_yos:
            ax1.legend()

        ax2.scatter(surf["t_first"], surf["drift_m"], color="k", marker="*")
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d-%H:%M"))
        ax2.set_ylabel("Dérive (m)")
        ax2.set_xlabel("Time %d-%H:%M")
        ax2.set_title("Dérive en surface")
        ax2.grid()
        self._finish(fig, "surface_drift")
        return surf

    def run_speed_profile(self) -> None:
        nav = self.nav_interval
        vz = vertical_velocity(nav)
        stw = compute_stw(nav, self.config.min_abs_pitch_deg)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
        sc = ax1.scatter(nav["Timestamp"], -nav["Depth"], c=np.abs(vz), cmap="jet", vmin=0, vmax=20)
        ax1.invert_yaxis()
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Depth")
        ax1.grid()
        fig.colorbar(sc, ax=ax1, label=r"$|V_z|$ en cm/s")

        ax2.scatter(nav["Timestamp"], np.abs(stw), marker="o", label="STW", s=3)
        ax2.set_ylim(0, 55)
        ax2.legend(markerscale=3)
        ax2.set_xlabel("Time")
        ax2.set_ylabel("STW [cm/s]")
        ax2.grid()
        self._finish(fig, "speed_profile")

    # ---- orchestration ---------------------------------------------------- #
    def run(self, outputs: NavOutput = ALL_OUTPUTS) -> None:
        """Lance les analyses demandées."""
        for flag, method in self._RUNNERS:
            if flag in outputs:
                logger.info("Running %s (%s)...", flag.name, self.config.name)
                getattr(self, method)()


def run(config: NavConfig, outputs: NavOutput = ALL_OUTPUTS) -> NavAnalysis:
    """Point d'entrée : analyse une campagne et retourne l'objet pour exploration."""
    analysis = NavAnalysis(config)
    analysis.run(outputs)
    return analysis


# --------------------------------------------------------------------------- #
# Campagnes
# --------------------------------------------------------------------------- #
_ROOT = Path(r"L:\acoustock\DATASETS")
_BATHY = Path(r"U:\STAGE_GLIDER\ANALYSE\data\depth_grid.tif")
_CONTOURS = _ROOT / "OHAGEODAMS" / "carto" / "layers" / "bathy_contours.shp"

_M58 = _ROOT / "GLIDER" / "DATA" / "MISSION_58_OHAGEODAMS_2024"
CAMPAIGN_2024 = NavConfig(
    name="M058_2024",
    nav_csv=_M58 / "APRES_MISSION" / "NAV" / "nav24.csv",
    console_csv=_M58 / "APRES_MISSION" / "NAV" / "SEA034_M058.console.csv",
    detections_csv=_M58 / "ANALYSES" / "APLOSE" / "2024BF_sortedresults.csv",
    bathy_tif=_BATHY,
    contours_shp=_CONTOURS,
    # yo_min=???,
)
# todo: verifier et renseigner le yo min et max de chaque campagne
_M60 = _ROOT / "GLIDER" / "DATA" / "MISSION_60_OHAGEODAMS_2025"
CAMPAIGN_2025 = NavConfig(
    name="M060_2025",
    nav_csv=_M60 / "APRES_MISSION" / "NAV" / "nav25.csv",
    console_csv=_M60 / "APRES_MISSION" / "NAV" / "SEA034_M060.console.csv",
    detections_csv=_M60 / "ANALYSES" / "APLOSE" / "2025BF_sortedresults.csv",
    bathy_tif=_BATHY,
    contours_shp=_CONTOURS,
    yo_min=6,
)

_M62 = _ROOT / "GLIDER" / "DATA" / "MISSION_62_OHAGEODAMS_2026"
CAMPAIGN_2026 = NavConfig(
    name="M062_2026",
    nav_csv=_M62 / "APRES_MISSION" / "NAV" / "nav26.csv",
    console_csv=_M62 / "APRES_MISSION" / "NAV" / "SEA034_M062.console.csv",
    detections_csv=_M62 / "PROCESSED" / "APLOSE" / "2026BF_sortedresults.csv",
    bathy_tif=_BATHY,
    contours_shp=_CONTOURS,
    yo_min=27,
    yo_max=47,
    no_surfacing_yos=(18, 48, 50, 52, 55, 57),
)


if __name__ == "__main__":
    import matplotlib as mpl

    mpl.use("TkAgg")
    logging.basicConfig(level=logging.INFO)

    analysis = run(
        CAMPAIGN_2025,
        NavOutput.POSITIVE_BY_DEPTH | NavOutput.POSITIVE_BY_SPEED | NavOutput.GPS_TRACK,
    )