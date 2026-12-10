from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from glidOSE.psd_analysis.config import SPEED_KEYS


EPISODE_COLUMNS = {"stw": "Average STW", "pitch": "Average Pitch", "vz": "Average Vz", "ballast": "Average Ballast"}
INTERVAL_COLUMNS = ("Beginning timestamps", "End timestamps")

STATE_COLUMNS = ["Pilot_state", "NavState"]
VERTICAL_STATES = ["Going up", "Going down"]


def elapsed_seconds(timestamps: pd.Series, t0=None) -> np.ndarray:
    """Secondes écoulées depuis ``t0`` (par défaut le premier timestamp)."""
    t0 = timestamps.iloc[0] if t0 is None else t0
    return (timestamps - t0).dt.total_seconds().to_numpy()

def vertical_velocity(nav: pd.DataFrame) -> np.ndarray:
    """Vitesse verticale (cm/s), dérivée de la profondeur (m) par rapport au temps."""
    return np.gradient(nav["Depth"].to_numpy(float), elapsed_seconds(nav["Timestamp"])) * 1e2


def compute_stw(nav: pd.DataFrame, min_abs_pitch_deg: float = 0.0) -> np.ndarray:
    """Speed through water (cm/s), première approximation : |Vz| / sin(pitch)."""
    pitch_deg = nav["Pitch"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        stw = np.abs(vertical_velocity(nav)) / np.sin(np.deg2rad(pitch_deg))
    stw[np.abs(pitch_deg) <= min_abs_pitch_deg] = np.nan
    return stw



def within(x: float | pd.Series, lo: float, hi: float) -> bool | pd.Series:
    """Check whether values fall within the half-open interval [lo, hi)."""
    return (x >= lo) & (x < hi)

def get_pilot_noise(noise_hist: pd.DataFrame) -> pd.DataFrame:
    """Extract pilot noise intervals from non-zero control activity.

    An interval is considered noisy when at least one of the Ballast,
    Angular or Linear control parameters is non-zero.

    Parameters
    ----------
    noise_hist : pandas.DataFrame
        Pilot noise history containing a Timestamp column and the
        Ballast, Angular and Linear control parameters.

    Returns
    -------
    pandas.DataFrame
        Noise intervals with start and end timestamps.
    """
    noise_hist = noise_hist.sort_values("Timestamp").copy()
    if noise_hist.empty:
        raise ValueError("The pilot noise history DataFrame must not be empty.")
    zeros_mask = (
        noise_hist[["Ballast", "Angular", "Linear"]] == 0
    ).all(axis=1)

    # Ignorer une éventuelle ligne de fin isolée au début
    if zeros_mask.iloc[0]:
        noise_hist = noise_hist.iloc[1:, :]
        zeros_mask = zeros_mask.iloc[1:]

    noise_episode = zeros_mask.cumsum() + 1
    noise_episode[zeros_mask] -= 1

    noise_hist = noise_hist.assign(episode_id=noise_episode)

    grouped = noise_hist.groupby("episode_id")["Timestamp"]

    return pd.DataFrame({
        INTERVAL_COLUMNS[0]: grouped.first(),
        INTERVAL_COLUMNS[1]: grouped.last(),
    }).reset_index(drop=True)


def select_episodes(
    episodes: pd.DataFrame,
    states: list[str],
    pilot_state: str | None = None,
    speed_criteria: dict | None = None,
    granularity: str | None = None,
) -> pd.DataFrame:
    """Select navigation episodes matching the requested criteria.

    Episodes are selected according to their navigation state and,
    optionally, their mean speed-related parameters.

    Parameters
    ----------
    episodes : pandas.DataFrame
        Navigation episodes to filter.
    states : list of str
        Navigation states to retain (e.g. "Going up", "Going down").
    pilot_state : str | None
        Piloting state to retain (e.g. "Manual", "Auto" etc.).
    speed_criteria : dict or None, default=None
        Minimum and maximum bounds for speed-related parameters.
        Supported keys are "stw", "pitch", "vz" and "ballast".
    granularity : str or None, default=None
        Temporal scale used to evaluate speed criteria. Speed criteria
        are applied here only when granularity is "episode".

    Returns
    -------
    pandas.DataFrame
        Selected episodes, sorted by their start timestamps.
    """
    # Selection ascent or descent
    selected = episodes[episodes["NavState"].isin(states)]
    # Selection manual or automatic pilot
    if pilot_state is not None:
        selected = selected[selected["Pilot_state"] == pilot_state]
    # Selection based on speed criteria
    if speed_criteria and granularity == "episode":
        for key, (lo, hi) in speed_criteria.items():
            selected = selected[within(selected[EPISODE_COLUMNS[key]], lo, hi)]
    return selected.sort_values(INTERVAL_COLUMNS[0]).reset_index(drop=True)


def complement_intervals(
    kept: pd.DataFrame,
    begin: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Compute the complement of retained intervals within [begin, end].

    Parameters
    ----------
    kept : pandas.DataFrame
        Sorted, non-overlapping intervals to retain. Intervals are expected
        to be ordered by their start timestamps.
    begin, end : pandas.Timestamp
        Time boundaries of the interval to process.

    Returns
    -------
    pandas.DataFrame
        Complementary intervals, bounded by [begin, end].
        Zero-duration gaps between contiguous intervals are discarded.

    Notes
    -----
    Input intervals are clipped to [begin, end] before computing the
    complement. If `kept` is empty, the entire [begin, end] interval
    is returned.
    """
    start_col, end_col = INTERVAL_COLUMNS
    kept = kept[[start_col, end_col]].copy()
    kept[start_col] = kept[start_col].clip(lower=begin, upper=end)
    kept[end_col] = kept[end_col].clip(lower=begin, upper=end)

    gaps = pd.DataFrame(
        {
            start_col: pd.concat([pd.Series([begin]), kept[end_col]], ignore_index=True),
            end_col: pd.concat([kept[start_col], pd.Series([end])], ignore_index=True),
        },
    )
    return gaps[gaps[end_col] > gaps[start_col]].reset_index(drop=True)

def get_nav_episodes(
    nav: pd.DataFrame,
    depth_lim: float = 50,
    min_duration_s: float | None = None,
    with_spd_criteria: bool = True
) -> pd.DataFrame:
    """Identify valid navigation episodes.

    A valid episode corresponds to a continuous period during which the
    glider is ascending or descending and its depth is below -depth_lim.

    Parameters
    ----------
    nav : pandas.DataFrame
        Navigation data containing at least the Timestamp, NavState and
        Depth columns. Pitch and additional columns required by the speed
        calculation functions are needed when `with_spd_criteria=True`.
    depth_lim : float, default=50
        Minimum absolute depth in metres. Only samples satisfying
        Depth < -depth_lim are retained.
    min_duration_s : float or None, default=None
        Minimum episode duration in seconds. If None, the minimum
        navigation sampling interval is used.
    with_spd_criteria : bool, default=True
        Whether to calculate mean speed-related parameters for each
        navigation episode.

    Returns
    -------
    pandas.DataFrame
        Valid navigation episodes, with their start and end timestamps,
        navigation state and, optionally, mean speed-related parameters.
    """
    nav = nav.sort_values("Timestamp").copy()

    # Identify valid rows
    valid = (
        nav["NavState"].isin(["Going up","Going down"])
        & (nav["Depth"] < -depth_lim)
    )

    # Start a new episode when validity changes, or the navigation state changes
    state_change = nav["NavState"] != nav["NavState"].shift()
    validity_change = valid != valid.shift()
    episode_start = state_change | validity_change

    # Keep only valid rows and attach their episode IDs
    quiet_nav = nav.loc[valid].copy()
    if quiet_nav.empty:
        columns = [
            *INTERVAL_COLUMNS,
            "NavState",
            "Pilot_state",
        ]
        if with_spd_criteria:
            columns.extend(EPISODE_COLUMNS.values())

        return pd.DataFrame(columns=columns)

    episode_id = episode_start.loc[valid].cumsum()
    quiet_nav["episode_id"] = episode_id

    # verification of unicity of pilot state
    pilot_state_count = quiet_nav.groupby("episode_id")["Pilot_state"].nunique()

    if (pilot_state_count > 1).any():
        raise ValueError(
            "Pilot_state changes within a navigation episode."
        )
    # selection of nav episodes
    grouped = quiet_nav.groupby("episode_id")[["Timestamp","NavState","Pilot_state"]]
    episode_ends = grouped.last().rename(columns={'Timestamp':INTERVAL_COLUMNS[1]})
    episode_starts = grouped.first().rename(columns={'Timestamp':INTERVAL_COLUMNS[0]})
    nav_episodes = pd.concat([episode_starts[INTERVAL_COLUMNS[0]], episode_ends], axis=1)
    # Remove too short episodes (<min_duration_s).
    if min_duration_s is None:
        min_duration_s = nav["Timestamp"].diff().dt.total_seconds().min()

    duration_s = (
            nav_episodes[INTERVAL_COLUMNS[1]]
            - nav_episodes[INTERVAL_COLUMNS[0]]
    ).dt.total_seconds()

    nav_episodes = nav_episodes.loc[
        duration_s >= min_duration_s
        ].reset_index(drop=True)
    if with_spd_criteria:
        nav_episodes = get_episode_spd_criteria(nav, nav_episodes)
    return nav_episodes


def save_nav_episodes(
    episodes: pd.DataFrame,
    path: Path,
) -> None:
    """Save navigation episodes to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    episodes.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z")


def load_nav_episodes(path: Path) -> pd.DataFrame:
    """Load navigation episodes from a CSV file."""
    episodes = pd.read_csv(path)

    for column in INTERVAL_COLUMNS:
        episodes[column] = pd.to_datetime(episodes[column], utc=True)

    return episodes

def get_episode_spd_criteria(nav, nav_ep):
    """Compute mean speed-related parameters for each navigation episode.

    Parameters
    ----------
    nav : pandas.DataFrame
        Navigation data.
    nav_ep : pandas.DataFrame
        Navigation episodes with start and end timestamps.

    Returns
    -------
    pandas.DataFrame
        Navigation episodes with additional columns for mean absolute
        speed through water (STW), pitch angle, vertical velocity and ballast.
    """
    nav = nav.sort_values("Timestamp").copy()
    rows = [
        compute_speed_params(nav, b, e)[:4]
        for b, e in zip(nav_ep[INTERVAL_COLUMNS[0]], nav_ep[INTERVAL_COLUMNS[1]])
    ]
    cols = [EPISODE_COLUMNS[k] for k in SPEED_KEYS]
    nav_ep[cols] = np.asarray(rows).reshape(-1, len(SPEED_KEYS))
    return nav_ep

def compute_speed_params(
    nav,
    begin: pd.Timestamp,
    end: pd.Timestamp,
    ):
    """Compute mean speed-related parameters over a time interval.

    The parameters are mean absolute speed through water (STW), pitch
    angle, vertical velocity and ballast.

    Parameters
    ----------
    nav : pandas.DataFrame
        Navigation data sorted by timestamp.
    begin, end : pandas.Timestamp
        Start and end timestamps of the interval.

    Returns
    -------
    tuple
        Mean absolute STW, pitch angle, vertical velocity and ballast, followed
        by the number of navigation samples used.
    """
    nav_sorted = nav.sort_values("Timestamp")
    timestamps = nav_sorted["Timestamp"]

    i_begin = timestamps.searchsorted(begin, side="left")
    i_end = timestamps.searchsorted(end, side="right")

    nav_ep = nav_sorted.iloc[i_begin:i_end]
    # ###TEST###
    # print(
    #     f"AudioData : {begin} -> {end} | "
    #     f"indices nav : {i_begin}:{i_end} | "
    #     f"nav disponible : {nav['Timestamp'].iloc[0]} -> "
    #     f"{nav['Timestamp'].iloc[-1]}"
    # )
    # ###TEST###
    if nav_ep.empty:
        raise ValueError(
            f"Aucune donnée de navigation entre {begin} et {end} "
            f"(indices {i_begin}:{i_end})."
        )

    stw_ep = np.abs(compute_stw(nav_ep))
    pitch_ep = np.abs(nav_ep["Pitch"].to_numpy())
    vz_ep = np.abs(vertical_velocity(nav_ep))
    ballast_ep = np.abs(nav_ep["BallastPos"].to_numpy())

    means = np.array([
        np.mean(stw_ep),
        np.mean(pitch_ep),
        np.mean(vz_ep),
        np.mean(ballast_ep),
    ])

    if not np.isfinite(means).all():
        raise ValueError(
            f"Un paramètre de vitesse est invalide entre {begin} et {end}."
        )
    return (*means, len(nav_ep))
    #
    # if np.isnan(np.mean(stw_ep)) or np.isnan(np.mean(pitch_ep)) or np.isnan(np.mean(vz_ep)):
    #     raise ValueError(
    #         f"Un paramètre de vitesse est calculé à NaN entre {begin} et {end}."
    #     )
    #
    # return np.mean(stw_ep), np.mean(pitch_ep), np.mean(vz_ep), np.mean(ballast_ep), len(nav_ep)

def get_nav_noise(
    nav: pd.DataFrame,
    begin: pd.Timestamp,
    end: pd.Timestamp,
    episodes: pd.DataFrame | None = None,
    depth_lim: float = 50,
    descent: bool = True,
    ascent: bool = True,
    pilot_state: str | None = None,
    speed_criteria: dict | None = None,
    min_duration_s: float | None = None,
    granularity: str | None = None,
) -> pd.DataFrame:
    """Identify navigation-related noise intervals.

    Noise intervals correspond to all periods within [begin, end] that
    do not belong to a retained navigation episode.

    Parameters
    ----------
    nav : pandas.DataFrame
        Navigation data.
    begin, end : pandas.Timestamp
        Time boundaries of the audio dataset being processed.
    episodes : pandas.DataFrame or None, default=None
        Previously computed navigation episodes. Supplying this argument
        avoids recomputing episodes when processing multiple configurations.
    depth_lim : float, default=50
        Minimum absolute depth in metres used to identify valid episodes.
    descent, ascent : bool, default=True
        Whether descending and ascending episodes are retained.
    pilot_state: str | None, default=None
        Piloting state to retain (e.g. "Manual", "Auto" etc.).
    speed_criteria : dict or None, default=None
        Optional minimum and maximum bounds for speed-related parameters.
    min_duration_s : float or None, default=None
        Minimum duration of a valid navigation episode, in seconds.
    granularity : str or None, default=None
        Temporal scale used to evaluate speed criteria.

    Returns
    -------
    pandas.DataFrame
        Navigation-related noise intervals, with start and end timestamps.
    """
    if not ascent and not descent:
        raise ValueError("At least one of ascent or descent must be True.")

    if episodes is None:
        episodes = get_nav_episodes(
            nav,
            depth_lim=depth_lim,
            min_duration_s=min_duration_s,
            with_spd_criteria=bool(speed_criteria) and granularity == "episode",
        )

    states = (["Going up"] if ascent else []) + (["Going down"] if descent else [])
    kept = select_episodes(episodes, states, pilot_state, speed_criteria, granularity)
    return complement_intervals(kept, begin, end)

def delay_noise_intervals(
    noise_intervals_: pd.DataFrame,
    delay_s: float = 6.0,
    duration_min_s: float = 10.0,
) -> pd.DataFrame:
    """Apply a time correction and minimum duration to noise intervals.

    The interval boundaries are shifted to account for the response delay
    of the pilot activity detector. Intervals shorter than the specified
    minimum duration are symmetrically extended.

    Parameters
    ----------
    noise_intervals_ : pandas.DataFrame
        Noise intervals with start and end timestamps.
    delay_s : float, default=6.0
        Detector response delay, in seconds.
    duration_min_s : float, default=10.0
        Minimum duration imposed on each noise interval, in seconds.

    Returns
    -------
    pandas.DataFrame
        Time-corrected noise intervals with the minimum duration applied.
    """
    noise_intervals = noise_intervals_.copy()
    delay = pd.Timedelta(delay_s, unit="s")
    duration_min = pd.Timedelta(duration_min_s, unit="s")

    noise_intervals[INTERVAL_COLUMNS[0]] -= delay * 1.3
    noise_intervals[INTERVAL_COLUMNS[1]] -= delay * 0.7

    # on allonge (symétriquement) les intervalles trop courts
    delta_t = noise_intervals[INTERVAL_COLUMNS[1]] - noise_intervals[INTERVAL_COLUMNS[0]]
    mask = delta_t < duration_min
    missing = (duration_min - delta_t.loc[mask]) / 2
    noise_intervals.loc[mask, INTERVAL_COLUMNS[1]] += missing
    noise_intervals.loc[mask, INTERVAL_COLUMNS[0]] -= missing
    return noise_intervals


def load_noise_history(
    csv: Path,
    begin: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Load pilot noise history within a specified time range.

    Parameters
    ----------
    csv : pathlib.Path
        Path to the pilot noise history CSV file.
    begin, end : pandas.Timestamp
        Time boundaries used to filter the noise history.

    Returns
    -------
    pandas.DataFrame
        Pilot noise history restricted to the requested time range.
        Timestamps are localized to UTC.
    """
    history = pd.read_csv(
        csv,
        parse_dates=["Timestamp"],
        date_format="%d/%m/%Y %H:%M:%S.%f",
        sep=";",
        names=["Timestamp", "Ballast", "Angular", "Linear"],
    )
    history["Timestamp"] = history["Timestamp"].dt.tz_localize("UTC")
    return history[(history["Timestamp"] >= begin) & (history["Timestamp"] <= end)]


 ######### Counting pilot noise interval ############


def depth_mask(
        nav: pd.DataFrame,
        depth_min: float | None = None,
        depth_max: float | None = None,
) -> pd.Series:
    """True for samples inside the (optional) depth range."""
    mask = pd.Series(True, index=nav.index)
    if depth_min is not None:
        mask &= nav["Depth"] >= depth_min
    if depth_max is not None:
        mask &= nav["Depth"] <= depth_max
    return mask


def sample_durations(nav: pd.DataFrame, valid: pd.Series) -> pd.Series:
    """Time elapsed since the previous sample (nav sorted by Timestamp).

    NaT unless both samples are valid and share the same states.
    """
    keep = valid & valid.shift(fill_value=False)
    for col in STATE_COLUMNS:
        keep &= nav[col].eq(nav[col].shift())
    return nav["Timestamp"].diff().where(keep)


def single_state(states: pd.Series) -> str | None:
    """The only state present, 'Mixed' if several, None if there is none."""
    unique = states.dropna().unique()
    if len(unique) == 0:
        return None
    return unique[0] if len(unique) == 1 else "Mixed"


def describe_noise_event(
        nav: pd.DataFrame,
        start: pd.Timestamp,
        end: pd.Timestamp,
        in_depth: pd.Series,
        durations: pd.Series,
) -> dict:
    """States and duration of one noise interval."""
    inside = nav["Timestamp"].between(start, end)
    selected = nav[inside & in_depth]
    vertical = selected["NavState"].isin(VERTICAL_STATES)

    return {
        "Pilot_state": single_state(selected["Pilot_state"]),
        "NavState": single_state(selected.loc[vertical, "NavState"]),
        # The first sample's duration starts before the interval: skip it
        "duration": durations[inside].iloc[1:].sum(),
    }


def count_noise_state(
        nav: pd.DataFrame,
        noise_hist: pd.DataFrame,
        depth_min: float | None = None,
        depth_max: float | None = None,
) -> pd.DataFrame:
    """Count pilot noise events and their cumulative duration
    by pilot state and navigation state, within a depth range.
    """
    start_col, end_col = INTERVAL_COLUMNS
    nav = nav.sort_values("Timestamp")
    in_depth = depth_mask(nav, depth_min, depth_max)

    # Computed once, used for both numerator and denominator
    durations = sample_durations(
        nav, in_depth
    )

    noise = get_pilot_noise(noise_hist)
    events = pd.DataFrame(
        [
            describe_noise_event(nav, start, end, in_depth, durations)
            for start, end in zip(noise[start_col], noise[end_col])
        ],
        columns=[*STATE_COLUMNS, "duration"],
    ).dropna(subset=STATE_COLUMNS)

    counts = events.groupby(STATE_COLUMNS, as_index=False).agg(
        noise_count=("duration", "size"),
        total_noise_duration=("duration", "sum"),
    )

    state_totals = (
        nav.assign(total_state_duration=durations)
        .groupby(STATE_COLUMNS, as_index=False)["total_state_duration"]
        .sum()
    )

    counts = counts.merge(state_totals, on=STATE_COLUMNS, how="left")
    counts["total_state_duration"] = counts["total_state_duration"].fillna(
        pd.Timedelta(0)
    )

    # Zero state duration -> NaN ratio
    state_time = counts["total_state_duration"].replace(pd.Timedelta(0), pd.NaT)
    counts["total_ratio"] = (
            counts["total_noise_duration"] / state_time * 100
    ).round(2)

    return counts
#
# def select_noise_navigation(
#     nav: pd.DataFrame,
#     noise_interval: pd.Series,
#     depth_min: float | None = None,
#     depth_max: float | None = None,
# ) -> pd.DataFrame:
#     """Select navigation data overlapping a noise interval
#     and respecting optional depth limits.
#     """
#
#     start_col, end_col = INTERVAL_COLUMNS
#
#     mask = (
#         (nav["Timestamp"] >= noise_interval[start_col])
#         & (nav["Timestamp"] <= noise_interval[end_col])
#     )
#
#     if depth_min is not None:
#         mask &= nav["Depth"] >= depth_min
#
#     if depth_max is not None:
#         mask &= nav["Depth"] <= depth_max
#
#     return nav.loc[mask]
#
# def count_noise_state(
#     nav: pd.DataFrame,
#     noise_hist: pd.DataFrame,
#     depth_min: float | None = None,
#     depth_max: float | None = None,
# ) -> pd.DataFrame:
#     """Count pilot noise events and their cumulative duration
#     by pilot state and navigation state, within a depth range.
#     """
#
#     start_col, end_col = INTERVAL_COLUMNS
#
#     nav = nav.sort_values("Timestamp").copy()
#     noise_df = get_pilot_noise(noise_hist).copy()
#
#     def get_noise_state(noise_interval, type_state: str):
#         selected_nav = select_noise_navigation(
#             nav,
#             noise_interval,
#             depth_min,
#             depth_max,
#         )
#
#         if type_state == "NavState":
#             selected_nav = selected_nav[
#                 selected_nav["NavState"].isin(
#                     ["Going up", "Going down"]
#                 )
#             ]
#
#         states = selected_nav[type_state].dropna()
#
#         if states.empty:
#             return None
#
#         if states.nunique() == 1:
#             return states.iloc[0]
#
#         return "Mixed"
#
#     def get_noise_duration(noise_interval):
#         interval_nav = nav.loc[
#             (nav["Timestamp"] >= noise_interval[start_col])
#             & (nav["Timestamp"] <= noise_interval[end_col])
#         ].copy()
#
#         if interval_nav.empty:
#             return pd.Timedelta(0)
#
#         valid = pd.Series(True, index=interval_nav.index)
#
#         if depth_min is not None:
#             valid &= interval_nav["Depth"] >= depth_min
#
#         if depth_max is not None:
#             valid &= interval_nav["Depth"] <= depth_max
#
#         valid &= interval_nav["NavState"].isin(
#             ["Going up", "Going down"]
#         )
#
#         # Only count durations between consecutive valid samples
#         valid &= valid.shift(fill_value=False)
#
#         # Avoid crossing a YO or a state transition
#         valid &= interval_nav["yo"].eq(
#             interval_nav["yo"].shift()
#         )
#         valid &= interval_nav["Pilot_state"].eq(
#             interval_nav["Pilot_state"].shift()
#         )
#         valid &= interval_nav["NavState"].eq(
#             interval_nav["NavState"].shift()
#         )
#
#         return interval_nav["Timestamp"].diff().where(valid).sum()
#
#     # Associate states and duration with each noise interval
#     noise_df["Pilot_state"] = noise_df.apply(
#         lambda row: get_noise_state(row, "Pilot_state"),
#         axis=1,
#     )
#
#     noise_df["NavState"] = noise_df.apply(
#         lambda row: get_noise_state(row, "NavState"),
#         axis=1,
#     )
#
#     noise_df["duration"] = noise_df.apply(
#         get_noise_duration,
#         axis=1,
#     )
#
#     # Remove events outside the selected depth range
#     noise_df = noise_df.dropna(
#         subset=["Pilot_state", "NavState"]
#     )
#
#     # Aggregate noise events by state combination
#     noise_counts = (
#         noise_df.groupby(
#             ["Pilot_state", "NavState"],
#             dropna=False,
#         )
#         .agg(
#             noise_count=("duration", "size"),
#             total_noise_duration=("duration", "sum"),
#         )
#         .reset_index()
#     )
#
#     # Compute total time spent in each state combination
#     noise_counts["total_state_duration"] = noise_counts.apply(
#         lambda row: compute_state_duration(
#             nav,
#             row["Pilot_state"],
#             row["NavState"],
#             depth_min,
#             depth_max,
#         ),
#         axis=1,
#     )
#
#     # Compute noise duration percentage
#     def safe_ratio(noise_duration, state_duration):
#         if pd.isna(state_duration) or state_duration == pd.Timedelta(0):
#             return np.nan
#
#         return round(noise_duration / state_duration * 100, 2)
#
#     noise_counts["total_ratio"] = noise_counts.apply(
#         lambda row: safe_ratio(
#             row["total_noise_duration"],
#             row["total_state_duration"],
#         ),
#         axis=1,
#     )
#
#     return noise_counts
#
# def compute_state_duration(
#         nav: pd.DataFrame,
#         pilot_state: str,
#         nav_state: str,
#         depth_min: float | None = None,
#         depth_max: float | None = None,
# ) -> pd.Timedelta:
#
#     """Compute the total duration spent in a given (pilot state + nav state) for a given
#     campaign and a given depth interval.
#
#     Parameters
#     ----------
#     nav : pd.DataFrame
#         Campaign's navigation data containing at least
#         Timestamp, Pilot_state and YO columns.
#     pilot_state : str
#         Pilot state to select.
#     nav_state : str
#         Nav state to select.
#     depth_min, depth_max : float or None = None
#         Depth interval of interest.
#
#     Returns
#     -------
#     pd.Timedelta
#         Cumulative duration spent in the selected pilot state.
#     """
#
#     nav = nav.sort_values("Timestamp").copy()
#
#     mask = (
#             (nav["Pilot_state"] == pilot_state)
#             & (nav["NavState"] == nav_state)
#     )
#
#     if depth_min is not None:
#         mask &= nav["Depth"] >= depth_min
#
#     if depth_max is not None:
#         mask &= nav["Depth"] <= depth_max
#
#     # Only retain intervals between consecutive valid samples
#     # (avoid computing time interval between valid and not valide sample) --> underestimate total time
#     valid = mask & mask.shift(fill_value=False)
#
#     durations = nav["Timestamp"].diff().where(valid)
#
#     return durations.sum()

# def count_noise_state(
#     nav: pd.DataFrame,
#     noise_hist: pd.DataFrame,
#     depth_min: None,
#     depth_max: None
# ) -> pd.DataFrame:
#     """Count pilot noise events and their cumulative duration
#     by pilot state and navigation state.
#     """
#
#     start_col, end_col = INTERVAL_COLUMNS
#     nav = nav.sort_values("Timestamp").copy()
#     noise_df = get_pilot_noise(noise_hist).copy()
#
#     def get_noise_state(noise_interval, type_state: str):
#         states = nav.loc[
#             (nav["Timestamp"] >= noise_interval[start_col])
#             & (nav["Timestamp"] <= noise_interval[end_col]),
#             type_state,
#         ].dropna()
#
#         if states.empty:
#             return None
#
#         if states.nunique() == 1:
#             return states.iloc[0]
#
#         return "Mixed"
#
#     # Associate navigation and pilot states with each noise interval
#     noise_df["Pilot_state"] = noise_df.apply(
#         lambda row: get_noise_state(row, "Pilot_state"),
#         axis=1,
#     )
#     noise_df["NavState"] = noise_df.apply(
#         lambda row: get_noise_state(row, "NavState"),
#         axis=1,
#     )
#     noise_df["Depth"] = noise_df.apply(
#         lambda row: get_noise_state(row, "Depth"),
#     )
#
#     # Compute the duration of each noise interval
#     noise_df["duration_s"] = (
#         noise_df[end_col] - noise_df[start_col]
#     )
#
#     # Count noise intervals respecting de depth limit requirement and sum their duration by both states
#     noise_counts = (
#         noise_df[(noise_df["Depth"] <= depth_min) & (depth_max <= noise_df["Depth"])].groupby(
#             ["Pilot_state", "NavState"],
#             dropna=False,
#         )
#         .agg(
#             noise_count=("duration_s", "size"),
#             total_noise_duration=("duration_s", "sum"),
#         )
#         .reset_index()
#     )
#     # calcul du ratio total_noise_duration/total_duration
#     noise_counts["total_state_duration"] = noise_counts.apply(
#         lambda row:compute_state_duration(nav, row["Pilot_state"], row["NavState"]),
#         axis=1,
#     )
#     def safe_ratio(noise_duration, state_duration):
#         """Return total_noise_duration / total_state_duration in %, or NaN if the state duration
#         is 0."""
#         if pd.isna(state_duration) or state_duration == pd.Timedelta(0):
#             return np.nan
#         return round(noise_duration / state_duration * 100, 2)
#
#     noise_counts["total_ratio"] = noise_counts.apply(
#         lambda row: safe_ratio(
#             row["total_noise_duration"],
#             compute_state_duration(nav, row["Pilot_state"], row["NavState"]),
#         ),
#         axis=1,
#     )
#
#
#     return noise_counts

# def compute_state_duration(
#     nav: pd.DataFrame,
#     pilot_state: str,
#     nav_state: str,
# ) -> pd.Timedelta:
#
#     nav = nav.sort_values("Timestamp")
#     selected_nav = nav.loc[(nav["Pilot_state"] == pilot_state) &
#                            (nav["NavState"] == nav_state)]
#
#     if selected_nav.empty:
#         return pd.Timedelta(0)
#
#     yo_durations = (
#         selected_nav.groupby("yo")["Timestamp"]
#         .agg(["first", "last"])
#     )
#
#     total_duration = (
#         yo_durations["last"] - yo_durations["first"]
#     ).sum()
#     return total_duration