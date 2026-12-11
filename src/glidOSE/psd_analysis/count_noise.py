import pandas as pd
from glidOSE.psd_analysis.navigation import  get_pilot_noise, INTERVAL_COLUMNS, VERTICAL_STATES, STATE_COLUMNS



 ######### Counting pilot noise interval ############


def depth_mask(
        nav: pd.DataFrame,
        depth_min: float | None = None,
        depth_max: float | None = None,
) -> pd.Series:
    """True for samples inside the (optional) depth range."""
    mask = pd.Series(True, index=nav.index)
    if depth_min is not None:
        mask &= - nav["Depth"] >= depth_min
    if depth_max is not None:
        mask &= - nav["Depth"] <= depth_max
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