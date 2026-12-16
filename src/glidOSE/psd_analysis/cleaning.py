from __future__ import annotations

import numpy as np
import pandas as pd

from osekit.core.audio_data import AudioData
from osekit.core.audio_dataset import AudioDataset
from osekit.core.audio_item import AudioItem
from osekit.core.event import Event
from glidOSE.psd_analysis.navigation import compute_speed_params, within
from glidOSE.psd_analysis.config import WorkflowConfig

INTERVAL_COLUMNS = ("Beginning timestamps", "End timestamps")

######################## EXCLUSION DU BRUIT ########################
def delete_noise(noisy_intervals: pd.DataFrame,
                 ad: AudioData,
                 ) -> None:
    """
    Replace (in place) noisy items of the AudioData with empty items.

    Parameters
    ----------
    noisy_intervals : pandas.DataFrame
        Pilot noise intervals DataFrame.
    ad : AudioData
        Osekit AudioData object of the campaign.
    """

    relevant = noisy_intervals[
        (noisy_intervals[INTERVAL_COLUMNS[0]] < ad.end)
        & (noisy_intervals[INTERVAL_COLUMNS[1]] > ad.begin)
    ]

    # événements à exclure, bornés à la durée de l'AudioData
    exclusion_set = [
        Event(begin=max(begin, ad.begin), end=min(end, ad.end))
        for begin, end in zip(
            relevant[INTERVAL_COLUMNS[0]],
            relevant[INTERVAL_COLUMNS[1]],
            strict=True,
        )
    ]
    if not exclusion_set:
        return

    exclusion_set = Event.remove_overlaps(exclusion_set)

    files = list(ad.files)
    items = []
    cursor = ad.begin
    for excl in exclusion_set:
        # audio conservé entre le curseur et le début de l'exclusion
        if cursor != excl.begin:
            items.extend(
                AudioData.items_from_files(files=files, begin=cursor, end=excl.begin),
            )
        # exclusion : item sans fichier -> silence
        items.append(AudioItem(file=None, begin=excl.begin, end=excl.end))
        cursor = excl.end

    if cursor != ad.end:
        items.extend(AudioData.items_from_files(files=files, begin=cursor, end=ad.end))

    ad.items = items


def clean_dataset(
    cfg: WorkflowConfig,
    ads: AudioDataset,
    noisy_intervals: pd.DataFrame,
    min_populated_ratio: float,
) -> tuple[list[AudioData], pd.DataFrame]:
    """
    Exclut le bruit puis retire les data trop vides ne respectant pas les critères de la config.
    Retourne les data retirées et les valeurs des critères de vitesse.
        Si speed_criteria est précisé dans la config tous les audiodatas qui ne respectent pas les
    criètres de vitesse requis sont considérés comme bruyants.
    """
    criteria = cfg.filtering.active_criteria
    speed_params = np.full((len(ads.data), 5), np.nan)
    if not noisy_intervals.empty or criteria:
        for i, ad in enumerate(ads.data):
            if not noisy_intervals.empty:
                delete_noise(noisy_intervals, ad)
            if (criteria and cfg.filtering.granularity == "audiodata"
                    and ad.populated_ratio > min_populated_ratio):
                stw, pitch, vz, ballast, n = compute_speed_params(cfg.filtering.nav, ad.begin, ad.end)
                speed_params[i] = stw, pitch, vz, ballast, n
                values = dict(stw=stw, pitch=pitch, vz=vz, ballast=ballast)
                if not all(within(values[k], lo, hi) for k, (lo, hi) in criteria.items()):
                    ad.items = [AudioItem(file=None, begin=ad.begin, end=ad.end)]

    df_speed_params = pd.DataFrame(
        speed_params,
        index=[ad.begin for ad in ads.data],  # before remove_empty_data
        columns=["stw", "pitch", "vz", "ballast", "samples amount"],
    )
    return ads.remove_empty_data(threshold=min_populated_ratio), df_speed_params
