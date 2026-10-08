
from pathlib import Path

import pandas as pd

# scipy imports
from scipy.signal.windows import hamming
from scipy.signal import ShortTimeFFT

# matplotlib and numpy imports
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib as mpl
import numpy as np

# osekit imports
from osekit.core.audio_data import AudioData
from osekit.core.audio_file import AudioFile
from osekit.core.audio_item import AudioItem
from osekit.core.event import Event
from osekit.public.project import Project
from osekit import setup_logging
from osekit.public.transform import Transform, OutputType
from osekit.utils.audio import Normalization
from osekit.core.spectro_data import SpectroData
from osekit.core.spectro_dataset import SpectroDataset
from osekit.core.instrument import Instrument

#################### FUNCTIONS ########################

def get_pilot_noise(noise_hist_):
    noise_hist = noise_hist_.copy()
    zeros_mask = (noise_hist[['Ballast', 'Angular', 'Linear']] == 0).all(axis=1)
    # discard first line if its full of 0
    if zeros_mask.iloc[0]:
        noise_hist = noise_hist.iloc[1:,:]
        zeros_mask = zeros_mask.iloc[1:]

    noise_episode = zeros_mask.cumsum() + 1
    noise_episode[zeros_mask] -= 1
    noise_hist = noise_hist.assign(episode_id=noise_episode)
    first = noise_hist.groupby('episode_id').first()["Timestamp"]
    last = noise_hist.groupby('episode_id').last()["Timestamp"]
    return pd.DataFrame({'Beginning timestamps': first, 'End timestamps': last})

def get_noisy_intervals(nav,depth_lim:float=50) :
    """ Extract the begining and end timestamps of Going up/down intervals, considered as "quiet"
    Parameters
    nav : pd.DataFrame
        Nav parameters
    depth_lim : float=50
        Depth limit in meters above which noise intervals are NOT considered
    Returns
    quiet_intervals : pandas.DataFrame
    """
    # Select only "Going up" or "Going down" intervals
    quiet_nav = nav.copy()
    quiet_nav = quiet_nav[((quiet_nav['NavState'] == 'Going up') | (quiet_nav['NavState'] == 'Going down'))
                          & (quiet_nav['Depth']<-depth_lim)]
    # compare 2 consecutive index to detect state shifts
    shift_mask = (quiet_nav['NavState'] != quiet_nav['NavState'].shift())
    noise_episode = shift_mask.cumsum()
    quiet_nav = quiet_nav.assign(episode_id=noise_episode)
    first_pos_noisy = quiet_nav.groupby('episode_id').last()['Timestamp']
    last_pos_noisy = quiet_nav.groupby('episode_id').first()['Timestamp']

    return pd.DataFrame({'Beginning timestamps': first_pos_noisy.iloc[:-1].reset_index(drop=True),
                         'End timestamps': last_pos_noisy.iloc[1:].reset_index(drop=True)}).sort_index()

def delay_noise_intervals(noise_intervals, delay_:float=6., duration_min:float=10.) :
    """
    Apply a delay to noise detected intervals and apply a minimal duration to the intervals.
    Parameters:
        noise_intervals: pd.DataFrame
        delay_: float
        duration_min: float
    Output:
        noise_intervals: pd.DataFrame
    """
    # décallage pour prendre en compte le temps de réaction du detecteur de bruit.
    delay_=pd.Timedelta(delay_, unit='s')
    noise_intervals['Beginning timestamps'] -= delay_ * 1.3
    noise_intervals['End timestamps'] -= delay_ * .7
    # Lengthen too short intervals to intervals of length duration_min
    delta_t = noise_intervals['End timestamps'] - noise_intervals['Beginning timestamps']
    mask = delta_t < pd.Timedelta(duration_min, unit='s')
    noise_intervals.loc[mask, "End timestamps"] += (pd.Timedelta(duration_min, unit='s') - delta_t.loc[mask]) / 2
    noise_intervals.loc[mask, "Beginning timestamps"] -= (pd.Timedelta(duration_min, unit='s') - delta_t.loc[mask]) / 2
    return noise_intervals

def delete_noise(noisy_intervals,ad:AudioData):
    """
    Replace audio items corresponding to noise intervals with empty items of same duration.
    Parameters:
        noisy_intervals: pd.DataFrame
        ad: AudioData
    Output:
        None
    """
    noisy_exclusion = noisy_intervals[
        (noisy_intervals['Beginning timestamps'] < ad.end) &
        (noisy_intervals['End timestamps'] > ad.begin)
        ]

    # Fusion et bornage des evenements à exclure dans une liste d'Events)
    exclusion_set = [Event(
        begin=max(begin, ad.begin),
        end=min(ad.end, end))
        for begin, end in zip(noisy_exclusion.iloc[:, 0],
                              noisy_exclusion.iloc[:, 1])
    ]
    Event.remove_overlaps(exclusion_set)  # fusion

    # Test noisy non vide
    if not exclusion_set:
        return

    # We'll create a new items list that includes the exclusion (which is just an Item linked to no file)
    items = []
    cursor = ad.begin

    for excl in exclusion_set:
        # ajout de l'audio entre le curseur et le debut de l'exclusion
        if cursor != excl.begin:
            items.extend(
                AudioData.items_from_files(
                    files=ad.files,
                    begin=cursor,
                    end=excl.begin,
                )
            )
        # exclusion mise a zero
        items.append(
            AudioItem(
                file=None,
                begin=excl.begin,
                end=excl.end,
            ),
        )
        cursor = excl.end
    if cursor != ad.end:
        items.extend(
            AudioData.items_from_files(
                files=ad.files,
                begin=cursor,
                end=ad.end,
            )
        )
    # Replace the AudioData items with the updated items:
    ad.items = items

if __name__ == '__main__':
    mpl.use('TkAgg')

    ############ Importation of the projet ####################
    setup_logging()
    folder = Path(r'..\..\audio')
    json = folder / 'project.json'
    project = Project.from_json(json)
    ############ Get nav and noise_hist data from csv ###############
    input_dir26 = Path(
        r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\NAV")  # nav 2026

    ## get nav dataframe of 2026 campagne
    nav26 = pd.read_csv(input_dir26 / "nav26.csv",
                        parse_dates=['Timestamp'])

    ## get noise history dataframe of 2026 campagne
    start_campaign = pd.Timestamp('2026-02-10 06:10:00', tz='UTC')
    noise_hist26 = pd.read_csv(
        input_dir26 / "seaexplorer_noise_history.csv",
        parse_dates=['Timestamp'],
        date_format='%d/%m/%Y %H:%M:%S.%f',
        sep=';',
        names=["Timestamp", "Ballast", "Angular", "Linear"],
    )
    noise_hist26["Timestamp"] = noise_hist26["Timestamp"].dt.tz_localize("UTC")
    noise_hist26 = noise_hist26[noise_hist26["Timestamp"] > start_campaign]

    ############## Convert csv data into DataFrame pandas and filter some intervals ####################

    pilot_noise_intervals = get_pilot_noise(noise_hist26)
    limit_depth = 100
    noisy_intervals26 = get_noisy_intervals(nav26, depth_lim=limit_depth)

    ############## Computation and plot of spectro BEFORE and AFTER noise exclusion ####################
    win_size = 512
    nfft = 1024
    ovlp = 0.9
    fs = 500
    hop = int((1 - ovlp) * win_size)

    # STFT computation
    SFT = ShortTimeFFT(
        win=hamming(win_size),
        mfft=nfft,
        hop=hop,
        fs=fs,
        scale_to="psd"
    )
    ads = project.get_output("10min_reshape")
    sds = SpectroDataset.from_audio_dataset(audio_dataset=ads,
                                            fft=SFT,
                                            )

    first, last = 52, 57
    figures = []
    for sd in (sds.data[first:last]):
        fig, axs = plt.subplots(2, 1)
        figures.append(fig)
        sd.plot(ax=axs[0])

    ### exclusion des intervalles bruyants dans chaque section de 10 min
    pilot_noise_intervals = delay_noise_intervals(pilot_noise_intervals)
    for ad in project.get_output("10min_reshape").data:
        if not type(ad) == AudioData:
            print('Error')
            continue
        delete_noise(noisy_intervals=noisy_intervals26,
                     ad=ad,
                     )
        delete_noise(noisy_intervals=pilot_noise_intervals,
                     ad=ad,
                     )

    # Get and plot the corresponding spectrodata after exclusion

    ads_excl = project.get_output("10min_reshape")
    sds_excl = SpectroDataset.from_audio_dataset(audio_dataset=ads_excl,
                                                 fft=SFT,
                                                 )

    for i, sd_excl in enumerate(sds_excl.data[first:last]):
        axs = figures[i].get_axes()
        sd_excl.plot(ax=axs[1])
        axs[1].set_ylabel("Frequency (Hz)")
        axs[1].set_xlabel("Time (m/%d %H:%M)")
        axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M:%S"))
    plt.show()
    # sds_excl.save_spectrogram(folder=Path(r".\audio\data\processed\spectro_10min"))





