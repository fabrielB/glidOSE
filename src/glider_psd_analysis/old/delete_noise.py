#%%
from pathlib import Path

import pandas as pd

# scipy imports
from scipy.signal.windows import hamming, hann
from scipy.signal import ShortTimeFFT

# matplotlib and numpy imports
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib as mpl
import numpy as np

# osekit imports
from osekit.core.audio_data import AudioData
from osekit.core.audio_dataset import AudioDataset
from osekit.core.audio_file import AudioFile
from osekit.core.spectro_file import SpectroFile
from osekit.core.audio_item import AudioItem
from osekit.core.event import Event
from osekit.public.project import Project
from osekit import setup_logging
from osekit.public.transform import Transform, OutputType
from osekit.utils.audio import Normalization
from osekit.core.spectro_data import SpectroData
from osekit.core.spectro_dataset import SpectroDataset
from osekit.core.instrument import Instrument
import osekit.config as config
config.resample_quality_settings = {
    "downsample": "MQ",
    "upsample": "MQ",
}
print(config.resample_quality_settings)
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

def get_nav_noise(nav,depth_lim:float=50, descent=True, ascent=True) :
    """ Extract the begining and end timestamps of Going up/down intervals, considered as "quiet"
    Parameters
    nav : pd.DataFrame
        Nav parameters
    depth_lim : float=50
        Depth limit in meters above which noise intervals are NOT considered
    descent : bool=True
        Keeps going down intervals if true, discards them if false
    ascent : bool=True
        Keeps going up intervals if true, discards them if false
    Returns
    quiet_intervals : pandas.DataFrame
    """
    # Select only "Going up" or "Going down" intervals
    assert ascent or descent, "At least one of ascent or descent must be True"

    states = []
    if ascent:
        states.append("Going up")
    if descent:
        states.append("Going down")

    quiet_nav = nav[
        nav["NavState"].isin(states)
        & (nav["Depth"] < -depth_lim)
        ].copy()
    # compare 2 consecutive index to detect state shifts
    shift_mask = (quiet_nav['NavState'] != quiet_nav['NavState'].shift())
    noise_episode = shift_mask.cumsum()
    quiet_nav = quiet_nav.assign(episode_id=noise_episode)
    first_pos_noisy = quiet_nav.groupby('episode_id').last()['Timestamp']
    last_pos_noisy = quiet_nav.groupby('episode_id').first()['Timestamp']

    return pd.DataFrame({'Beginning timestamps': first_pos_noisy.iloc[:-1].reset_index(drop=True),
                         'End timestamps': last_pos_noisy.iloc[1:].reset_index(drop=True)}).sort_index()

def delay_noise_intervals(noise_intervals_, delay_:float=6., duration_min:float=10.) :
    """
    Apply a delay to noise detected intervals and apply a minimal duration to the intervals.
    Parameters:
        noise_intervals_: pd.DataFrame
        delay_: float
        duration_min: float
    Output:
        noise_intervals: pd.DataFrame
    """
    noise_intervals = noise_intervals_.copy()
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

def delete_noise(noisy_intervals_: pd.DataFrame, ad_: AudioData) -> None:
    """
    Replace audio items corresponding to noise intervals with empty items of same duration.
    """
    noisy_exclusion = noisy_intervals_.copy()[
        (noisy_intervals_['Beginning timestamps'] < ad_.end) &
        (noisy_intervals_['End timestamps'] > ad_.begin)
        ]

    # Fusion et bornage des evenements à exclure dans une liste d'Events)
    exclusion_set = [Event(
        begin=max(begin, ad_.begin),
        end=min(ad_.end, end))
        for begin, end in zip(noisy_exclusion['Beginning timestamps'],
                              noisy_exclusion['End timestamps'])
    ]
    # Test noisy non vide
    if not exclusion_set:
        return

    # fusion and remove overlaps
    exclusion_set = Event.remove_overlaps(exclusion_set)

    # We'll create a new items list that includes the exclusion (which is just an Item linked to no file)
    items = []
    cursor = ad_.begin

    for excl in exclusion_set:
        # ajout de l'audio entre le curseur et le debut de l'exclusion
        if cursor != excl.begin:
            items.extend(
                AudioData.items_from_files(
                    files=ad_.files,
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
    if cursor != ad_.end:
        items.extend(
            AudioData.items_from_files(
                files=ad_.files,
                begin=cursor,
                end=ad_.end,
            )
        )
    # Replace the AudioData items with the updated items:
    ad_.items = items

def check_exclusion(ad: AudioData, before: np.ndarray) -> None:
    """Vérifie que les zones exclues valent 0 et que le reste est inchangé."""
    after = ad.get_value()
    fs = ad.sample_rate
    # assert after.shape == before.shape, (
    #     f"Shape différente : {before.shape} -> {after.shape}"
    # )

    excluded = np.zeros(after.shape[0], dtype=bool)
    for item in ad.items:
        if item.is_empty:
            start = round((item.begin - ad.begin).total_seconds() * fs)
            stop = start + round(item.duration.total_seconds() * fs)
            excluded[start:stop] = True
    # print(np.count_nonzero(after[excluded]))
    # assert np.all(after[excluded] == 0), "Des zones exclues ne sont pas à 0"
    # assert np.array_equal(after[~excluded], before[~excluded]), (
    #     "Des valeurs hors exclusion ont changé"
    # )
    # print(f"{ad.name}: OK ({excluded.sum()} échantillons exclus)")

if __name__ == '__main__':
    mpl.use('TkAgg')

    ############ Get nav and noise_hist data from csv ###############
    input_dir26 = Path(
        r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\NAV")  # nav 2026

    ## get nav dataframe of 2026 campagne
    nav26 = pd.read_csv(input_dir26 / "nav26.csv",
                        parse_dates=['Timestamp'])

    ## get noise history dataframe of 2026 campagne
    start_campaign = pd.Timestamp('2026-02-10 06:10:00', tz='UTC')
    end_campaign = pd.Timestamp('2026-02-18 23:00:00', tz='UTC')

    noise_hist26 = pd.read_csv(
        input_dir26 / "seaexplorer_noise_history.csv",
        parse_dates=['Timestamp'],
        date_format='%d/%m/%Y %H:%M:%S.%f',
        sep=';',
        names=["Timestamp", "Ballast", "Angular", "Linear"],
    )
    noise_hist26["Timestamp"] = noise_hist26["Timestamp"].dt.tz_localize("UTC")
    noise_hist26 = noise_hist26[(noise_hist26["Timestamp"] > start_campaign)
                                & (noise_hist26["Timestamp"] < end_campaign)]

    ############## Convert csv data into DataFrame pandas and filter some intervals ####################
    limit_depth = 100
    nav_noise_intervals = get_nav_noise(nav26, depth_lim=limit_depth, descent=False)
    pilot_noise_intervals = get_pilot_noise(noise_hist26)
    pilot_noise_intervals = delay_noise_intervals(pilot_noise_intervals)
    # concatenation des deux dataframe
    noisy_intervals = pd.concat([nav_noise_intervals,pilot_noise_intervals],
                                axis=0,
                                ignore_index=True,
                                )

    ############ Acces audios and create audiodataset ####################

    sensi_db = -174.7  # Valeur de sensibilité renseignée dans Trac (sensi + gain preamp) en dB re 1V/uPa ;
    adc = 2.5  # tension de l'ADC en V (prise comme coeff de pleine echelle)
    end_to_end_db = 20 * np.log10(adc) - sensi_db

    afs = [AudioFile(file,
                     strptime_format=r"%y%m%d_%H%M%S",
                     timezone="UTC",
                     )
           for file in Path(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\ACOUSTIQUE\Data").rglob("*.wav")
           ]
    ads = AudioDataset.from_files(
        afs,
        begin = start_campaign,
        end = end_campaign,
        data_duration=pd.Timedelta(minutes=1),
        instrument=Instrument(end_to_end_db=end_to_end_db),
        normalization=Normalization.DC_REJECT
    )
    ### Resample (Not mandatory)###
    # fs = 2000
    # ads.sample_rate = fs
    fs = ads.sample_rate # for fs=96kHz

    print(fs)

    ############## Computation and plot of spectro and welch AFTER noise exclusion ####################
    ### exclusion des intervalles bruyants dans chaque section de 10 min
    ads_excl = AudioDataset(data=ads.data)
    ads_excl.normalization = Normalization.RAW  # avant toute exclusion

    for ad in ads_excl.data:
        # before = ad.get_value()  # valeurs d'avant exclusion
        delete_noise(noisy_intervals_=noisy_intervals, ad_=ad)
        # check_exclusion(ad, before)

    populated_ratio = 0.9
    removed_items = ads_excl.remove_empty_data(threshold=populated_ratio)
    # ads_excl.write(folder=Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\data\audio\1min_audio_cleaned_96kHz_2026"))

    ads_sub = AudioDataset(data=ads_excl.data[2000:3000])
    # ads_sub.write(folder=Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\data\audio\10_1min_audios_clean_2kHz"))
    # ads_sub.write(folder=Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\data\audio\10_1min_audios_clean_96kHz"))
    # ads_sub.write(folder=Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\data\audio\1000_1min_audios_clean_96kHz"))

    ############################ get welch #########################
#%%
    ovlp = 0.5
    # win_size = 2**15 # for fs=2kHz
    win_size = 2**19 # for fs=96kHz

    nfft = win_size
    hop = int((1 - ovlp) * win_size)

    # win_size = 512
    # nfft = 1024
    # ovlp = 0.9
    # fs = 500

    # STFT computation
    SFT = ShortTimeFFT(
        win=hann(win_size),
        hop=hop,
        fs=fs,
        mfft=nfft,
        scale_to="psd"
    )
    # sds_excl = SpectroDataset.from_audio_dataset(audio_dataset=ads_excl,
    #                                              fft=SFT,
    #                                              )
    sds_sub = SpectroDataset.from_audio_dataset(audio_dataset=ads_sub,
                                                 fft=SFT,
                                                 )
    # sfs = [SpectroFile(file,
    #                  strptime_format="%Y_%m_%d_%H_%M_%S_%f%z",
    #                  timezone="UTC",
    #                  )
    #        for file in Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\data\audio\1000_1min_audios_clean_96kHz").glob("*.wav")
    #        ]
    # sds_sub = SpectroDataset.from_files(files=sfs,
    #                                     fft=SFT,
    #                                     )
    # sds_excl.write_welch(folder=folder/r"processed/10min_welch")
    # sds_sub.write_welch(folder=Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\processed\10_1min_test_welch_2kHz"))
    # sds_sub.write_welch(folder=Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\processed\10_1min_test_welch_96kHz"))


    ############## Plot the corresponding spectrodata after exclusion ####################

    first, last = 10,15
    for i, sd_excl in enumerate(sds_sub.data[first:last]):
        fig, ax = plt.subplots()
        sd_excl.plot(ax=ax)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlabel("Time (m/%d %H:%M)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M:%S"))
    plt.show()
    # sds_excl.save_spectrogram(folder=Path(r".\audio\data\processed\spectro_10min"))



