#%%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from osekit import setup_logging
from osekit.public.project import Project
from osekit.core.spectro_data import SpectroData
from osekit.core.audio_data import AudioData
from osekit.core.audio_file import AudioFile
from osekit.core.audio_item import AudioItem
from osekit.core.event import Event
from osekit.core.instrument import Instrument

import soundfile as sf
from scipy.signal import ShortTimeFFT, resample, welch
import soxr
from scipy.signal.windows import hamming, hann
import matplotlib as mpl

from pathlib import Path
mpl.use('TkAgg')

setup_logging()
# project_folder = Path(r".\audio_sensi_adc")

project_folder2 = Path(r".\audio_end_to_end_db")

# project_test_sensi = Project.from_json((project_folder / "project.json"))
project_test_end2end_db = Project.from_json((project_folder2 / "project.json"))

#%% load nav 2026 & extract noisy intervals' Timestamps

input_dir26 = Path(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\NAV") # nav 2026
## get nav dataframe of 2026 campagne
nav26 = pd.read_csv(input_dir26 / "nav26.csv",
                 parse_dates=['Timestamp'])

## select quiet parts of the nav (rejects states like : GPS activated, transmitting, surfacing, inflecting up/down)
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
    # quiet_nav = quiet_nav[((quiet_nav['NavState'] == 'Going up') & (quiet_nav['Depth']<depth_lim))
    #                       | ((quiet_nav['NavState'] == 'Going down') & (quiet_nav['Depth']<depth_lim))]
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



limit_depth = 100
noisy_intervals26 = get_noisy_intervals(nav26, depth_lim=limit_depth)

# noisy_nav26 = nav26.copy()
# noisy_nav26 = noisy_nav26[(noisy_nav26['NavState'] == 'GPS activated')
#                           | (noisy_nav26['NavState'] == 'Transmitting')
#                           | (noisy_nav26['NavState'] == 'Surfacing')
#                           | (noisy_nav26['NavState'] == 'Inflecting up')
#                           | (noisy_nav26['NavState'] == 'Inflecting down')
#                           ]
# comment : another option is to consider all data above a certain depth (eg 100m) as noisy and select Inflecting up timestamps

#%% Extraction et modification de l'audio

sensi_db = -174.7 # dB
adc = 2.5  # tension de l'ADC en V (prise comme coeff de pleine echelle)
end_to_end_db = 20 * np.log10(adc) - sensi_db
fs = 500

folder = Path(r'.\audio_end_to_end_db\data\audio\original')
afs = [AudioFile(f, strptime_format="%y%m%d_%H%M%S", timezone='UTC')
    for f in folder.glob("*.wav")
    ]
start = pd.Timestamp("2026-02-10 22:20:00",tz="UTC")
end = pd.Timestamp("2026-02-10 22:40:00", tz="UTC")
ad = AudioData.from_files(afs,
                            begin=start,
                            end=end,
                            instrument=Instrument(end_to_end_db=end_to_end_db),
                            sample_rate=fs,
                             )

noisy = noisy_intervals26.copy()
noisy = noisy[(noisy['Beginning timestamps'] >= start) & (noisy['End timestamps'] <= end)]

exclusion_set = [ Event(
    begin=noisy.iloc[i,-2] ,
    end=noisy.iloc[i,-1] ) for i in range(noisy.shape[0])
]

# We'll create a new items list that includes the exclusion (which is just an Item linked to no file)
items = []

# Audio before exclusion
if ad.begin < exclusion_set[0].begin:
    items.extend(
        AudioData.items_from_files(
            files=ad.files,
            begin=ad.begin,
            end=exclusion_set[0].begin,
        )
    )

# Exclusion : using max/min in case of overflowing exclusion beyond audiodata boundaries
for i in range(len(exclusion_set)):
    if i > 0 and exclusion_set[i-1].end > exclusion_set[i].begin:
        raise ValueError('Exclusion intervals should not overlap')
    items.append(
        AudioItem(
            file=None,
            begin=max(ad.begin, exclusion_set[i].begin),
            end=min(ad.end, exclusion_set[i].end),
        ),
    )
    if i != len(exclusion_set) - 1:
        items.extend(
            AudioData.items_from_files(
                files=ad.files,
                begin=exclusion_set[i].end,
                end=exclusion_set[i+1].begin,
            ),
        )


# Audio after exclusion
if ad.end > exclusion_set[-1].end:
    items.extend(
        AudioData.items_from_files(
            files=ad.files,
            begin=exclusion_set[-1].end,
            end=ad.end,
        )
    )

# Replace the AudioData items with the updated items:
print(ad.items)
ad.items = items

# Check that all values with indexes [60 000,90 0000[ are set to 0 (cause we excluded between [2min,3min[ with a sr of 500 Hz:
# assert sum(1 for v in ad.get_value() if v == 0) == 30000
# assert all(i == 0 for i in ad.get_value()[60_000:90_000])

# Get and plot the corresponding audiodata after exclusion

win_size = 512
nfft = 1024
ovlp = 0.9
fs = 500
hop = int((1 - ovlp) * win_size)

SFT = ShortTimeFFT(
    win=hamming(win_size),
    mfft=nfft,
    hop=hop,
    fs=fs,
    scale_to="psd"
)

sd = SpectroData.from_audio_data(ad,
                                 fft = SFT,
                                 )
sd.plot()
plt.show()