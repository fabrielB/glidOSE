#%%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from osekit import setup_logging
from osekit.public.transform import OutputType, Transform
from osekit.public.project import Project
from osekit.core.audio_data import AudioData,AudioFile
from osekit.utils.audio import Normalization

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
def get_quiet_intervals(nav) :
    """ Extract the begining and end timestamps of Going up/down intervals, considered as "quiet"
    Parameters
    nav : pd.DataFrame
        Nav parameters
    Returns
    quiet_intervals : pandas.DataFrame
    """
    # Select only "Going up" or "Going down" intervals
    quiet_nav = nav.copy()
    quiet_nav = quiet_nav.copy()
    quiet_nav = quiet_nav[(quiet_nav['NavState'] == 'Going up') | (quiet_nav['NavState'] == 'Going down')]

    # compare 2 consecutive index to detect state shifts
    shift_mask = (quiet_nav['NavState'] != quiet_nav['NavState'].shift())
    quiet_nav['episode_id'] = shift_mask.cumsum()
    first_pos = quiet_nav.groupby('episode_id').first()[['Timestamp']].rename(columns={'Timestamp':'Beginning timestamp'})
    last_pos = quiet_nav.groupby('episode_id').last()[['Timestamp','NavState']].rename(columns={'Timestamp':'End timestamp'})
    quiet_intervals = (
        pd.concat([first_pos, last_pos], axis=1)
        .sort_index()
        .reset_index()
        .set_index('episode_id')
    )
    return quiet_intervals

quiet_nav_intervals26 = get_quiet_intervals(nav26)
# noisy_nav26 = nav26.copy()
# noisy_nav26 = noisy_nav26[(noisy_nav26['NavState'] == 'GPS activated')
#                           | (noisy_nav26['NavState'] == 'Transmitting')
#                           | (noisy_nav26['NavState'] == 'Surfacing')
#                           | (noisy_nav26['NavState'] == 'Inflecting up')
#                           | (noisy_nav26['NavState'] == 'Inflecting down')
#                           ]
# comment : another option is to consider all data above a certain depth (eg 100m) as noisy and select Inflecting up timestamps

#%% Extraction et modification de l'audio
import datetime as dt
folder = Path(r'.\audio_end_to_end_db\data\audio\original')
afs = [AudioFile(f, strptime_format="%y%m%d_%H%M%S")
    for f in folder.glob("*.wav")
    ]

audio_data = AudioData.from_files(afs,
                             begin=pd.Timestamp("2026-02-10 22:20:00"),
                             end=pd.Timestamp("2026-02-10 22:40:00")
                             )

start = pd.Timestamp("2026-02-10 22:20:00", tz="UTC")
end = pd.Timestamp("2026-02-10 22:40:00", tz="UTC")
quiet = quiet_nav_intervals26.copy()
quiet = quiet[(quiet['Beginning timestamp'] >= start) & (quiet['End timestamp'] <= end)]

for idx in quiet.index:
    print(idx)