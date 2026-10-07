#%%
from pathlib import Path

import pandas as pd
from numpy.ma.core import masked
from pandas import Timedelta

from scipy.signal.windows import hamming
from scipy.signal import ShortTimeFFT

import numpy as np
import matplotlib.pyplot as plt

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
import matplotlib as mpl
from unicodedata import normalize

mpl.use('TkAgg')

input_dir26 = Path(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\NAV") # nav 2026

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


def get_noisy_from_noisehist(noise_hist_):
    noise_hist = noise_hist_.copy()
    zeros_mask = (noise_hist[['Ballast', 'Angular', 'Linear']] == 0).all(axis=1)
    if zeros_mask.iloc[0]:
        noise_hist = noise_hist.iloc[1:,:]
        zeros_mask = zeros_mask.iloc[1:]
    noise_episode = zeros_mask.cumsum() + 1
    noise_episode[zeros_mask] -= 1
    noise_hist = noise_hist.assign(episode_id=noise_episode)
    first = noise_hist.groupby('episode_id').first()["Timestamp"]
    last = noise_hist.groupby('episode_id').last()["Timestamp"]
    return pd.DataFrame({'Beginning timestamps': first, 'End timestamps': last})

noisy_intervals = get_noisy_from_noisehist(noise_hist26)

assert (noisy_intervals["Beginning timestamps"] == noisy_intervals["End timestamps"]).sum() == 0 # vérifie qu'il n'y a pas d'intervalle nuls

#%% Extraction et modification de l'audio

sensi_db = -174.7 # dB
adc = 2.5  # tension de l'ADC en V (prise comme coeff de pleine echelle)
end_to_end_db = 20 * np.log10(adc) - sensi_db

setup_logging()

folder = Path(r'.\audio')
if (json:=folder/'project.json').exists():
    project = Project.from_json(json)
else:
    project = Project(
        folder=folder,
        strptime_format="%y%m%d_%H%M%S",
        timezone="UTC",
        instrument=Instrument(end_to_end_db=end_to_end_db),
    )

    project.build()
#%%
fs = 500

reshape_audio = Transform(
    output_type = OutputType.AUDIO,
    begin=start_campaign,
    data_duration=pd.Timedelta(10, unit='min'), # Duration of the new audio files
    sample_rate=fs, # Sample rate of the new audio files
    name="10min_reshape",
)

project.run(transform=reshape_audio)
#%%%%%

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

first, last = 52,57
figures = []
for sd in (sds.data[first:last]):
    fig, axs = plt.subplots(2,1)
    figures.append(fig)
    sd.plot(ax=axs[0])

# décallage pour prendre en compte le temps de réaction du detecteur de bruit.
delay = pd.Timedelta(6, unit='s')
noisy_intervals['Beginning timestamps'] -= delay * 1.3
noisy_intervals['End timestamps'] -= delay * .7

delta_t = noisy_intervals['End timestamps'] - noisy_intervals['Beginning timestamps']
mask = delta_t < pd.Timedelta(10, unit='s')
noisy_intervals.loc[mask,"End timestamps"] += (pd.Timedelta(10, unit='s')-delta_t.loc[mask])/2
noisy_intervals.loc[mask,"Beginning timestamps"] -= (pd.Timedelta(10, unit='s')-delta_t.loc[mask])/2

for ad in project.get_output("10min_reshape").data:
    if not type(ad) == AudioData:
        print('Error')
        continue
    noisy_exclusion = noisy_intervals[
        (noisy_intervals['Beginning timestamps'] < ad.end) &
        (noisy_intervals['End timestamps'] > ad.begin)
    ]

    #Fusion et bornage des evenements à exclure dans une liste d'Events)
    exclusion_set = [ Event(
        begin=max(begin,ad.begin),
        end=min(ad.end,end))
        for begin, end in zip(noisy_exclusion.iloc[:, 0],
                              noisy_exclusion.iloc[:, 1])
    ]
    Event.remove_overlaps(exclusion_set) # fusion

    # Test noisy non vide
    if exclusion_set==[]:
        continue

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
        # exclusion mis a zero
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


# Get and plot the corresponding spectrodata after exclusion

ads_excl = project.get_output("10min_reshape")
sds_excl = SpectroDataset.from_audio_dataset(audio_dataset=ads_excl,
                                            fft=SFT,
                                            )

import matplotlib.dates as mdates
for i,sd_excl in enumerate(sds_excl.data[first:last]):
    axs = figures[i].get_axes()
    sd_excl.plot(ax=axs[1])
    axs[1].set_ylabel("Frequency (Hz)")
    axs[1].set_xlabel("Time (m/%d %H:%M)")
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M:%S"))
plt.show()
# sds_excl.save_spectrogram(folder=Path(r".\audio\data\processed\spectro_10min"))


# # Check the values have been put to 0 :
# audio_values = ad.get_value()
#
# exclusion_idx = (
#     (noisy_exclusion[["Beginning timestamps", "End timestamps"]] - delay - ad.begin)
#     .apply(lambda x: np.round(x.dt.total_seconds() * fs), axis=1)
#     .astype(int)
# )
#
#
# n_samples = len(audio_values)
# failures = []
# for i0, i1 in zip(exclusion_idx.iloc[:, 0], exclusion_idx.iloc[:, 1]):
#     i0, i1 = max(0, i0), min(n_samples, i1)   # borne dans le signal
#     n_nonzero = np.count_nonzero(audio_values[i0:i1])
#     if n_nonzero:
#         failures.append((i0, i1, n_nonzero))
#         print(f"[{i0}:{i1}] -> {n_nonzero} valeurs non nulles sur {i1 - i0}")
#
# assert not failures, f"{len(failures)}/{exclusion_idx.shape[0]} exclusion(s) non mises à zéro"