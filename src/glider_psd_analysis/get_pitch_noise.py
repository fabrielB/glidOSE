#%%
from pathlib import Path

import pandas as pd
from pandas import Timedelta

from scipy.signal.windows import hamming
from scipy.signal import ShortTimeFFT

import numpy as np
import matplotlib.pyplot as plt

from osekit.core.audio_data import AudioData
from osekit.core.audio_file import AudioFile
from osekit.core.audio_item import AudioItem
from osekit.core.event import Event
from osekit.utils.audio import Normalization
from osekit.core.spectro_data import SpectroData
from osekit.core.instrument import Instrument
import matplotlib as mpl
from unicodedata import normalize

mpl.use('TkAgg')

input_dir26 = Path(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\NAV") # nav 2026

## get nav dataframe of 2026 campagne
nav26 = pd.read_csv(input_dir26 / "nav26.csv",
                 parse_dates=['Timestamp'])
## get noise history dataframe of 2026 campagne
start_campaign = pd.Timestamp('2026-02-10 00:00:00', tz='UTC')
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
fs = 500

folder = Path(r'.\audio')
afs = [AudioFile(f, strptime_format="%y%m%d_%H%M%S", timezone='UTC')
    for f in folder.glob("*.wav")
    ]
# start = pd.Timestamp("2026-02-10 21:20:00",tz="UTC")
# end = pd.Timestamp("2026-02-19 00:40:00", tz="UTC")
start = afs[0].begin
end = afs[-1].end
ad = AudioData.from_files(afs,
                            begin=start,
                            end=end,
                            instrument=Instrument(end_to_end_db=end_to_end_db),
                            sample_rate=fs,
                            normalization=Normalization.DC_REJECT
                             )

noisy_exclusion = noisy_intervals[
    (noisy_intervals['Beginning timestamps'] < end) &
    (noisy_intervals['End timestamps'] > start)
]
delay = pd.Timedelta(4,units='s')
exclusion_set = [ Event(
    begin=begin ,
    end=max(end,begin+pd.Timedelta(5, units='s')))
    for begin, end in zip(noisy_exclusion.iloc[:, 0]-delay,
                          noisy_exclusion.iloc[:, 1]-delay*0.75)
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
    # if i > 0 and exclusion_set[i-1].end > exclusion_set[i].begin:
    #     raise ValueError('Exclusion intervals should not overlap')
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
                end=max(exclusion_set[i].end,exclusion_set[i+1].begin),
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
ad.items = items


# assert sum(1 for v in ad.get_value() if v == 0) == 30000

# Get and plot the corresponding audiodata after exclusion

win_size = 512
nfft = 1024
ovlp = 0.9
fs = 500
hop = int((1 - ovlp) * win_size)

# SFT = ShortTimeFFT(
#     win=hamming(win_size),
#     mfft=nfft,
#     hop=hop,
#     fs=fs,
#     scale_to="psd"
# )
#
# sd = SpectroData.from_audio_data(ad,
#                                  fft = SFT,
#                                  )
# sd.plot()
# plt.show()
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