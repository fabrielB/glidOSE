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
from osekit.core.spectro_data import SpectroData
from osekit.core.instrument import Instrument


sensi_db = -174.7 # dB
adc = 2.5  # tension de l'ADC en V (prise comme coeff de pleine echelle)
end_to_end_db = 20 * np.log10(adc) - sensi_db

af = AudioFile(
    path=Path(r'.\audio_end_to_end_db\data\audio\original\M62_20260210_222228_409.wav'
    ),
    strptime_format="%y%m%d_%H%M%S",
)

ad = AudioData.from_files(
    files=[af],
    begin=af.begin,
    end=af.begin + Timedelta(minutes=10),
    sample_rate=500,
    instrument = Instrument(end_to_end_db=end_to_end_db)
)

# Get and plot the corresponding audiodata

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
                                 fft=SFT)
sd.plot()
plt.show()

exclusion_timestamp = pd.DataFrame({'episode_id':[1,2,3],
                                    'Begin timestamps': [pd.Timestamp("2026-02-10 22:24:00"),pd.Timestamp("2026-02-10 22:27:00"),pd.Timestamp("2026-02-10 22:30:00")],
                                    'End timestamps': [pd.Timestamp("2026-02-10 22:24:10"),pd.Timestamp("2026-02-10 22:27:10"),pd.Timestamp("2026-02-10 22:30:30")],
                                    }).set_index('episode_id').sort_values('Begin timestamps')
exclusion_set = [ Event(
    begin=exclusion_timestamp.iloc[i,0] ,
    end=exclusion_timestamp.iloc[i,1] ) for i in range(exclusion_timestamp.shape[0])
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

sd = SpectroData.from_audio_data(ad,
                                 fft = SFT,
                                 )
sd.plot()
plt.show()