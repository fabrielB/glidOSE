#%%
from pandas import Timedelta, Timestamp
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann, hamming
from osekit.public.transform import OutputType, Transform
from osekit.utils.audio import Normalization
from osekit.core.audio_data import AudioData, AudioFile

from pathlib import Path
from osekit import setup_logging
from osekit.public.project import Project

import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
mpl.use("TkAgg")

setup_logging()
project_folder = Path(r".\audio_sensi_adc")
project_folder2 = Path(r".\audio_end_to_end_db")

project_test_sensi = Project.from_json((project_folder / "project.json"))
project_test_end2end_db = Project.from_json((project_folder2 / "project.json"))

#%%
fs = 500 # Hz
win_size = 512
nfft = 1024
ovlp = 0.9
hop = int((1-ovlp)*win_size)
vlim = (42,169)

transform_1h_spectro = Transform(
    output_type=OutputType.SPECTROGRAM,
    begin=Timestamp("2026-02-10 21:50:00"),
    end=Timestamp("2026-02-10 22:50:00"),
    data_duration=Timedelta(minutes=10),
    overlap=0,
    sample_rate=fs,
    normalization=Normalization.DC_REJECT,
    v_lim=vlim,
    fft=ShortTimeFFT(win=hamming(win_size), mfft=nfft, hop=hop, fs=fs),
    name="spectro_1h",
)

sd_spectro_sensi = (project_test_sensi.prepare_spectro(transform=transform_1h_spectro))
sd_spectro_end_to_end_db = (project_test_end2end_db.prepare_spectro(transform=transform_1h_spectro))

# # tracé des deux spectrogrammes
# fig, ax = plt.subplots(1,2)
# sd_spectro_sensi.data[1].plot(ax=ax[0])
# sd_spectro_end_to_end_db.data[1].plot(ax=ax[1])
# fig.colorbar(ax[0].images[-1], ax=ax[0])
# fig.colorbar(ax[1].images[-1], ax=ax[1])
# plt.show()

# tracé d'un seul spectrogramme
fig, ax = plt.subplots()
sd_spectro_end_to_end_db.data[1].plot(ax=ax)
fig.colorbar(ax.images[-1], ax=ax)
plt.show()


#%%
project.delete_transform_with_outputs('spectro_1h')
project_test.run(transform=transform_1h_spectro)
#%%
# Welch 1 min HANN window and 0 overlap.
fs = 500 # Hz
# win_size = 60*fs  # Tw*Fs avec Tw = 60 s = 1 min
win_size = 2**15  # correspond environ à 65 s soit presque 1min (proche des data de l'article et puissance de 2 pour la fft)
hop = win_size
transform_1h = Transform(
    output_type=OutputType.WELCH,
    begin=Timestamp("2026-02-10 21:50:00"),
    end=Timestamp("2026-02-10 22:50:00"),
    data_duration=Timedelta(minutes=10),
    overlap=0,
    sample_rate=fs,
    normalization=Normalization.DC_REJECT,
    fft=ShortTimeFFT(win=hann(win_size), hop=hop, fs=fs),
    name="welch_1h",
)

project.run(transform=transform_1h)
#%%
welch_osekit = np.load(r".\audio\processed\welch_1h\welch\2026_02_10_21_50_00_000000.npz")

#%% Compute welch externally
from scipy.signal import welch
fs = 500 # Hz
# win_size = 60*fs  # Tw*Fs avec Tw = 60 s = 1 min
win_size = 2**15  # correspond environ à 65 s soit presque 1min (proche des data de l'article et puissance de 2 pour la fft)
hop = win_size
# cration de l'audiodata d'une 1h avec la core
folder = Path(r'.\audio\data\audio\original')
afs = [AudioFile(f, strptime_format="%y%m%d_%H%M%S")
    for f in folder.glob("*.wav")
    ]
ad_1h = AudioData.from_files(afs,
                             begin=Timestamp("2026-02-10 21:50:00"),
                             end=Timestamp("2026-02-10 22:50:00")
                             )
ad_1h_values = ad_1h.get_value()

f, Sxx = welch(ad_1h_values.flatten(),
               fs=fs,
               window=hann(win_size),
               )                              # Sxx is PSD in V**2/Hz if ad_1h_values is in V

Sxx_dB = 10 * np.log10(Sxx/project.instrument.end_to_end_db)