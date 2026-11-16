#%%
import datetime
from idlelib.pyparse import trans
from xmlrpc.client import DateTime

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


#################################### ANALYSE TEMPORELLE ################################################
# ============================================================
# Lecture du signal
# ============================================================


file_name = r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\ACOUSTIQUE\Data\20260211_060004_584\M62_20260211_065808_623.wav"
sig_raw, fs_init = sf.read(
    file_name,
)
# # extraire 10 min du signal entre 22h et 22h10 (pour comparaison)
# sig_af = AudioFile(file_name, strptime_format="%y%m%d_%H%M%S")        # get signal as audiofile instead of numpy array
# sig = AudioData.from_files([sig_af],
#                            begin=pd.Timestamp("2026-02-10 22:00:00"),
#                            end=pd.Timestamp("2026-02-10 22:10:00")).get_value().flatten()

# t = np.arange(len(sig))/fs_init
# plt.figure()
# plt.plot(t,sig)
# plt.xlim(0,120)
# plt.show()

## compare sig and sig raw to see if any unwanted change has been made by the extractio of AudioData.from_files().
## If print=True it's good !
# sig_set = set(sig)
# sig_raw_set = set(sig_raw)
# print(sig_raw_set.intersection(sig_set)==sig_set)

# ============================================================
# Resampling
# ============================================================

fs = 500  # Hz

number_of_samples = round(
    len(sig_raw) * fs / fs_init
)

sig_resampled = resample(sig_raw,number_of_samples)
sig_resampled_soxr_qq = soxr.resample(sig_raw, fs_init, fs, quality="QQ")
sig_resampled_soxr_lq = soxr.resample(sig_raw, fs_init, fs, quality="LQ")
sig_resampled_soxr_mq = soxr.resample(sig_raw, fs_init, fs, quality="MQ")
sig_resampled_soxr_vhq = soxr.resample(sig_raw, fs_init, fs, quality="VHQ")


# ============================================================
# DC_reject
# ============================================================
sig_resampled -= sig_resampled.mean()
sig_resampled_soxr_qq -= sig_resampled_soxr_qq.mean()
sig_resampled_soxr_lq -= sig_resampled_soxr_lq.mean()
sig_resampled_soxr_mq -= sig_resampled_soxr_mq.mean()
sig_resampled_soxr_vhq -=sig_resampled_soxr_vhq.mean()



# ============================================================
# conversion du signal en Pa
# ============================================================

adc = 2.5  # V, pleine échelle
sensi_db = -174.7  # dB re 1 V/µPa, sensibilité hydro + gain_db du préampli
s_REF = 1e6  # référence 1 V/uPa en V/Pa
P_REF = 1e-6 # reference 1uPa en Pa

## avec soundfile (sig deja entre (1 et -1)
end_to_end_db = 20 * np.log10(adc) - sensi_db
end_to_end =  P_REF * 10 ** (end_to_end_db/20)
sig_Pa_raw = sig_raw * end_to_end
sig_Pa = sig_resampled * end_to_end
sig_soxr_qq_Pa = sig_resampled_soxr_qq * end_to_end
sig_soxr_lq_Pa = sig_resampled_soxr_lq * end_to_end
sig_soxr_mq_Pa = sig_resampled_soxr_mq * end_to_end
sig_soxr_vhq_Pa = sig_resampled_soxr_vhq * end_to_end




# ============================================================
# Same pipeline but with osekit
# ============================================================
# setup_logging()
# project_folder2 = Path(r".\audio_end_to_end_db")
# project_test_end2end_db = Project.from_json((project_folder2 / "project.json"))
#
# transform_audio = Transform(
#     output_type=OutputType.AUDIO,
#     begin=pd.Timestamp("2026-02-10 22:00:00"),
#     end=pd.Timestamp("2026-02-10 22:10:00"),
#     sample_rate=fs,
#     normalization=Normalization.DC_REJECT,
#     name="audio_22h_22h10",
# )
# sig_Pa_osekit = (project_test_end2end_db.prepare_audio(transform=transform_audio)).data[0].get_value_calibrated().flatten()
# time = np.arange(len(sig_Pa))/fs
# error = sig_Pa - sig_Pa_osekit
# plt.figure()
# plt.plot(time, sig_Pa, label='my computation')
# plt.plot(time, sig_Pa_osekit, label='osekit computation')
#
# plt.grid()
# plt.legend()
# plt.show()
# # plt.figure()
# # plt.plot(error)
# # plt.show()

#################################### TESTS TEMPOREL #######################################################

# np.all(sig_soxr_qq_Pa==sig_Pa_osekit)


#################################### ANALYSE FREQUENTIELLE ################################################

# ============================================================
# Spectrogramme
# ============================================================

win_size = 512
nfft = 1024
ovlp = 0.9

hop = int((1 - ovlp) * win_size)

SFT = ShortTimeFFT(
    win=hamming(win_size),
    mfft=nfft,
    hop=hop,
    fs=fs,
    scale_to="psd"
)

Sx = SFT.spectrogram(sig_Pa)             # dimension de Sx : Pa^2 (signal réel car on utilise .spectrogram et pas .stf)
# t0 = pd.Timestamp('2026-02-10 21:53:28')
# tf = t0 + pd.Timedelta(len(sig)/fs_init, unit='s')
# time = pd.date_range(start=t0, end=tf, periods=Sx.shape[1])

# ============================================================
# PSD Welch
# ============================================================
# win_size = 60*fs  # Tw*Fs avec Tw = 60 s = 1 min
win = 2**15  # correspond environ à 65 s soit presque 1min (proche des data de l'article et puissance de 2 pour la fft)
n_ovp = win//2


f, Pxx = welch(sig_Pa,
               fs=fs,
               window=hann(win),
               noverlap=n_ovp,
               )                              # Pxx is PSD in Pa**2/Hz if sig is in Pa
Pxx_dB = 10 * np.log10(Pxx/P_REF**2)

fs_raw = fs_init
win_raw = 2**21
n_ovp_raw = win_raw//2
f_raw, Pxx_raw = welch(sig_Pa_raw,
               fs=fs_raw,
               window=hann(win_raw),
               noverlap=n_ovp_raw,
               )                              # Pxx is PSD in Pa**2/Hz if sig is in Pa
Pxx_dB_raw = 10 * np.log10(Pxx_raw/P_REF**2)

sig_soxr = [sig_soxr_qq_Pa, sig_soxr_lq_Pa, sig_soxr_mq_Pa,sig_soxr_vhq_Pa]
Pxx_dB_soxr = []
quality = ['QQ','LQ','MQ','VHQ']
for sig in sig_soxr:
    f_, Pxx_ = welch(sig,
                   fs=fs,
                   window=hann(win),
                   noverlap=n_ovp,
                   )
    Pxx_dB_soxr.append(10 * np.log10(Pxx_/P_REF**2))


# welch_osekit = np.load(r".\audio_end_to_end_db\processed\welch_1h\welch\2026_02_10_21_50_00_000000.npz")
# freq= welch_osekit["freq"]
# timestamps = welch_osekit["timestamps"]

# ============================================================
# tracé PSD et comparaison avec les PSD d'osekit
# ============================================================

plt.figure()
# for i in range(3):
#     Pxx_dB_osekit  = 10*np.log10(welch_osekit["pxs"][i]/P_REF**2)
#     plt.semilogx(freq, Pxx_dB_osekit, label=f'{timestamps[i]}')

# Pxx_dB_osekit  = 10*np.log10(welch_osekit["pxs"][1]/P_REF**2)
# plt.semilogx(freq, Pxx_dB_osekit, label="Osekit PSD (soxr resample QQ)")
plt.semilogx(f, Pxx_dB, 'k', label=f'My PSD (scipy.resample)')
plt.semilogx(f, Pxx_dB_raw, 'r', label=f'My PSD raw')

for i,Pxx_db_sox in enumerate(Pxx_dB_soxr):
    plt.semilogx(f, Pxx_db_sox, label=f'My PSD (soxr resample {quality[i]})')

plt.xlim(1,300)
plt.ylim(70,120)
plt.legend()
plt.title('PSDs of audio from 22h to 22h10 on 2026/02/10')
plt.xlabel('Frequency [Hz]')
plt.ylabel(r'PSD [dB re $1\mu Pa^2/Hz$]')
plt.grid(which='both')
plt.show()

# # ============================================================
# # Tracé du spectrogramme de puissance (scale_to="psd")
# # ============================================================
# Sx_db = 10 * np.log10(Sx/P_REF**2)
# #
# plt.figure(figsize=(12, 6))
# plt.pcolormesh(
#     SFT.t(len(sig_downsampled)),
#     SFT.f,
#     Sx_db,
#     shading="auto",
#     cmap = 'viridis',
# )
#
# plt.xlabel("Time [min]")
# plt.ylabel("Frequency [Hz]")
# plt.colorbar(label="dB re 1 µPa^2/Hz")
# # plt.xlim(
# #     pd.Timestamp('2026-02-10 22:00:00'),
# #     pd.Timestamp('2026-02-10 22:10:00')
# # )
# plt.show()
#
# print("Maximum :", np.max(Sx_db), "dB re 1 µPa^2/Hz")
#
