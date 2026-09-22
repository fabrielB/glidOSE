

# # Sensitivity
#
# ### Sensibilité de l'hydrophone (A VERIFIER)
# sensi_db = -174.7  # Valeur de sensibilité renseignée dans Trac en dB re 1V/uPa
# adc = 2.5  # tension de l'ADC en V
# end_to_end_db = sensi_trac_value - 20 * np.log10(adc)
# print(end_to_end_db)
#
# fs_init, sig = wavfile.read(r".\audio_test\data\audio\original\M62_20260210_215328_166.wav")  # ici en int32
# sig = sig * 10**(end_to_end_db/20)
# #%% resample de l'audio
# # new fs
# fs = 500 # Hz
# # Resample data
# number_of_samples = round(len(sig) * float(fs) / fs_init)
# sig_downsampled = resample(sig, number_of_samples)

import matplotlib.pyplot as plt
import numpy as np
import wave
from scipy.io import wavfile
from scipy.signal import ShortTimeFFT, resample
from scipy.signal.windows import hamming

# ============================================================
# Lecture du signal
# ============================================================

fs_init, sig = wavfile.read(
    r".\audio_test\data\audio\original\M62_20260210_215328_166.wav"
)

with wave.open(r".\audio_test\data\audio\original\M62_20260210_215328_166.wav", "rb") as wav:
    print("Nombre de canaux :", wav.getnchannels())
    print("Fréquence :", wav.getframerate(), "Hz")
    print("Bits par échantillon :", n_bit := wav.getsampwidth() * 8)
    print("Nombre d'échantillons :", wav.getnframes())
sig = sig.astype(float)

# ============================================================
# Conversion ADC -> volts
# ============================================================

adc = 2.5  # V, pleine échelle

sig_V = sig * adc / (2**(n_bit-1)-1)

# ============================================================
# Conversion volts -> µPa
# ============================================================

sensi_db = -174.7  # dB re 1 V/µPa, sensibilité hydro + gain_db du préampli

# sensibilité linéaire en V/µPa
sensi_V_uPa = 10**(sensi_db / 20)

# pression en µPa
sig_uPa = sig_V / sensi_V_uPa

# ============================================================
# Resampling
# ============================================================

fs = 500  # Hz

number_of_samples = round(
    len(sig_uPa) * fs / fs_init
)

sig_downsampled = resample(
    sig_uPa,
    number_of_samples
)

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
    fs=fs
)

Sx = SFT.stft(sig_downsampled)

# ============================================================
# Niveau en dB re 1 µPa
# ============================================================
P_REF = 1 # uPa
Sx_db = 20 * np.log10(np.abs(Sx)/P_REF)

plt.figure()
plt.pcolormesh(
    SFT.t(len(sig_downsampled)),
    SFT.f,
    Sx_db,
    shading="auto"
)

plt.xlabel("Time [s]")
plt.ylabel("Frequency [Hz]")
plt.colorbar(label="dB re 1 µPa")
plt.show()

print("Maximum :", np.max(Sx_db), "dB re 1 µPa")