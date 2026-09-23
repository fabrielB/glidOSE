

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
from pandas import Timestamp
import matplotlib.pyplot as plt
import numpy as np
import wave
from scipy.io import wavfile
import soundfile as sf
from scipy.signal import ShortTimeFFT, resample
from scipy.signal.windows import hamming
import matplotlib as mpl
mpl.use('TkAgg')

# ============================================================
# Lecture du signal
# ============================================================

# fs_init, sig = wavfile.read(
#     r".\audio_test\data\audio\original\M62_20260210_215328_166.wav"
# )
sig, fs_init = sf.read(
    r".\audio_test\data\audio\original\M62_20260210_215328_166.wav",
)

# t = np.arange(len(sig))/fs_init
# plt.figure()
# plt.plot(t,sig)
# plt.xlim(0,120)
# plt.show()

# with wave.open(r".\audio_test\data\audio\original\M62_20260210_215328_166.wav", "rb") as wav:
#     print("Nombre de canaux :", wav.getnchannels())
#     print("Fréquence :", wav.getframerate(), "Hz")
#     print("Bits par échantillon :", n_bit := wav.getsampwidth() * 8)
#     print("Nombre d'échantillons :", wav.getnframes())
# sig = sig.astype(float)

# ============================================================
# Conversion ADC -> volts
# ============================================================

adc = 2.5  # V, pleine échelle

# sig_V = sig * adc / (2**(n_bit-1)-1)
sig_V = sig * adc

# ============================================================
# Conversion volts -> µPa
# ============================================================

sensi_db = -174.7  # dB re 1 V/µPa, sensibilité hydro + gain_db du préampli
s_REF = 1e6  # référence 1 V/uPa en V/Pa
P_REF = 1e-6 # reference 1uPa en Pa

# sensibilité linéaire en V/Pa
sensi_V_Pa = s_REF * 10 ** (sensi_db / 20)

# pression en µPa
# sig_Pa = sig_V / sensi_V_Pa

# #raisonnement équivalent avec end_to_end_db :
# end_to_end_db = 20 * np.log10(adc/(2**(n_bit-1)-1)) - sensi_db
# sig_uPa = sig * 10 ** (end_to_end_db/20)

# avec soundfile (sig deja entre (1 et -1)
end_to_end_db = 20 * np.log10(adc) - sensi_db
end_to_end =  P_REF * 10 ** (end_to_end_db/20)
sig_Pa = sig * end_to_end

# ============================================================
# Resampling
# ============================================================

fs = 500  # Hz

number_of_samples = round(
    len(sig_Pa) * fs / fs_init
)

sig_downsampled = resample(
    sig_Pa,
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
# Tracé du spectrogramme (Problème la STFT ne renvoie pas les valeurs en Pa RMS comme on voudrait...)
# ============================================================
Sx_db = 20 * np.log10(np.abs(Sx)/P_REF)
#%%%
plt.figure(figsize=(12, 6))
plt.pcolormesh(
    SFT.t(len(sig_downsampled))/60,
    SFT.f,
    Sx_db,
    shading="auto",
    cmap = 'viridis',
)

plt.xlabel("Time [min]")
plt.ylabel("Frequency [Hz]")
plt.colorbar(label="dB re 1 µPa")
plt.xlim(6,17)
plt.show()

print("Maximum :", np.max(Sx_db), "dB re 1 µPa")