#%%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
from pathlib import Path
def HP_filter_db(freq, f0):
    """filtre d'ordre 1"""
    return 20 * np.log10(np.abs(1j * (freq / f0) / (1 + 1j * (freq / f0))))
# def HP_filter_db2(freq, f0, Q=1/np.sqrt(2)):
#     """filtre d'ordre 2"""
#     return np.abs(-(freq/f0) ** 2 / (1 +  1j * (freq/f0)/Q - (freq/f0) ** 2))


mpl.use('TkAgg')

folder = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\processed\10min_welch")
data = np.load(folder/'2026_02_10_06_20_00_000000+0000.npz')

freq = data['freq'][1:]
freq_slope = np.arange(55,110)
freq_slope2 = np.arange(10,40)
Pxx = data['pxs'][:,1:] # collection of PSD
P_REF = 1e-6 # 1uPa
Pxx_db = 10 * np.log10(Pxx[np.where(np.all(Pxx,axis=1))] / (P_REF**2))  # compute dB values on non all zero lines
Pxx_db_filt = Pxx_db-HP_filter_db(freq, 10)


def slope(freq, power, offset) :
    return 10 * np.log10(freq ** power) + offset
pow =  -3.2
pow2 = -5/3
fig, ax = plt.subplots(figsize=(8, 8))
# for i in range(Pxx_db.shape[0]):
#     px_db = Pxx_db[i,:]
#     ax.semilogx(freq, px_db, alpha=0.1)
ax.semilogx(freq, Pxx_db.mean(axis=0), color='k', label='mean')
ax.semilogx(freq, np.percentile(Pxx_db, q=50, axis=0), color='r', label='median')
ax.semilogx(freq, Pxx_db_filt.mean(axis=0), '--k', label='mean')
ax.semilogx(freq, np.percentile(Pxx_db_filt, q=50, axis=0), '--r', label='median')
ax.semilogx(freq_slope, slope(freq_slope,pow,160), '--b', label='$f^{-3.2}$ slope')
ax.semilogx(freq_slope2, slope(freq_slope2,pow2,135), '--c', label='$f^{-5/3}$ slope')

ax.set_xlabel('Frequency [Hz]')
ax.set_ylabel(r'PSD [dB re $1\mu Pa^2/Hz$]')
ax.set_xlim(3,250)
ax.set_ylim(70,120)
ax.legend()
ax.grid(which='both')
plt.show()

# ============================================================
# # PSD Welch
# # ==========================================================
# # win_size = 60*fs  # Tw*Fs avec Tw = 60 s = 1 min
# win = 2**15  # correspond environ à 65 s soit presque 1min (proche des data de l'article et puissance de 2 pour la fft)
# n_ovp = win//2
#
#
# f, Pxx = welch(sig_Pa,
#                fs=fs,
#                window=hann(win),
#                noverlap=n_ovp,
#                )                              # Pxx is PSD in Pa**2/Hz if sig is in Pa
# Pxx_dB = 10 * np.log10(Pxx/P_REF**2)
#
# sig_soxr = [sig_soxr_qq_Pa, sig_soxr_lq_Pa, sig_soxr_mq_Pa,sig_soxr_vhq_Pa]
# Pxx_dB_soxr = []
# quality = ['QQ','LQ','MQ','VHQ']
# for sig in sig_soxr:
#     f_, Pxx_ = welch(sig,
#                    fs=fs,
#                    window=hann(win),
#                    noverlap=n_ovp,
#                    )
#     Pxx_dB_soxr.append(10 * np.log10(Pxx_/P_REF**2))
#
#
# welch_osekit = np.load(r".\audio_end_to_end_db\processed\welch_1h\welch\2026_02_10_21_50_00_000000.npz")
# freq= welch_osekit["freq"]
# timestamps = welch_osekit["timestamps"]
#
# # ============================================================
# # tracé PSD et comparaison avec les PSD d'osekit
# # ============================================================
#
# plt.figure()
# # for i in range(3):
# #     Pxx_dB_osekit  = 10*np.log10(welch_osekit["pxs"][i]/P_REF**2)
# #     plt.semilogx(freq, Pxx_dB_osekit, label=f'{timestamps[i]}')
#
# Pxx_dB_osekit  = 10*np.log10(welch_osekit["pxs"][1]/P_REF**2)
# plt.semilogx(freq, Pxx_dB_osekit, label="Osekit PSD (soxr resample QQ)")
# plt.semilogx(f, Pxx_dB, 'k', label=f'My PSD (scipy.resample)')
# for i,Pxx_db_sox in enumerate(Pxx_dB_soxr):
#     plt.semilogx(f, Pxx_db_sox, label=f'My PSD (soxr resample {quality[i]})')