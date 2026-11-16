#%%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
from scipy.interpolate import PchipInterpolator
from pathlib import Path
mpl.use('TkAgg')


def HP_filter_db(freq, f0):
    """filtre d'ordre 1"""
    return 20 * np.log10(np.abs(1j * (freq / f0) / (1 + 1j * (freq / f0))))
# def HP_filter_db2(freq, f0, Q=1/np.sqrt(2)):
#     """filtre d'ordre 2"""
#     return np.abs(-(freq/f0) ** 2 / (1 +  1j * (freq/f0)/Q - (freq/f0) ** 2))



# folder_welch = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\processed\10min_welch")
# data = np.load(folder_welch/'2026_02_10_06_20_00_000000+0000.npz')
# folder_welch = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\processed\1min_test_welch_")
# data = np.load(folder_welch/'2026_02_10_06_26_00_000000+0000.npz')
folder_welch = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\processed\10_1min_test_welch_2kHz")
data = np.load(folder_welch/'2026_02_10_08_14_00_000000+0000.npz')
freq = data['freq'][1:]
folder_welch2 = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\processed\10_1min_test_welch_96kHz")
data2 = np.load(folder_welch2/'2026_02_10_08_14_00_000000+0000.npz')
freq2 = data2['freq'][1:]

calibration_data = pd.read_csv(
    r"C:\Users\bremonga\AppData\Local\Temp\bremonga\mcrCache9.9\MANTA_0\MANTA\calibrationinformation\hydrophones\GTI\GTI_M36_V0.csv"
)

sensi = np.interp(np.log10(freq),np.log10(calibration_data["Frequency"]),calibration_data["Sensitivity"]) + 200.2
sensi2 = np.interp(np.log10(freq2),np.log10(calibration_data["Frequency"]),calibration_data["Sensitivity"]) + 200.2

# plt.figure()
# # plt.semilogx(freq,sensi)
# plt.semilogx(calibration_data["Frequency"],calibration_data["Sensitivity"],'k')
# plt.grid(which="both")
# plt.show()
freq_slope = np.arange(30,70)
freq_slope2 = np.arange(1,12)
P_REF = 1e-6 # 1uPa
Pxx = data['pxs'][:,1:] # collection of PSD
Pxx_db = 10 * np.log10(Pxx[np.where(np.all(Pxx,axis=1))] / (P_REF**2))  # compute dB values on non all zero lines
Pxx2 = data2['pxs'][:,1:] # collection of PSD
Pxx_db2 = 10 * np.log10(Pxx2[np.where(np.all(Pxx2,axis=1))] / (P_REF**2))  # compute dB values on non all zero lines

#Filtered PSD
Pxx_db_filt_3db_20Hz = Pxx_db-HP_filter_db(freq, 20)
Pxx_db_filt_3db_10Hz = Pxx_db-HP_filter_db(freq, 10)
Pxx_db_filt = Pxx_db-sensi
Pxx_db_filt_3db_20Hz2 = Pxx_db2-HP_filter_db(freq2, 20)
Pxx_db_filt_3db_10Hz2 = Pxx_db2-HP_filter_db(freq2, 10)
Pxx_db_filt2 = Pxx_db2-sensi2


def slope(freq, power, offset) :
    return 10 * np.log10(freq ** power) + offset
pow =  -3.2
pow2 = -5/3
fig, ax = plt.subplots(figsize=(8, 8))
for i in range(Pxx_db_filt.shape[0]):
    px_db = Pxx_db_filt[i,:]
    px_db2 = Pxx_db_filt2[i,:]
    ax.semilogx(freq, px_db,'b', alpha=0.5)
    ax.semilogx(freq2, px_db2,'r', alpha=0.5)

ax.semilogx(freq, Pxx_db_filt.mean(axis=0), color='k', label='mean')
ax.semilogx(freq2, Pxx_db_filt2.mean(axis=0),'--k', label='mean2')
# ax.semilogx(freq, np.percentile(Pxx_db, q=50, axis=0), color='k', label='No filter')
# # ax.semilogx(freq, Pxx_db_filt.mean(axis=0), '--k', label='mean')
# ax.semilogx(freq, np.percentile(Pxx_db_filt, q=50, axis=0), '--r', label='filter sensitivity')
# ax.semilogx(freq, np.percentile(Pxx_db_filt_3db_20Hz, q=50, axis=0), '--g', label='HP filter -3db@20Hz')
# ax.semilogx(freq, np.percentile(Pxx_db_filt_3db_10Hz, q=50, axis=0), label='HP filter -3db@10Hz')

ax.semilogx(freq_slope, slope(freq_slope,pow,160), '--b', label='$f^{-3.2}$ slope')
ax.semilogx(freq_slope2, slope(freq_slope2,pow2,140), '--c', label='$f^{-5/3}$ slope')
# ax.set_title('1 min PSD')
ax.set_xlabel('Frequency [Hz]')
ax.set_ylabel(r'PSD [dB re $1\mu Pa^2/Hz$]')
ax.set_xlim(1,50000)
# ax.set_ylim(40,140)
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