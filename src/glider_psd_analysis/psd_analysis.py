import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
from pathlib import Path


mpl.use('TkAgg')

folder = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\processed\10min_welch")
data = np.load(folder/'2026_02_10_06_20_00_000000+0000.npz')

freq = data['freq']
Pxx = data['pxs'] # collection of PSD
P_REF = 1e-6 # 1uPa
Pxx_db = 10 * np.log10(Pxx / P_REF)


fig, ax = plt.subplots(figsize=(12, 8))
for i in range(Pxx.shape[0]):
    px_db = Pxx_db[i,:]
    ax.semilogx(freq, px_db, alpha=0.1)
ax.semilogx(freq, Pxx_db.mean(axis=0), color='k')
ax.set_xlabel('Frequency [Hz]')
ax.set_ylabel(r'PSD [Pa$^2$/Hz]')
ax.set_xlim(10,250)
ax.grid()
plt.show()
