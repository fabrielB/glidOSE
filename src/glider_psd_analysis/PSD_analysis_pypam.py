from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pyhydrophone as pyhy
import pypam
import xarray as xr
import pandas as pd
mpl.use("TkAgg")

calib_file = Path(r"C:\Users\bremonga\AppData\Local\Temp\bremonga\mcrCache9.9\MANTA_0\MANTA\calibrationinformation\hydrophones\GTI\GTI_M36_V0.csv")
# audio_folder = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\data\audio\1min_test_audio")
audio_folder = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\data\audio\1000_1min_audios_clean_96kHz")
# audio_folder = Path(r"/audio/data/audio/1min_audio_cleaned_96kHz_2026")

output_folder = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\Resultats_PyPAM")
output_folder.mkdir(parents=True, exist_ok=True)
#%%
# Paramètres d'analyse

fs = 96e3
# fs = 2000
binsize = 60.0
nfft = 2**19
# nfft = 2048
fft_overlap = 0.5

# Déclarer le capteur

# sensitivity : sensibilité en dB re 1 V/µPa
# preamp_gain : gain du préamplificateur en dB
# Vpp : tension crête-à-crête de référence de l'ADC

hydrophone = pyhy.porpoise.Porpoise(
    name="PORPOISE",
    model="SN 348",
    serial_number=4,
    sensitivity=-200.2,
    preamp_gain=25.5,
    Vpp=5.0,
    string_format="%Y_%m_%d_%H_%M_%S_%f%z",
    calibration_file=calib_file,
)

# Initialiser l'analyse du dossier

asa = pypam.ASA(
    hydrophone=hydrophone,
    folder_path=audio_folder,
    extension=".wav",
    include_dirs=False,
    binsize=binsize,
    bin_overlap=0,
    nfft=nfft,
    fft_overlap=fft_overlap,
    timezone="UTC",
    channel=0,
    dc_subtract=False,
)

# Calculer les bandes hybrid millidecade
psd_hmb = asa.hybrid_millidecade_bands(
    db=True,
    method="density",
    band=[1, 1e4],
)
#
# psd_hmb = psd_hmb.where(psd_hmb.frequency_bins > 1, drop=True)

psd_hmb = psd_hmb.assign_coords(
    datetime=pd.to_datetime(
        psd_hmb["datetime"].values, utc=True
    ).tz_localize(None)
)
pypam.plots.plot_spectrum_median(
    psd_hmb, data_var="millidecade_bands", frequency_coord="frequency_bins"
)
# Sauvegarde
psd_hmb.to_netcdf(output_folder / "PSD_hmd_1000_audio_test_ascent_only.nc")
# psd_hmb.to_netcdf(output_folder / "PSD_hmd_full_campagn26.nc")

#%%

# Plot the SPD with percentiles
percentiles = [10, 50, 90]
spd = pypam.utils.compute_spd(
    psd_hmb,
    data_var="millidecade_bands",
    percentiles=percentiles,
    h=0.5
)
pypam.plots.plot_spd(spd)

# Plot a summary
pypam.plots.plot_summary_dataset(
    psd_hmb,
    data_var="millidecade_bands",
    percentiles=percentiles,
    freq_coord="frequency_bins",
)
# # SPD calculée sur les fréquences natives
# spd_native = asa.spd(
#     db=True,
#     h=0.1,
# )
#
# # spd_native.to_netcdf(output_folder / "SPD_native_1000_audio_test.nc")
#
# asa.plot_spd(
#     db=True,
#     h=0.1,
#     save_path=output_folder / "SPD_native_1000_audio_test.png",
# )

# Visualiser également les PSD hybrid millidecade
# (vérifier le nom de variable affiché par print(psd_hmb))
# print(psd_hmb)