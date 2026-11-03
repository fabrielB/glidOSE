import matplotlib as mpl
import matplotlib.pyplot as plt
import pypam
import xarray as xr
mpl.use("TkAgg")
from src.glider_psd_analysis.glider_noise_workflow import PHASES
# analyse des résultats par phase

### plots ###
from scipy.signal import find_peaks
# # psd_hmb_data = xr.open_dataset(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\Resultats_PyPAM\100_1min_CleanAudio_96kHz_ascent_2026\PSD_hmd_480000nfft_0.5overlap.nc")
# # psd_hmb_data = xr.open_dataset(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\Resultats_PyPAM\PSD_hmd_all_audio_test_ascent_only.nc")
# psd_hmb_data = xr.open_dataset(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\Resultats_PyPAM\1000_1min_CleanAudio_96kHz_descent_2026\PSD_hmd_480000nfft_0.5overlap.nc")
fig1, axs1 = plt.subplots(2,3, constrained_layout=True)
axs1=axs1.flatten()
# fig2, axs2 = plt.subplots(2,3, constrained_layout=True)
# axs2=axs2.flatten()

fig1.supxlabel("Frequency [Hz]")
fig1.supylabel("SPL [$dB re 1uPa^2/Hz$]")
for p, t_interval in enumerate(PHASES):
    for state in ("ascent","descent"):
        psd_hmd = xr.open_dataset(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\Resultats_PyPAM" + f"/{phase_tags[p]}_1min_CleanAudio_96kHz_{state}_2026/PSD_hmd_480000nfft_0.5overlap.nc")
        pypam.plots.plot_spectrum_median(
            psd_hmd,
            ax=axs1[p],
            show=False,
            log=True,
            data_var="millidecade_bands",
            frequency_coord="frequency_bins"
        )
        # plot peaks for descent only
        n_pks = 4 # number of peaks to detect
        if state == "descent":
            f_pks, _ = find_peaks(psd_hmd["millidecade_bands"].median(dim='id'),distance=10)
            axs1[p].scatter(psd_hmd["frequency"][f_pks[:n_pks]].values,
                       psd_hmd["millidecade_bands"].median(dim='id')[f_pks[:n_pks]].values, color="red")
            for f_id in f_pks[:n_pks]:
                axs1[p].text(x=psd_hmd["frequency"][f_id],
                        y=psd_hmd["millidecade_bands"].median(dim='id')[f_id]+2,
                        s=f"{float(psd_hmd['frequency'][f_id].values):g} Hz",)

    axs1[p].set_title(f"PHASE {p+1}")
    axs1[p].set_xlim(2.5,1000)
    axs1[p].set_ylim(60,140)
    axs1[p].set_ylabel(None)
    axs1[p].set_xlabel(None)
    ax = axs1[p]
    ax.set_axisbelow(True)
    ax.grid(
        True,
        which="major",
        axis="both",
        color="gray",
        linestyle="--",
        linewidth=0.7,
        alpha=0.7
    )
    ax.grid(
        True,
        which="minor",
        axis="x",
        color="gray",
        linestyle=":",
        linewidth=0.5,
        alpha=0.3
    )            # percentiles = [10, 50, 90]
        # spd = pypam.utils.compute_spd(
        #     psd_hmd, data_var="millidecade_bands", percentiles=percentiles, h=0.5,
        # )
        # pypam.plots.plot_spd(spd,
        #                      ax=axs2[p],
        #                      show=False)
plt.show()
# analyse des résultats par vitesse
# a compléter ...



# # Plot PSD median with peaks detection
#
# f_pks, _ = find_peaks(psd_hmb_data["millidecade_bands"].median(dim='id'),distance=10)
# fig, ax = plt.subplots()
# pypam.plots.plot_spectrum_median(
#     psd_hmb_data,
#     ax=ax,
#     show=False,
#     log=False,
#     data_var="millidecade_bands",
#     frequency_coord="frequency_bins"
# )
# ax.scatter(psd_hmb_data["frequency"][f_pks[:7]].values, psd_hmb_data["millidecade_bands"].median(dim='id')[f_pks[:7]].values, color="red")
# for f_id in f_pks[:7]:
#     ax.text(x=psd_hmb_data["frequency"][f_id],
#             y=psd_hmb_data["millidecade_bands"].median(dim='id')[f_id]+2,
#             s=f"{float(psd_hmb_data['frequency'][f_id].values):g} Hz",)
# ax.set_xlim(0,200)
# ax.grid(True)
# plt.show()
#
# # Plot the SPD with percentiles
# # percentiles = [10, 50, 90]
# spd = pypam.utils.compute_spd(
#     psd_hmb_data, data_var="millidecade_bands", percentiles=percentiles, h=0.5,
# )
# #
# # pypam.plots.plot_spd(spd)

