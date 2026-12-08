from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pypam
import xarray as xr
from scipy.signal import find_peaks
from glider_psd_analysis.naming import run_tag
from CONFIG.TEST_get_pitch_vz import cfg_stw_resampled,cfg_vz_resampled, cfg_pitch_resampled, cfg_ballast_resampled
mpl.use("TkAgg")
#%%
###################### analyse des résultats par vitesse ############################
cfg = cfg_stw_resampled ##### Choisir cfg_**speed_criteria**_resampled selon le besoin
fs = 2000 # Hz
win = 5 # s
ovlp = 0.5

tags = np.array([list(run_tag(cfg, folder_name='psd_pypam')) for cfg in cfg])
folder = tags[:,3]
speed = tags[:,1]
colors = plt.cm.plasma(np.linspace(0,0.9,len(speed)))
handles = []
fig, axs = plt.subplots(len(folder)//2+1,2, sharex=True, sharey=True, constrained_layout=True)
axs = axs.flatten()
fig.supxlabel("Frequency [Hz]")
fig.supylabel("SPL [$dB re 1uPa^2/Hz$]")


fig_sol, ax_sol = plt.subplots()
ax_sol.set_xlabel("Frequency [Hz]")
ax_sol.set_ylabel("SPL [$dB re 1uPa^2/Hz$]")

for p in range(2,len(folder)):
    print(folder[p])
    # psd_hmd = xr.open_dataset(Path(folder[p]) / f"PSD_hmd_{int(fs*win)}nfft_{ovlp}overlap.nc")
    psd_hmd = xr.open_dataset(Path(r"C:\Users\bremonga\PycharmProjects\glidOSE\audio\data\pypam\20250119T001000-20250128T201000_1min_CleanAudio_96kHz_all_21-24cm.s-1_audiodata_2025\PSD_hmd_480000nfft_0.5overlap.nc"))
    pypam.plots.plot_spectrum_median(
        psd_hmd,
        ax=axs[p],
        show=False,
        log=True,
        data_var="millidecade_bands",
        frequency_coord="frequency_bins"
    )
    axs[p].set_title(f"{speed[p]}")
    axs[p].set_xlim(2.5, 1000)
    axs[p].set_ylim(60, 140)
    axs[p].set_ylabel(None)
    axs[p].set_xlabel(None)
    ax = axs[p]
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
    )
    n_lines_before = len(ax_sol.lines)

    pypam.plots.plot_spectrum_median(
        psd_hmd,
        ax=ax_sol,
        percentiles=[50,50],
        show=False,
        log=True,
        data_var="millidecade_bands",
        frequency_coord="frequency_bins",
        c=colors[-(p+1)],
    )
    ax_sol.set_title(f"PSD with ballast")
    ax_sol.set_xlim(2.5, 1000)
    ax_sol.set_ylim(60, 140)
    ax = ax_sol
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
    )
    handles.extend(ax_sol.lines[n_lines_before:])

ax_sol.legend(
    handles=handles,
    labels=[f"{s}" for s in speed],
)
plt.show()
fin=1
    #%%
###################### analyse des résultats par phase ############################
### plots ###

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
    )
    # percentiles = [10, 50, 90]
    # spd = pypam.utils.compute_spd(
    #     psd_hmd, data_var="millidecade_bands", percentiles=percentiles, h=0.5,
    # )
    # pypam.plots.plot_spd(spd,
    #                      ax=axs2[p],
    #                      show=False)
plt.show()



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

