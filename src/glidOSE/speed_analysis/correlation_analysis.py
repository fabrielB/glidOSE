""" Objectif : corréler le niveau de bruit du glider (par bande de fréquence) aux critères de vitesse
(stw, vz, pitch, ballast), pour mettre en évidence le bruit d'écoulement.

Pour chaque bande de fréquence de BANDS, un fichier csv (critères de vitesse + niveau de bruit de chaque
audiodata d'1 min) est écrit dans :
    <audio>/correlation_data/<FIXED_CRITERIA>/<année>/band_<f_min>-<f_max>Hz_<année>.csv
Ces fichiers servent aux nuages de points, puis au coefficient de corrélation en fonction de la fréquence.

Ce fichier ne contient que le choix de l'analyse, l'accès aux PSD et le tracé :
    - fonctions de corrélation      -> correlation_tools.py
    - fonctions génériques / cache  -> speed_data_tools.py
    - paramètres de campagne        -> campaign_settings.py
"""
import matplotlib as mpl

mpl.use("TkAgg")
import matplotlib.pyplot as plt
import xarray as xr

from glidOSE.speed_analysis.campaign_settings import make_settings
from glidOSE.speed_analysis.correlation_tools import (
    band_csv_path,
    build_correlation_tables,
    compute_correlations,
    make_bands,
    make_decidecade_bands,
    nearest_band,
    plot_correlation_vs_frequency,
    plot_scatter,
    plot_scatter_all_bands,
    read_band_tables,
)
from glidOSE.psd_analysis.config import WorkflowConfig
from glidOSE.psd_analysis.naming import get_output_folder_name
from glidOSE.psd_analysis.pipelines import run_pypam_psd_analysis,run_preprocessing,run_osekit_pipeline

# ============================== CHOIX DE L'ANALYSE ==============================
FIXED_CRITERIA = "pitch"  # critère découpé en tranches : "stw", "vz", "pitch" ou "ballast"
FORCE_RECOMPUTE = False  # True : recalcule les fichiers de bande même s'ils existent
SAVE_FIGURES = False

# Bandes analysées : bins de 1 Hz centrés sur 1, 2, ... 100 Hz (bandes hybrid millidécade de 1 Hz jusqu'à 455 Hz)
BANDS = make_bands(5, 100.5, 1.0)
BANDS = make_decidecade_bands(5,12)

CORR_METHOD = "spearman"  # "pearson" (linéaire) ou "spearman" (rang) : à trancher après les nuages de points
BY_SLICE = False  # True : un coefficient par tranche du critère fixe
SCATTER_FREQS_HZ = [5,6,8,10,12,15,18,23,29,36,45,57]  # fréquences des nuages de points (bande la plus proche)
REFERENCE_HZ = 20  # repère vertical sur r(f)



# ============================== ACCES AUX PSD ==============================
def load_psd(cfg: WorkflowConfig) -> xr.Dataset:
    """Renvoie la PSD (dB re 1 µPa²/Hz) de la config, avec les dimensions TIME_DIM et FREQ_DIM
    de correlation_tools.py (par défaut "time" et "frequency").
    """
    nc_path = get_output_folder_name(cfg, kind="psd_pypam") / f"PSD_hmd_{cfg.nfft}nfft_{cfg.spectral.overlap}overlap.nc"   # chemin du netcdf pour cette config
    audio_path = get_output_folder_name(cfg, kind="audio")
    if not nc_path.exists() and audio_path.exists():
        run_pypam_psd_analysis(cfg)
    elif not audio_path.exists():
        ads_preprocessed, nav_episodes = run_preprocessing(cfg)
        run_osekit_pipeline(cfg, ads_preprocessed, nav_episodes)
        run_pypam_psd_analysis(cfg)
    return xr.load_dataset(nc_path)


if __name__ == "__main__":
    settings = make_settings(FIXED_CRITERIA, force_recompute=FORCE_RECOMPUTE)

    # 1) Un fichier par bande (calcule seulement les bandes manquantes)
    build_correlation_tables(settings, BANDS, load_psd)

    # 2) Relecture + coefficients
    tables = read_band_tables(settings, BANDS)
    corr_df = compute_correlations(tables, method=CORR_METHOD, by_slice=BY_SLICE)
    corr_df.to_csv(
        settings.correlation_dir / f"correlation_{CORR_METHOD}_{FIXED_CRITERIA}_{settings.year}.csv", index=False,
    )

    # 3) Nuages de points
    # (une figure par bande)
    scatter_figs = []
    for f_hz in SCATTER_FREQS_HZ:
        band = nearest_band(list(tables), f_hz)
        scatter_figs.append((band, plot_scatter(tables[band], band, settings.plotted_criterias)))
    # One fig for the chosen criterie (default criteria is stw, one ax per band)
    criteria = "stw"
    plot_scatter_all_bands(tables, BANDS, criteria)
    # 4) Coefficient en fonction de la fréquence
    fig_corr = plot_correlation_vs_frequency(corr_df, settings.plotted_criterias, reference_hz=REFERENCE_HZ)

    if SAVE_FIGURES:
        fig_dir = settings.correlation_dir / "fig"
        fig_dir.mkdir(parents=True, exist_ok=True)
        for band, fig in scatter_figs:
            fig.savefig(fig_dir / band_csv_path(settings, band).with_suffix(".png").name, dpi=150)
        fig_corr.savefig(fig_dir / f"correlation_{CORR_METHOD}_{FIXED_CRITERIA}_{settings.year}.png", dpi=150)

    plt.show()
