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

mpl.use("TkAgg")  # avant l'import de pyplot / correlation_tools
import matplotlib.pyplot as plt
import xarray as xr

from campaign_settings import make_settings
from correlation_tools import (
    band_csv_path,
    build_correlation_tables,
    compute_correlations,
    make_bands,
    nearest_band,
    plot_correlation_vs_frequency,
    plot_scatter,
    read_band_tables,
)
from glider_psd_analysis.config import WorkflowConfig
from glider_psd_analysis.naming import get_output_folder_name
from glider_psd_analysis.pipelines import run_pypam_psd_analysis

# ============================== CHOIX DE L'ANALYSE ==============================
FIXED_CRITERIA = "stw"  # critère découpé en tranches : "stw", "vz", "pitch" ou "ballast"
FORCE_RECOMPUTE = False  # True : recalcule les fichiers de bande même s'ils existent
SAVE_FIGURES = True

# Bandes analysées : bins de 1 Hz centrés sur 1, 2, ... 100 Hz (bandes hybrid millidécade de 1 Hz jusqu'à 455 Hz)
BANDS = make_bands(0.5, 100.5, 1.0)

CORR_METHOD = "pearson"  # "pearson" (linéaire) ou "spearman" (rang) : à trancher après les nuages de points
BY_SLICE = False  # True : un coefficient par tranche du critère fixe
SCATTER_FREQS_HZ = [10, 100]  # fréquences des nuages de points (bande la plus proche)
REFERENCE_HZ = 20  # repère vertical sur r(f)

# Nom des variables du netcdf -> A ADAPTER
PSD_VAR = "millidecade_bands"


# ============================== ACCES AUX PSD ==============================
def load_psd(cfg: WorkflowConfig) -> xr.DataArray:
    """Renvoie la PSD (dB re 1 µPa²/Hz) de la config, avec les dimensions TIME_DIM et FREQ_DIM
    de correlation_tools.py (par défaut "time" et "frequency").

    A ADAPTER : accède au netcdf écrit par run_pypam_pds_analysis() ou le crée s'il n'existe pas.
    Squelette :
        nc_path = ...  # chemin du netcdf pour cette config
        if not nc_path.exists():
            run_pypam_pds_analysis(...)  # mêmes arguments que dans ta pipeline
        with xr.open_dataset(nc_path) as ds:
            return ds[PSD_VAR].load()
    """
    nc_path = get_output_folder_name(cfg, kind="psd_pypam")  # chemin du netcdf pour cette config
    if not nc_path.exists():
        run_pypam_psd_analysis(cfg)  # mêmes arguments que dans ta pipeline
    with xr.open_dataset(nc_path) as ds:
        return ds[PSD_VAR].load()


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
    scatter_figs = []
    for f_hz in SCATTER_FREQS_HZ:
        band = nearest_band(list(tables), f_hz)
        scatter_figs.append((band, plot_scatter(tables[band], band, settings.plotted_criterias)))

    # 4) Coefficient en fonction de la fréquence
    fig_corr = plot_correlation_vs_frequency(corr_df, settings.plotted_criterias, reference_hz=REFERENCE_HZ)

    if SAVE_FIGURES:
        fig_dir = settings.correlation_dir / "fig"
        fig_dir.mkdir(parents=True, exist_ok=True)
        for band, fig in scatter_figs:
            fig.savefig(fig_dir / band_csv_path(settings, band).with_suffix(".png").name, dpi=150)
        fig_corr.savefig(fig_dir / f"correlation_{CORR_METHOD}_{FIXED_CRITERIA}_{settings.year}.png", dpi=150)

    plt.show()
