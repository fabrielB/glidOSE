########################################################################################################################
# L'objectif de ces tests est d'évaluer le nombre d'audiodatas qui sont retirés à
# l'application des différents filtres du workflow.
#
# ### Premier test : UNIQUEMENT filtre navstates Going up/Going down ###
# threshold_ratio = 0.9
# history_noise_csv = None # pas de noise_csv donc pas de détéction des bruits de pilotage
# depth_lim = -np.inf            # retire la supprésion des ad par profondeur
# # --> il ne reste plus que la selection up/down...
#
# ### Deuxième test : filtre navstates Going up/Going down + filtre profondeur ###
# threshold_ratio = 0      # retire la suppression des ad bruités par le pilotage
# depth_lim = 100
# # --> il ne reste plus que la selection up/down et la selcetion par profondeur
#
#
# ### Troisième test : tous les filtres ###
# threshold_ratio = 0.9
# depth_lim = 100
# # --> les trois selection sont appliquées
#
# ### Quatrième test :  tous les filtres (plus stricte sur les bruit de pilotages) ###
# threshold_ratio = 1      # le moindre bruit supprime l'audio... tri plus selectif
# depth_lim = 100
# # --> les trois selection sont appliquées
########################################################################################################################

import src.glider_psd_analysis.glider_noise_workflow as gnw
import pandas as pd
import numpy as np
from pathlib import Path

### Paramètre de config communs ###
year = '2026'
csv_path = Path(r"../../../audio/info_campaigns.csv")
PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")

info_cpg = gnw.read_campaign_info(csv_path, year)

### Paramètres communs à toutes les configs ###
common_test = dict(
                audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
                output_dir=PROJECT_DIR / "audio",
                calibration_file=PROJECT_DIR / "audio" / "GTI_M36_V0.csv",
                nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
                campain_year=year,
                dc_subtract=True,
                sensitivity_db=-200.2,  # hydrophone seul
                preamp_gain=25.5,
                freq_calibration_max_hz=60,
                begin=info_cpg["begin_cpg"],
                end=info_cpg["end_cpg"],
                nav_ascent=True,
                nav_descent=True,
)
test1_param = dict(
    min_populated_ratio = 0.9,
    nav_depth_limit = -np.inf,
    noise_history_csv = None
)
test2_param = dict(
    min_populated_ratio = 0.9,
    nav_depth_limit = 100,
    noise_history_csv = None
)
test3_param = dict(
    min_populated_ratio = 0.9,
    nav_depth_limit = 100,
    noise_history_csv=info_cpg["mission_dir"] / "APRES_MISSION" / "NAV" / "seaexplorer_noise_history.csv",
)
test4_param = dict(
    min_populated_ratio = 0.9999,  # todo issue quand on met a 1 rien ne passe
    nav_depth_limit = 100,
    noise_history_csv=info_cpg["mission_dir"] / "APRES_MISSION" / "NAV" / "seaexplorer_noise_history.csv",
)
test_params = [test1_param, test2_param, test3_param, test4_param]

if __name__ == "__main__":
    rows=[]
    for test_num,test_param in enumerate(test_params):
        print(f"Résultats du test {test_num+1}")
        cfg_test = gnw.WorkflowConfig(
            **common_test,
            **test_param,
        )
        ads_preprocessed_, nav_epi = gnw.run_preprocessing(
            cfg_test,
        )
        ads_clean,_ = gnw.run_osekit_noise_removal(
            cfg_test,
            ads_preprocessed_,
            nav_epi,
        )
        # collecte des résultats des tests
        n_total = len(ads_preprocessed_.data)
        n_kept = len(ads_clean.data)
        print(f"Total: {n_total}, Kept: {n_kept}, Removed: {n_total - n_kept}")
        rows.append(dict(test=test_num, kept=n_kept, removed=n_total - n_kept))

