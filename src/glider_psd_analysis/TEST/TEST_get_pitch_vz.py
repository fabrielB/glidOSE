import src.glider_psd_analysis.glider_noise_workflow as gnw
import pandas as pd
import numpy as np
from pathlib import Path

### Paramètre de config communs ###
year = '2025'
csv_path = Path(r"../../../audio/info_campaigns.csv")
# csv_path = Path(r"./audio/info_campaigns.csv")

PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")
info_cpg = gnw.read_campaign_info(csv_path, year)
# spd_intervals = dict(vz=[10,20])

### Paramètre de calibration ###
sensitivity_db = -200.2        # hydrophone seul
preamp_gain = 25.5             # dB
adc_voltage = 2.5              # V
freq_calibration_max_hz = 60   # Hz
### Paramètre d'analyse spectrale ###
# fs_rspl = None                 # Hz
fs_rspl = 2000                 # Hz
ovlp = 0.5                       # in %
window_duration = 5            # in s
# psd_pypam_bool = False
# audio_export_bool = False
psd_pypam_bool = True
audio_export_bool = True
spectro_bool = False
welch_bool = False
spectrum_bool = False
### Paramètres Pypam ###
dc_subtract_bool = True
# bandwidth = [3,1000]
bandwidth = None

### Paramètres communs à toutes les configs ###
common_test = dict(
    # --- Entrées / sorties ---
    audio_dir=info_cpg["mission_dir"] / info_cpg["audio_path"],
    output_dir=PROJECT_DIR / "audio",
    calibration_file=PROJECT_DIR / "audio" / "GTI_M36_V0.csv",
    # --- Infos campagne ---
    begin=info_cpg["begin_cpg"],
    end=info_cpg["end_cpg"],
    campain_year=year,
    # --- Calibration ---
    sensitivity_db=sensitivity_db,  # hydrophone seul
    preamp_gain=preamp_gain,
    adc_voltage=adc_voltage,
    freq_calibration_max_hz=freq_calibration_max_hz,
    # --- Analyse spectrale ---
    win_duration_s=window_duration,
    overlap=ovlp,
    welch=welch_bool,
    spectrogram=spectro_bool,
    spectrum=spectrum_bool,
    psd_pypam=psd_pypam_bool,
    audio_export=audio_export_bool,
    # --- Exclusion du bruit
    nav_csv=info_cpg["mission_dir"] / info_cpg["nav_path"],
    nav_ascent=True,
    nav_descent=True,
    nav_depth_limit=100.0,
    noise_history_csv=info_cpg["mission_dir"] /
                      "APRES_MISSION" / "NAV" /
                      "seaexplorer_noise_history.csv",
    # --- PyPAM SURVEY PARAMETERS ---
    dc_subtract = dc_subtract_bool,
    bandwidth = bandwidth
)

PITCHES = [[ptch0, ptch0 + 2] for ptch0 in range(14, 24, 2)]
cfg_tests = [
    gnw.WorkflowConfig(
    **common_test,
    speed_criteria=dict(pitch=pitch),
    granularity="audiodata",
    resample_fs=None,
    )
    for pitch in PITCHES
]
cfg_tests_resampled = [
    gnw.WorkflowConfig(
    **common_test,
    speed_criteria=dict(pitch=pitch),
    granularity="audiodata",
    resample_fs=fs_rspl,
    )
    for pitch in PITCHES
]
if __name__ == "__main__":
    ads_preprocessed_, nav_epi = gnw.run_preprocessing(
        cfg_tests[1],
    )
    results = {}
    ad_count = []  # traque le nombre d'audio data par vitesse
    for i,cfg_test in enumerate(cfg_tests):
        print(f"Selection des audio avec un pitch dans {cfg_test.speed_criteria['pitch']} deg.")
        ads_work, df_speed_params = gnw.run_osekit_noise_removal(cfg_test, ads_preprocessed_, nav_epi)
        if cfg_test.psd_pypam and len(ads_work.data) != 0:
            print(f"Lancement de l'analyse PyPAM sur {len(ads_work.data)} audios.")
            gnw.run_pypam_psd_analysis(cfg_test)
            # speedy_df = df_speed_params.loc[[ad.begin for ad in ads_work.data]]
            # speedy_df.to_csv(PROJECT_DIR / f"audio/speed_data_pitch{PITCHES[i]}.csv")
        # if cfg_test.psd_pypam :
        #     gnw.run_pypam_psd_analysis(cfg_test)

        # results[cfg_test.get_speed_tag] = len(ads_work.data)
    # df_results = pd.DataFrame.from_dict(results, orient="index")
    # df_results.to_csv(PROJECT_DIR / f"audio/results{PITCHES[0]}-{PITCHES[-1]}.csv")