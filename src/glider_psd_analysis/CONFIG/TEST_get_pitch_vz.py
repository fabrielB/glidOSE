from pathlib import Path
from src.glider_psd_analysis.config import WorkflowConfig
from src.glider_psd_analysis.pipelines import run_preprocessing, run_pypam_psd_analysis, run_osekit_pipeline
from src.glider_psd_analysis.campaign import read_campaign_info

### Paramètre de config communs ###
year = '2026'
csv_path = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis\audio\info_campaigns.csv")

PROJECT_DIR = Path(r"C:\Users\bremonga\PycharmProjects\glider_psd_analysis")
info_cpg = read_campaign_info(csv_path, year)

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
    campaign_year=year,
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
PITCHES = [[ptch0, ptch0 + 2] for ptch0 in range(14, 18, 2)]

VZ = [[vz0, vz0 + 3] for vz0 in range(5, 23, 3)]
BALLAST = [[blst0, blst0 + 100] for blst0 in range(70, 570, 100)]
STW = [[stw0,stw0+3] for stw0 in range(15, 66, 3)]

cfg_pitch_resampled = [
    WorkflowConfig(
    **common_test,
    speed_criteria=dict(pitch=pitch),
    export_folder_names=dict(audio=f"audio_{pitch}",
                             psd_pypam=f"PSD_{pitch}"),
    granularity="audiodata",
    resample_fs=fs_rspl,
    )
    for pitch in PITCHES
]
cfg_vz_resampled = [
    WorkflowConfig(
    **common_test,
    speed_criteria=dict(vz=vz),
    export_folder_names=dict(audio=f"audio_{vz}",
                             psd_pypam=f"PSD_{vz}"),
    granularity="audiodata",
    resample_fs=fs_rspl,
    )
    for vz in VZ
]

cfg_ballast_resampled = [
    WorkflowConfig(
    **common_test,
    speed_criteria=dict(ballast=ballast),
    export_folder_names=dict(audio=f"audio_{ballast}",
                             psd_pypam=f"PSD_{ballast}"),
    granularity="audiodata",
    resample_fs=fs_rspl,
    )
    for ballast in BALLAST
]
cfg_stw_resampled = [
    WorkflowConfig(
    **common_test,
    speed_criteria=dict(stw=stw),
    export_folder_names=dict(audio=f"audio_{stw}",
                             psd_pypam=f"PSD_{stw}"),
    granularity="audiodata",
    resample_fs=fs_rspl,
    )
    for stw in STW
]

if __name__ == "__main__":
    ads_preprocessed_, nav_epi = run_preprocessing(
        cfg_pitch_resampled[0],
    )

    for i,cfg_test in enumerate(cfg_pitch_resampled):
        print(f"Selection des audio avec un ballast dans {cfg_test.speed_criteria['pitch']} cm/s.")
        ads_work, df_speed_params = run_osekit_pipeline(cfg_test, ads_preprocessed_, nav_epi)
        if cfg_test.psd_pypam and len(ads_work.data) != 0:
            print(f"Lancement de l'analyse PyPAM sur {len(ads_work.data)} audios.")
            run_pypam_psd_analysis(cfg_test)
