
from __future__ import annotations
from collections.abc import Sequence
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann

import osekit.config as config
from osekit.core.audio_dataset import AudioDataset
from osekit.core.base_dataset import BaseDataset
from osekit.core.audio_file import AudioFile

from osekit.core.instrument import Instrument
from osekit.core.spectro_dataset import SpectroDataset

import json
import pyhydrophone as pyhy
import pypam
import xarray as xr

from glider_psd_analysis.config import WorkflowConfig
from glider_psd_analysis.navigation import (get_nav_noise, load_noise_history, get_pilot_noise, delay_noise_intervals,
                                            get_nav_episodes, load_nav_episodes, save_nav_episodes)
from glider_psd_analysis.naming import (get_output_folder_name,
                                        get_preprocessed_folder,
                                        get_preprocessed_cache_folder,
                                        get_navigation_cache_folder)
from glider_psd_analysis.cleaning import clean_dataset
from glider_psd_analysis.metadata import (
    build_preprocessing_metadata,
    build_nav_episodes_metadata,
    build_cleanaudio_metadata,
    build_psdpypam_metadata,
    is_nav_episodes_cache_valid,
    is_audio_dataset_cache_valid,
    write_metadata,
    find_matching_cache,
    compute_metadata_hash
)

INTERVAL_COLUMNS = ("Beginning timestamps", "End timestamps")


def build_audio_dataset(cfg: WorkflowConfig) -> AudioDataset:
    """
    Build the audio dataset described by the configuration. Reshaping + resampling (if asked).

    Parameters
    ----------
    cfg : WorkflowConfig

    Returns
    -------
    AudioDataset
        One AudioData per "cfg.data_duration".

    Notes
    -----
    This function changes a global OSEkit setting: it updates
    "osekit.config.resample_quality_settings" in place with
    "cfg.resample_quality" (for both up- and downsampling).
    """

    config.resample_quality_settings.update(
        downsample=cfg.resample_quality,
        upsample=cfg.resample_quality,
    )
    audio_files = sorted(
        p
        for p in Path(cfg.audio_dir).rglob("*")
        if p.suffix.lower() in cfg.audio_extensions
    )
    if not audio_files:
        msg = f"Aucun fichier {cfg.audio_extensions} trouvé dans {cfg.audio_dir}"
        raise FileNotFoundError(msg)

    afs = [
        AudioFile(path, strptime_format=cfg.strptime_format, timezone=cfg.timezone)
        for path in audio_files
    ]

    ads = AudioDataset.from_files(
        afs,
        name="ads_preprocessed",
        begin=cfg.begin if cfg.begin is not None else min(af.begin for af in afs),
        end=cfg.end if cfg.end is not None else max(af.end for af in afs),
        data_duration=cfg.data_duration,
        instrument=Instrument(end_to_end_db=cfg.end_to_end_db),
        normalization=cfg.normalization,
    )

    if cfg.resample_fs is not None:
        ads.sample_rate = cfg.resample_fs
    return ads


def build_spectro_dataset(ads: AudioDataset, cfg: WorkflowConfig) -> SpectroDataset:
    """
    Build the corresponding SpectroDataset of the config AudioDataset.

    Parameters
    ----------
    ads : AudioDataset
        Audio dataset to analyse, typically the cleaned one.
    cfg : WorkflowConfig

    Returns
    -------
    SpectroDataset
        Spectrogram dataset linked to "ads".
    """

    fs = ads.sample_rate
    win_size = cfg.nfft
    hop = int((1 - cfg.overlap) * win_size)

    sft = ShortTimeFFT(
        win=hann(win_size),
        hop=hop,
        fs=fs,
        mfft=win_size,
        scale_to="psd",
    )
    return SpectroDataset.from_audio_dataset(audio_dataset=ads, fft=sft)

def build_noisy_intervals(
    cfg: WorkflowConfig,
    nav_episodes: pd.DataFrame,
    begin: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Gather the time intervals to exclude from the analysis.

    Two sources can contribute, depending on the configuration:

    - **Navigation** ("cfg.nav_csv" is set): everything within "[begin, end]"
      that is not a selected navigation episode, i.e. outside the chosen
      navigation states, above the depth limit, or (at ""episode"" granularity)
      outside the speed criteria.
    - **Pilot noise** ("cfg.noise_history_csv" is set): the intervals during which
      the pilot activity was logged, shifted to account for the reaction time of the
      detector and extended to a minimum duration.

    Parameters
    ----------
    cfg : WorkflowConfig

    nav_episodes : pd.DataFrame
        Navigation episodes computed beforehand (see "run_preprocessing").
        If None, they are recomputed from the navigation file (slower).
    begin, end : pd.Timestamp
        Bounds of the analysed audio, typically "ads.begin" and "ads.end".
        They default to None, but they are required in practice: the navigation
        intervals are computed as a complement within "[begin, end]".

    Returns
    -------
    pd.DataFrame
        Columns ""Beginning timestamps"" and ""End timestamps"". Intervals from
        the two sources are simply concatenated: they may overlap and are not
        sorted. Overlaps are merged later, when the noise is deleted from the audio.
        The DataFrame is empty if neither source is configured.
    """

    parts = []
    if cfg.nav_csv is not None:
        nav = cfg.nav
        parts.append(
            get_nav_noise(
                nav,
                episodes=nav_episodes,
                begin=begin,
                end=end,
                depth_lim=cfg.nav_depth_limit,
                descent=cfg.nav_descent,
                ascent=cfg.nav_ascent,
                pilot_state=cfg.nav_pilot_state,
                speed_criteria=cfg.active_criteria,
                min_duration_s=cfg.min_duration_s,
                granularity=cfg.granularity
            ),
        )
    if cfg.noise_history_csv is not None:
        history = load_noise_history(cfg.noise_history_csv, begin=begin, end=end)
        pilot = get_pilot_noise(history)
        parts.append(
            delay_noise_intervals(
                pilot,
                delay_s=cfg.pilot_delay_s,
                duration_min_s=cfg.pilot_noise_min_duration_s,
            ),
        )
    if not parts:
        return pd.DataFrame(columns=INTERVAL_COLUMNS)
    return pd.concat(parts, axis=0, ignore_index=True)

#%%
######################## CALIBRATION FREQUENTIELLE ########################

def apply_frequency_calibration(
    psd: xr.Dataset,
    hydrophone,
    data_vars: Sequence[str] = ("millidecade_bands",),
    frequency_coord: str = "frequency_bins",
    max_frequency: float | None = 100.0,
) -> xr.Dataset:
    """Add the frequency-dependent calibration increment (in dB) to band PSDs.

    The increment is evaluated at the frequency of each band, as returned by
    "hydrophone.freq_cal_inc". It is a point value, not an average over the band.
    Below about 455 Hz the hybrid millidecade bands are 1 Hz wide (Martin et al.,
    2021, JASA Express Lett. 1(1), 011203), so evaluating the increment at the
    band frequency is a good approximation as long as the calibration curve varies
    little over 1 Hz.

    Parameters
    ----------
    psd : xr.Dataset
        Result of "asa.hybrid_millidecade_bands(db=True, ...)", in dB.
    hydrophone
        pyhydrophone object created with the calibration file. Its sensitivity and
        preamplifier gain must be given separately, so that the increment is
        relative to the constant sensitivity.
    data_vars : Sequence[str]
        Variables of "psd" to correct, such as the band levels or percentiles.
    frequency_coord : str
        Name of the coordinate that holds the band frequencies in Hz.
    max_frequency : float or None
        Frequency (Hz) above which no correction is applied. None corrects the
        whole band.

    Returns
    -------
    xr.Dataset
        A corrected copy; "psd" is not modified. The attribute
        "frequency_calibration" records whether and up to which frequency the
        correction was applied.
    """
    freqs = np.asarray(psd[frequency_coord].to_numpy(), dtype=float)

    increment = np.zeros_like(freqs)
    to_correct = (
        np.ones_like(freqs, dtype=bool) if max_frequency is None else freqs <= max_frequency
    )
    if to_correct.any():
        cal_freqs = hydrophone.freq_cal["frequency"]
        outside = (freqs[to_correct] < cal_freqs.min()) | (freqs[to_correct] > cal_freqs.max())
        if outside.any():
            bad = freqs[to_correct][outside]
            msg = (
                f"{bad.size} bande(s) ({bad.min():g}-{bad.max():g} Hz) hors de la plage du "
                f"fichier de calibration ({cal_freqs.min():g}-{cal_freqs.max():g} Hz) : "
                "freq_cal_inc renverrait 0 sans avertissement."
            )
            raise ValueError(msg)
        increment[to_correct] = np.asarray(
            hydrophone.freq_cal_inc(freqs[to_correct])["inc_value"],
            dtype=float,
        )

    # DataArray indexé par la coordonnée fréquentielle : xarray aligne et diffuse
    # sur les autres dimensions (id, ...), contrairement à un tableau numpy brut.
    increment_da = xr.DataArray(
        increment,
        coords={frequency_coord: psd[frequency_coord]},
        dims=frequency_coord,
    )

    out = psd.copy()
    with xr.set_options(keep_attrs=True):
        for var in data_vars:
            out[var] = psd[var] + increment_da

    out.attrs["frequency_calibration"] = (
        "applied" if max_frequency is None else f"applied up to {max_frequency:g} Hz"
    )
    return out

def plot_spectro(sds: SpectroDataset,
                 cfg: WorkflowConfig,
                 ) -> None:
    """
    Plot the spectrograms of a SpectroDataset, one figure per "SpectroData".
    """
    if sds is None:
        return

    start_idx, stop_idx = cfg.start_plot, cfg.stop_plot
    for i, sd in enumerate(sds.data[start_idx:stop_idx]):
        fig, ax = plt.subplots()
        sd.plot(ax=ax)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlabel("Time (m/%d %H:%M)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M:%S"))
    plt.show()



def export_outputs(
    ads: AudioDataset,
    sds: SpectroDataset | None,
    cfg: WorkflowConfig,
) -> None:
    """Write the outputs enabled in the configuration.

    Each output goes to its own folder, named by "get_output_folder_name".

    Parameters
    ----------
    ads : AudioDataset
        Audio dataset to write.
    sds : SpectroDataset or None
        Spectrogram dataset. If None, the spectral outputs are skipped whatever the
        "cfg" flags are.
    cfg : WorkflowConfig
        Fields used: "audio_export", "audio_subtype", "spectrogram",
        "spectrum" and "welch".
    """
    if cfg.audio_export:
        print(f"{len(ads.data)} data exported on disc")
        ads.write(folder=get_output_folder_name(cfg, 'audio'), subtype=cfg.audio_subtype, link=False)

    if sds is None:
        return

    if cfg.spectrum and cfg.spectrogram:
        print(f"{len(ads.data)} data exported on disc")
        spectrogram_folder = get_output_folder_name(cfg, "spectrogram")
        spectrum_folder = get_output_folder_name(cfg, "spectrum")
        # Sx calculé une seule fois pour les deux sorties
        sds.save_all(
            spectrum_folder=spectrum_folder,
            spectrogram_folder=spectrogram_folder,
        )
    elif cfg.spectrogram:
        print(f"{len(ads.data)} data exported on disc")
        spectrogram_folder = get_output_folder_name(cfg, "spectrogram")
        sds.save_spectrogram(folder=spectrogram_folder)
    elif cfg.spectrum:
        print(f"{len(ads.data)} data exported on disc")
        spectrum_folder = get_output_folder_name(cfg, "spectrum")
        sds.write(folder=spectrum_folder)

    if cfg.welch:
        print(f"{len(ads.data)} data exported on disc")
        welch_folder = get_output_folder_name(cfg, "welch")
        sds.write_welch(folder=welch_folder)

# def run_preprocessing(cfg: WorkflowConfig,
#                       ) -> tuple[AudioDataset, pd.DataFrame]:
#     """Prepare the data shared by all the runs that use the same raw material.
#
#      Build the audio dataset and, if a navigation file is configured, the navigation
#      episodes with their mean speed parameters (STW, pitch, vertical speed and ballast).
#
#      Parameters
#      ----------
#      cfg : WorkflowConfig
#
#      Returns
#      -------
#      ads_preprocessed : AudioDataset
#          Audio dataset, not yet cleaned.
#      nav_episodes : pd.DataFrame or None
#          Navigation episodes with columns "Beginning timestamps",
#          "End timestamps", "NavState", "Average STW", "Average Pitch"
#          , "Average Vz" and "Average Ballast". None if cfg.nav_csv is None.
#
#      Notes
#      -----
#      Run it again only if one of these parameters changes: "begin", "end",
#      "data_duration", "resample_fs", the calibration values behind
#      "end_to_end_db", the navigation file, "nav_depth_limit" or "min_duration_s".
#      """
#
#     preprocessed_folder = get_preprocessed_folder(cfg)
#     preprocessed_folder.mkdir(parents=True, exist_ok=True)
#
#     metadata_path = preprocessed_folder / "metadata.json"
#     ads_json_path = preprocessed_folder / "ads_preprocessed.json"
#     episodes_path = preprocessed_folder / "nav_episodes.csv"
#     metadata = None
#
#     # Creation of the audiodataset
#     if (
#             ads_json_path.exists()
#             and is_audio_dataset_cache_valid(metadata_path, ads_json_path, cfg)
#     ):
#         print("Creating audiodataset from json file...")
#         ads_preprocessed = AudioDataset.from_json(ads_json_path)
#     else:
#         ads_preprocessed = build_audio_dataset(cfg)
#         print(f"Writing audiodataset JSON in folder : {preprocessed_folder}")
#         ads_preprocessed.write_json(folder=preprocessed_folder)
#         metadata = build_preprocessing_metadata(cfg)
#
#     print(f"{len(ads_preprocessed.data)} data de {cfg.data_duration} ; fs = {ads_preprocessed.sample_rate} Hz")
#
#     # Computation or loading of navigation episodes.
#     if cfg.nav_csv is None:
#         nav_episodes = None
#
#     elif (
#             episodes_path.exists()
#             and is_nav_episodes_cache_valid(metadata_path, cfg)
#     ):
#         print("Loading cached navigation episodes...")
#         nav_episodes = load_nav_episodes(episodes_path)
#
#     else:
#         print("Computing navigation episodes...")
#         nav_episodes = get_nav_episodes(
#             cfg.nav,
#             depth_lim=cfg.nav_depth_limit,
#             min_duration_s=cfg.min_duration_s,
#             with_spd_criteria=True,
#         )
#         save_nav_episodes(nav_episodes, episodes_path)
#
#         if metadata is None:
#             if metadata_path.exists():
#                 with metadata_path.open("r", encoding="utf-8") as f:
#                     metadata = json.load(f)
#             else:
#                 metadata = build_preprocessing_metadata(cfg)
#
#         metadata["navigation_episodes"] = build_nav_episodes_metadata(cfg)
#
#     # Update metadata only if a cache was rebuilt.
#     if metadata is not None:
#         write_metadata(metadata, metadata_path)
#
#     return ads_preprocessed, nav_episodes

def run_preprocessing(
    cfg: WorkflowConfig,
) -> tuple[AudioDataset, pd.DataFrame | None]:
    """Prepare the data shared by all runs using the same raw material.

    Build or load the preprocessed audio dataset and, if a navigation
    file is configured, build or load the navigation episodes.

    Parameters
    ----------
    cfg : WorkflowConfig

    Returns
    -------
    ads_preprocessed : AudioDataset
        Audio dataset, not yet cleaned.
    nav_episodes : pd.DataFrame or None
        Navigation episodes with their mean speed parameters.
        None if cfg.nav_csv is None.
    """

    # ------------------------------------------------------------------
    # AudioDataset: search for an existing preprocessing cache.
    # ------------------------------------------------------------------
    preprocessed_root = get_preprocessed_folder(cfg)
    preprocessed_root.mkdir(parents=True, exist_ok=True)

    metadata = build_preprocessing_metadata(cfg)
    cache_folder = find_matching_cache(preprocessed_root, metadata)

    if cache_folder is not None:
        metadata_path = cache_folder / "metadata.json"
        ads_json_path = cache_folder / "ads_preprocessed.json"

        if (
            ads_json_path.exists()
            and is_audio_dataset_cache_valid(
                metadata_path,
                ads_json_path,
                cfg,
            )
        ):
            print("Loading cached AudioDataset...")
            ads_preprocessed = AudioDataset.from_json(ads_json_path)

        else:
            cache_folder = None

    if cache_folder is None:
        cache_id = compute_metadata_hash(metadata)
        cache_folder = get_preprocessed_cache_folder(cfg, cache_id)
        cache_folder.mkdir(parents=True, exist_ok=True)

        print("Building AudioDataset...")
        ads_preprocessed = build_audio_dataset(cfg)

        print(f"Writing AudioDataset JSON in folder: {cache_folder}")
        ads_preprocessed.write_json(folder=cache_folder)

        # Write metadata only when the AudioDataset cache is created.
        write_metadata(metadata, cache_folder / "metadata.json")

    print(
        f"{len(ads_preprocessed.data)} data de {cfg.data_duration} ; "
        f"fs = {ads_preprocessed.sample_rate} Hz"
    )

    # ------------------------------------------------------------------
    # Navigation episodes: independent cache.
    # ------------------------------------------------------------------
    if cfg.nav_csv is None:
        nav_episodes = None

    else:
        nav_root = get_navigation_cache_folder(cfg)
        nav_root.mkdir(parents=True, exist_ok=True)

        nav_metadata = build_nav_episodes_metadata(cfg)
        nav_cache = find_matching_cache(nav_root, nav_metadata)

        if (
            nav_cache is not None
            and (nav_cache / "nav_episodes.csv").exists()
        ):
            print("Loading cached navigation episodes...")
            nav_episodes = load_nav_episodes(
                nav_cache / "nav_episodes.csv"
            )

        else:
            print("Computing navigation episodes...")

            nav_episodes = get_nav_episodes(
                cfg.nav,
                depth_lim=cfg.nav_depth_limit,
                min_duration_s=cfg.min_duration_s,
                with_spd_criteria=True,
            )

            cache_id = compute_metadata_hash(nav_metadata)
            nav_cache = nav_root / cache_id
            nav_cache.mkdir(parents=True, exist_ok=True)

            save_nav_episodes(
                nav_episodes,
                nav_cache / "nav_episodes.csv",
            )

            # Write metadata only when the navigation cache is created.
            write_metadata(
                nav_metadata,
                nav_cache / "metadata.json",
            )

    return ads_preprocessed, nav_episodes



def run_osekit_pipeline(
        cfg: WorkflowConfig,
        ads_preprocessed: AudioDataset,
        nav_episodes: pd.DataFrame | None = None,
        ) -> tuple[AudioDataset, pd.DataFrame]:
    """Run the OSEkit part of the workflow for one configuration.

    Steps:

    1. Deep-copy the preprocessed dataset, so that it can be reused by other runs.
    2. Build the intervals to exclude (navigation and pilot noise).
    3. Clean the dataset: delete the noise, apply the speed criteria at
       "audiodata" granularity, then remove the "AudioData" whose non-excluded
       share is below "cfg.min_populated_ratio".
    4. Keep the "AudioData" selected by "cfg.first" and "cfg.last".
    5. If a spectral analysis is requested, build and plot the spectrograms.
    6. Write the enabled outputs.

    Parameters
    ----------
    cfg : WorkflowConfig
        Configuration of the run.
    ads_preprocessed : AudioDataset
        Dataset returned by "run_preprocessing". It is not modified.
    nav_episodes : pd.DataFrame or None
        Navigation episodes returned by "run_preprocessing".

    Returns
    -------
    ads_work : AudioDataset
        Cleaned dataset. Its data list is empty if no "AudioData" satisfies the
        criteria. In that case a message is printed and nothing is exported.
    df_speed_params : pd.DataFrame
        One row per "AudioData" of the preprocessed dataset (before removal),
        indexed by its begin timestamp, with columns "stw", "pitch", "vz", "ballast"
        and "samples amount" (number of navigation rows used). The rows are NaN
        for the "AudioData" whose speed was not evaluated, which is always the
        case unless speed criteria are active at ""audiodata"" granularity.
    """
    ads_work = copy.deepcopy(ads_preprocessed)

    noisy_intervals = build_noisy_intervals(
        cfg,
        nav_episodes,
        begin=ads_work.begin,
        end=ads_work.end,
    )

    removed_ads, df_speed_params = clean_dataset(
        cfg,
        ads_work,
        noisy_intervals,
        cfg.min_populated_ratio,
    )
    n_after_cleaning = len(ads_work.data) # length of cleaned data
    print(f"{len(removed_ads)} data of {cfg.data_duration}min removed by selection (noise+speed criteria).")
    ads_work.data = ads_work.data[cfg.first:cfg.last]

    # Creation and writing of metadata file
    audiocounts = {
        "input": len(ads_preprocessed.data),
        "after_cleaning": n_after_cleaning,
        "exported": len(ads_work.data) if cfg.audio_export else None,
    }
    metadata = build_cleanaudio_metadata(cfg, audiocounts)
    clean_audio_folder = get_output_folder_name(cfg, "audio")
    clean_audio_folder.mkdir(parents=True, exist_ok=True)
    metadata_path = clean_audio_folder / "metadata.json"
    write_metadata(metadata, metadata_path)

    if not ads_work.data:
        print("No data satisfies the cleaning criteria")
        return ads_work, df_speed_params

    # Creation and plot of spectrodata if asked in config
    sds_work = build_spectro_dataset(ads_work, cfg) if cfg.spectral else None
    plot_spectro(sds=sds_work, cfg=cfg)

    # Export audio only if config asks for it
    export_outputs(ads_work, sds_work, cfg)
    return ads_work, df_speed_params

def run_pypam_psd_analysis(cfg: WorkflowConfig)-> None:
    """Compute hybrid millidecade power spectral densities with PyPAM.

    The audio files written by the OSEkit pipeline are analysed with "pypam.ASA"
    in bins of "cfg.data_duration". The result is the power spectral density
    in hybrid millidecade bands, in dB. If a calibration file is configured, the
    frequency-dependent calibration is applied up to "cfg.freq_calibration_max_hz".
    The result is written as a netCDF file.

    Parameters
    ----------
    cfg : WorkflowConfig

    Raises
    ------
    AssertionError
        If "cfg.audio_export" or "cfg.psd_pypam" is False.
    FileNotFoundError
        If the audio folder ("get_output_folder_name(cfg, "audio")") does not
        exist: run the OSEkit pipeline with "audio_export=True" first.

    Notes
    -----
    - The bands cover "cfg.bandwidth", or "[1, cfg.output_fs / 2]" Hz if None.
    - The datetime coordinate is converted to timezone-naive UTC before writing.
    - The result is saved as "PSD_hmd_<nfft>nfft_<overlap>overlap.nc" in the folder
      "get_output_folder_name(cfg, "psd_pypam")", created if needed. An existing
      file with the same name is overwritten.
    - The sensor name, model and serial number are hard-coded in this function.
    - The correction is applied to the variables "millidecade_bands" and
      "percentiles", which must both be present in the PyPAM result.
    """

    # analysis parameters

    binsize = cfg.data_duration.total_seconds()
    # input folder
    audio_folder = get_output_folder_name(cfg, 'audio')
    output_folder = get_output_folder_name(cfg, "psd_pypam")

    if not audio_folder.exists():
        raise FileNotFoundError(f"Audio folder {audio_folder} not found")
    output_folder.mkdir(parents=True, exist_ok=True)

    # declare the transductor
    hydrophone = pyhy.porpoise.Porpoise(
        name="PORPOISE",
        model="SN 348",
        serial_number=4,
        sensitivity=cfg.sensitivity_db,   # en dB re 1 V/µPa
        preamp_gain=cfg.preamp_gain,
        Vpp=cfg.adc_voltage*2,              # tension crête-à-crête de référence de l'ADC
        string_format="%Y_%m_%d_%H_%M_%S_%f%z",
        calibration_file=cfg.calibration_file,
    )

    # initialize folder analysis
    asa = pypam.ASA(
        hydrophone=hydrophone,
        folder_path=audio_folder,
        extension=".wav",
        include_dirs=False,
        binsize=binsize,
        bin_overlap=cfg.bin_overlap,
        nfft=cfg.nfft,
        fft_overlap=cfg.overlap,
        timezone="UTC",
        channel=0,
        dc_subtract=cfg.dc_subtract,
    )

    # compute hybrid millidecade bands
    psd_hmb = asa.hybrid_millidecade_bands(
        db=True,
        method="density",
        band=cfg.bandwidth if cfg.bandwidth is not None else [1,cfg.output_fs/2],
    )
    if cfg.calibration_file is not None:
        psd_hmb = apply_frequency_calibration(
            psd=psd_hmb,
            data_vars=('millidecade_bands','percentiles'),
            hydrophone=hydrophone,
            max_frequency=cfg.freq_calibration_max_hz,
        )
        print(f"Calibration fréquentielle appliquée jusqu'a {cfg.freq_calibration_max_hz} Hz.")
    else:
        print("Calibration fréquentielle non appliquée (pas de fichier de calibration).")

    psd_hmb = psd_hmb.assign_coords(
        datetime=pd.to_datetime(
            psd_hmb["datetime"].values, utc=True
        ).tz_localize(None)
    )

    # save median
    psd_hmb.to_netcdf(output_folder / f"PSD_hmd_{cfg.nfft}nfft_{cfg.overlap}overlap.nc")
    # save metadata
    metadata = build_psdpypam_metadata(cfg)
    psd_pypam_folder = get_output_folder_name(cfg, "psd_pypam")
    psd_pypam_folder.mkdir(parents=True, exist_ok=True)
    metadata_path = psd_pypam_folder / "metadata.json"
    write_metadata(metadata, metadata_path)
