# glidOSE

`glidOSE` is a Python toolkit helpful to preprocess acoustic recordings collected by
an autonomous underwater SeaExplorer glider, identify and remove noisy time intervals,
select valid navigation episodes, and perform spectral analysis.

It combines two pre-existing toolkits:

- **OSEkit** for audio dataset preparation, cleaning, resampling, and spectral outputs;
- **PyPAM** for frequency-dependant calibration and PSD computation;
- navigation and pilot-activity metadata for selecting useful glider episodes;
- optional analyses relating glider speed parameters to measured noise levels.

## Installation
The package can be installed with [uv](https://docs.astral.sh/uv/). Required dependency forks: This project uses maintained forks of lifewatch-pypam and pyhydrophone. They contain changes required for the analysis that have not yet been incorporated upstream. pyproject.toml pins the required commits, and uv sync installs them automatically.

To download the repository, clone it from git and then create a project .venv with the following instructions:
   ```bash
   git clone https://github.com/fabrielB/glidOSE.git
   cd glidOSE
   uv sync 
   ```

## Main inputs
- Audio recordings (WAV): acoustic data acquired by the glider's hydrophone during a campaign.
- Navigation data (CSV): timestamps, navigation states, depth, pitch, and
  other navigation parameters.
- Pilot noise history (CSV): timestamps of active ballast, angular and linear
  control noisy operations.
- Calibration data (CSV, optional): frequency-dependent hydrophone
  sensitivity correction to apply along with **PyPAM** PSD computation.

## Main outputs
Depending on the configuration, the workflow can generate:
- Cleaned and resampled WAV files.
- Audio and AudioDataset metadata in JSON format.
- Welch power spectral density estimates and spectrum matrices (NPZ).
- Spectrograms (PNG).
- Hybrid millidecade PSD datasets (NetCDF).
- Noise-Speed correlation VS frequency

## PSD analysis
````
src/glidOSE/
├── psd_analysis/
│   ├── config.py                     WorkflowConfig and validation
│   ├── campaign.py                   Campaign and mission path helpers
│   ├── navigation.py                 Navigation episodes and noise intervals
│   ├── cleaning.py                   Audio cleaning and speed filtering
│   ├── pipelines.py                  Preprocessing and analysis pipelines
│   ├── naming.py                     Output and cache folder names
│   ├── metadata.py                   Cache metadata and validation
│   ├── scripts/                      Campaign and test scripts
│   └── old/                          Legacy implementations
└── speed_analysis/
    
 ````
### Preprocessing pipeline
#### run_preprocessing()
Builds or loads the campaign audio dataset and navigation episodes. 
When built for the first time metadata JSON files are computed so that it can be loaded directly in the future.

#### Metadata and preprocessing cache

To speed up the workflow and avoid unnecessary recomputation, preprocessing results are cached on disk. Three files are used to store the results and the information required to validate each cache:

- **`ads_preprocessed.json`**: OSEkit serialization of the preprocessed `AudioDataset`, allowing it to be reloaded without rebuilding it.
- **`metadata.json` (audio preprocessing)**: records the `WorkflowConfig` parameters that affect audio preprocessing. It is used to identify and validate matching `AudioDataset` caches.
- **`metadata.json` (navigation episodes)**: records the parameters that affect navigation episode computation, including the navigation source, depth limit and minimum episode duration. It is used to validate the navigation cache independently of the audio preprocessing settings.

Each cache is stored in a dedicated directory identified by a hash of its metadata. This allows multiple configurations to coexist without overwriting previous results.

The directory structure is organised by campaign year:

```text
data/
└── preprocessed/
    └── 2026/
        ├── <audio_cache_hash>/
        │   ├── ads_preprocessed.json
        │   └── metadata.json
        │
        └── navigation/
            └── <navigation_cache_hash>/
                ├── nav_episodes.csv
                └── metadata.json
```

Audio preprocessing and navigation episode computation are cached independently. Consequently, changing navigation settings does not invalidate the preprocessed audio cache, and changing audio preprocessing settings does not require recomputing navigation episodes.
### Osekit selection pipeline
#### run_osekit_pipline()
* excludes unwanted navigation periods (ascent/descent);
* excludes pilot-noise intervals when configured;
* applies optional glider speed criteria selection (stw, vz, pitch, ballast);
* exports cleaned audio or OSEkit spectral products when asked in config settings.

#### Metadata and osekit cache
as for the audio preprocessing cache there is a json metadata file for each audiodataset export on disc (the json file contains its parent preprocessing metadata file). 
Information such as selection parameters and the amount of audio data after selection
_**todo: solve parent folder name issue in metadata.json of the exported audiodataset**_
#### count pilot noises 
### Pypam psd analysis pipline 
 creates hybrid-millidecade PSDs from exported WAV files.
### output layout
````
<output_dir>/
├── data/
│   ├── preprocessed/
│   │   └── <campaign-year>/<cache-id>/
│   │       ├── ads_preprocessed.json
│   │       └── metadata.json
│   ├── audio/<generated-output-name>/
│   ├── pypam/<generated-output-name>/
│   └── osekit_processed/<generated-output-name>/
└── <campaign-specific scripts may use additional folders>
````

## Speed analysis
````
src/glidOSE/
├── psd_analysis/
└── speed_analysis/
    ├── campaign_settings.py          Campaign-specific settings
    ├── speed_data_tools.py           Speed ranges and cached selections
    ├── speed_data_analysis.py        Histograms and speed statistics
    ├── correlation_analysis.py       PSD/speed correlations
    └── *_old.py                      Legacy experiments
 ````
### speed stats
### noise - speed correlation



### output layout
**_finish completing this part_**

````
<output_dir>/
├── data/
│   ├── preprocessed/
│   ├── correlation_data/
│   │   └── <speed_criteria>/
│   │       └── <campaign-year>/
│   │           ├── band_<number>.<band_limits>Hz_<campaing-year>.csv
│   │           └── correlation_<correlation-criteria>_<speed_criteria>_<campaing-year>.csv


│   ├── speed_data/
│   │   └── <speed_criteria>/
│   │       └── <campaign-year>/
            ...

````
## Data formats

Navigation DataFrame
    Loaded from the navigation CSV file.

    Required columns:
    - Timestamp: pandas.Timestamp, timezone-aware (UTC).
    - NavState: navigation state (e.g. "Going up", "Going down").
    - Depth: depth in m, negative underwater.
    - Pitch: pitch angle in degrees.

    Additional columns required by compute_stw() or vertical_velocity()
    must also be present.

Navigation episodes DataFrame
    One row per valid navigation episode (Going up/down).

    Columns:
    - Beginning timestamps: episode start timestamp.
    - End timestamps: episode end timestamp.
    - NavState: navigation state.
    - Average STW: mean absolute speed through water (cm/s).
    - Average Pitch: mean absolute pitch angle (deg).
    - Average Vz: mean absolute vertical velocity (cm/s).

    Speed-related columns are computed when requested.

Noisy intervals DataFrame
    One row per time interval to exclude from acoustic processing.

    Columns:
    - Beginning timestamps: interval start timestamp.
    - End timestamps: interval end timestamp.

Speed parameters DataFrame
    One row per AudioData segment, indexed by its start timestamp.

    Columns:
    - stw: mean absolute speed through water (cm/s).
    - pitch: mean absolute pitch angle (deg).
    - vz: mean absolute vertical velocity (cm/s).
    - samples amount: number of navigation samples used for the estimates.

## Example (a modifier...)
```bash
>>> cfg = WorkflowConfig(
...     audio_dir=Path("data/audio"),
...     output_dir=Path("results"),
...     nav_csv=Path("data/navigation.csv"),
...     audio_export=True,
...     resample_fs=500,
...     granularity="audiodata",
...     speed_criteria={"stw": (15, 30)},
... )
```

## Glossary
**AudioData:**
    OSEkit object representing an audio segment over a defined time interval.

**Episode:**
    Continuous navigation interval during which the glider remains in
    a valid navigation state (ascending or descending).

**Noisy interval:**
    Time interval excluded from the acoustic analysis because of pilot
    activity or invalid navigation conditions.

**Granularity:**
    Temporal scale at which speed criteria are evaluated:
    either over an entire navigation episode or over individual AudioData
    segments.

**Speed criteria:**
    Minimum and maximum bounds applied to absolute speed-related
    parameters: speed through water (STW), pitch, vertical velocity (Vz) and ballast.

