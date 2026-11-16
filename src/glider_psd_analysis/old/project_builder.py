#%%
from pathlib import Path
from osekit import setup_logging
from osekit.core.instrument import Instrument
from osekit.public.project import Project
import numpy as np
import osekit.config as config

config.resample_quality_settings["downsample"] = "MQ"
config.resample_quality_settings["upsample"] = "HQ"


setup_logging()


sensi_db = -174.7 # Valeur de sensibilité renseignée dans Trac (sensi + gain preamp) en dB re 1V/uPa ;
s_REF = 1e6  # référence 1V/uPa en V/Pa
P_REF = 1e-6 # reference 1uPa en Pa

audio_files = list(
    Path(
        r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\ACOUSTIQUE\Data").rglob(
        "*.wav"),
)

### Build project with end_to_end_db value
adc = 2.5  # tension de l'ADC en V (prise comme coeff de pleine echelle)
end_to_end_db = 20 * np.log10(adc) - sensi_db
project_folder = Path(r".\audio")

if (json:=(project_folder/'project.json')).exists():
    project = Project.from_json(json)
else:
    project = Project(
        folder=project_folder,
        strptime_format="%y%m%d_%H%M%S",
        timezone="UTC",
        instrument=Instrument(end_to_end_db=end_to_end_db),
    )
    project.build_from_files(audio_files)

#%%
from osekit.public.transform import Transform, OutputType
from osekit.utils.audio import Normalization
import pandas as pd

start_campaign = pd.Timestamp('2026-02-10 06:10:00', tz='UTC')
end_campaign = pd.Timestamp('2026-02-18 23:00:00', tz='UTC')

# fs = 500
fs = 96e3
reshape_audio = Transform(
    output_type = OutputType.AUDIO,
    begin=start_campaign,
    end=end_campaign,
    data_duration=pd.Timedelta(1,unit='min'),
    normalization=Normalization.DC_REJECT,
    name="resampled_1min_audio",
)

project.run(transform=reshape_audio)

