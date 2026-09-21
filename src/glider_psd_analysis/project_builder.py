from pathlib import Path
from osekit import setup_logging
from osekit.core.instrument import Instrument
from osekit.public.project import Project
import numpy as np

setup_logging()

### Sensibilité de l'hydrophone (A VERIFIER)
sensi_trac_value = 174.7 # Valeur de sensibilité renseignée dans Trac en dB re 1V/muPa;
adc = 2.5 # tension de l'ADC en V
end_to_end_db = sensi_trac_value + 20*np.log10(adc)

### project build
project_folder = Path(r".\audio")
project = Project(
        folder=project_folder,
        strptime_format="%y%m%d_%H%M%S",
        instrument=Instrument(end_to_end_db=end_to_end_db),
        )
audio_files = list(
    Path(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\ACOUSTIQUE\Data").rglob("*.wav"),
        )

project.build_from_files(
    files=audio_files,
    move_files=False,
    )

