#%%
from pathlib import Path
from osekit import setup_logging
from osekit.core.instrument import Instrument
from osekit.public.project import Project
import numpy as np

setup_logging()


sensi_db = -174.7 # Valeur de sensibilité renseignée dans Trac (sensi + gain preamp) en dB re 1V/uPa ;
s_REF = 1e6  # référence 1V/uPa en V/Pa
P_REF = 1e-6 # reference 1uPa en Pa

### Build project with sensitivity and peak voltage

sensi_V_Pa = s_REF * 10 ** (sensi_db / 20)
adc = 2.5  # tension de l'ADC en V (prise comme coeff de pleine echelle)

project_folder = Path(r".\audio_sensi_adc")
project_test_sensi = Project(
    folder=project_folder,
    strptime_format="%y%m%d_%H%M%S",
    instrument=Instrument(sensitivity=sensi_V_Pa, peak_voltage=adc),
)
audio_files_test = list(
    Path(
        r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\ACOUSTIQUE\Data\20260210_202623_853").rglob(
        "*.wav"),
)

project_test_sensi.build_from_files(
    files=audio_files_test,
    move_files=False,
)

### Build project with end_to_end_db value
## if raw digital data is between -1 & 1
adc = 2.5  # tension de l'ADC en V (prise comme coeff de pleine echelle)
end_to_end_db = 20 * np.log10(adc) - sensi_db

## else
# n_bit = 24      # nombre de bit surlesquels sont codées les valeurs numériques du wav
# end_to_end_db = 20 * np.log10(adc/(2**(n_bit-1)-1)) - sensi_db

project_folder2 = Path(r".\audio_end_to_end_db")
project_test_end2end_db = Project(
    folder=project_folder2,
    strptime_format="%y%m%d_%H%M%S",
    instrument=Instrument(end_to_end_db=end_to_end_db),
)


project_test_end2end_db.build_from_files(
    files=audio_files_test,
    move_files=False,
)


