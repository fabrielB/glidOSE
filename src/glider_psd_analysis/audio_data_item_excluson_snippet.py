from pathlib import Path

from pandas import Timedelta

from osekit.core.audio_data import AudioData
from osekit.core.audio_file import AudioFile
from osekit.core.audio_item import AudioItem
from osekit.core.event import Event

af = AudioFile(
    path=Path(
        r"C:\Users\berthoga\Documents\Datasets\cool_dataset\7181.230205174906.wav"
    ),
    strptime_format="%y%m%d%H%M%S",
)

ad = AudioData.from_files(
    files=[af],
    begin=af.begin,
    end=af.begin + Timedelta(seconds=10),
    sample_rate=100,
)

exclusion = Event(
    begin=ad.begin + Timedelta(seconds=1),
    end=ad.begin + Timedelta(seconds=2),
)

# We'll create a new items list that includes the exclusion (which is just an Item linked to no file)
items = []

# Audio before exclusion
if ad.begin < exclusion.begin:
    items.extend(
        AudioData.items_from_files(
            files=ad.files,
            begin=ad.begin,
            end=exclusion.begin,
        )
    )

# Exclusion : using max/min in case of overflowing exclusion
items.append(
    AudioItem(
        file=None,
        begin=max(ad.begin, exclusion.begin),
        end=min(ad.end, exclusion.end),
    ),
)

# Audio after exclusion
if ad.end > exclusion.end:
    items.extend(
        AudioData.items_from_files(
            files=ad.files,
            begin=exclusion.end,
            end=ad.end,
        )
    )

# Replace the AudioData items with the updated items:
ad.items = items

# Check that all values with indexes [100,200[ are set to 0 (cause we excluded between [1s,2s[ with a sr of 100 Hz:
assert sum(1 for v in ad.get_value() if v == 0) == 100
assert all(i == 0 for i in ad.get_value()[100:200])