
from pathlib import Path
import pandas as pd


def get_config_dir(df_campaign: pd.DataFrame, year: str):
    """
    Returns all the useful paths to run a config (WorkflowConfig)

    Parameters
    ----------
    df_campaign : pd.DataFrame
        summarizing campaigns basic information
    year : str
        year of the campaign of interest
    """
    campaign_ = df_campaign.loc[df_campaign["year"] == year]

    mission_num = campaign_["mission_number"].iloc[0]
    MISSION_NAME = f"MISSION_{mission_num}_OHAGEODAMS_{year}"
    MISSION_DIR_ = Path(
        r"L:\acoustock\DATASETS\GLIDER\DATA") / MISSION_NAME
    AUDIO_PATH_ = Path("APRES_MISSION/SCIENCE/AUDIO")
    NAV_PATH_ = Path(f"APRES_MISSION/NAV/nav.csv")
    return MISSION_DIR_, AUDIO_PATH_, NAV_PATH_

def read_campaign_info(csv_path: Path, year: str)-> dict:
    """
    Gets all the basic information of a campaign from the csv campaign information file and returns it as a dictionary.
    If non-existent the csv file is created.

    Parameters
    ----------
    csv_path : Path
        Path to the campaign info CSV file
    """
    if not csv_path.exists():
        print("Creating campaign info csv file in folder from default information (might be obsolete)")
        dico_campaign = dict(
            year=('2024','2025','2026'),
            mission_number=(58,60,62),
            begin_cpg=(pd.Timestamp("2024-02-24 10:00:00", tz="UTC"),pd.Timestamp("2025-01-19 00:10:00", tz="UTC"),pd.Timestamp("2026-02-10 06:10:00", tz="UTC")),
            end_cpg=(pd.Timestamp("2024-03-01 05:10:00", tz="UTC"),pd.Timestamp("2025-01-28 20:10:00", tz="UTC"),pd.Timestamp("2026-02-18 23:00:00", tz="UTC")),
        )
        csv_path.parent.absolute().mkdir(parents=True, exist_ok=True)
        df_campaign = pd.DataFrame(dico_campaign)
        df_campaign.to_csv(csv_path, index=False)
    else:
        print("Reading campaign infos from info_campaigns.csv file in folder")
        df_campaign = pd.read_csv(csv_path, dtype={"year": str})
        df_campaign["begin_cpg"] = pd.to_datetime(df_campaign["begin_cpg"], utc=True)
        df_campaign["end_cpg"] = pd.to_datetime(df_campaign["end_cpg"], utc=True)
    campaign = df_campaign.loc[df_campaign["year"] == year]

    return dict(mission_dir=get_config_dir(df_campaign, year)[0],
                audio_path=get_config_dir(df_campaign, year)[1],
                nav_path=get_config_dir(df_campaign, year)[2],
                campaign_ = df_campaign.loc[df_campaign["year"] == year],
                begin_cpg=campaign["begin_cpg"].iloc[0],
                end_cpg=campaign["end_cpg"].iloc[0])

