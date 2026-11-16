from pathlib import Path

from pandas import Timedelta, read_csv
import numpy as np
from disclose.utils.visualisation import timeline
from disclose.utils.glider import load_glider_nav, plot_detections_with_nav_data
import matplotlib as mpl
import matplotlib.pyplot as plt

######## Functions ###########
def load_nav_to_csv(input_directory, begin_yo=0,end_yo=None,yr=''):
    """Cette fonction complete la fonction load_glider_nav() de Disclose et permet de selectionner les yo d'intérêts"""
    nav = load_glider_nav(input_directory)
    if end_yo is None:
        nav = nav[(nav["yo"] >= begin_yo)]  # keeping only relevant yo
    else:
        nav = nav[(nav["yo"] >= begin_yo) & (nav["yo"] <= end_yo)]  # keeping only relevant yo
    nav.to_csv(input_directory / f"nav{yr}.csv")  # export to csv
    return nav

def sorting(df,weak=True,merge_pm=True, verified=True):
    df["annotator"] = ["ENSTA"] * len(df)
    df_false = None
    # merge Pcalls et Mcalls
    if merge_pm:
        mask_mcall = df['label'] == 'M-call'
        df.loc[mask_mcall, 'label'] = 'P-calls'
    # retirer les annotation de type box et les duplicata
    if weak:
        df = df[df["is_box"]==0].drop_duplicates(subset=["label", "start_datetime"])
    # retirer les Falses après vérification de maelle
    if verified:
        df_false = df[df["mtorte"]==False]
        df = df[df["mtorte"] != False]
    return df,df_false

if __name__ == "__main__":
    ## Load nav
    # input_dir26 = Path(r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\NAV") # nav 2026
    # input_dir25 = Path(r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_60_OHAGEODAMS_2025\APRES_MISSION\NAV")  # nav 2025
    input_dir24 = Path(r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_58_OHAGEODAMS_2024\APRES_MISSION\NAV")  # nav 2024

    # nav26_load = load_nav_to_csv(input_dir26,begin_yo=6,end_yo=69,yr='26')
    # nav25_load = load_nav_to_csv(input_dir25,yr='25')
    nav24_load = load_nav_to_csv(input_dir24,yr='24')

    
    ## load results
    # result_file_26 = r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\PROCESSED\APLOSE\OHAGEODAMS_2026BF_results.csv"
    # result_file_25 = r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_60_OHAGEODAMS_2025\ANALYSES\APLOSE\OHAGEODAMS_2025_BF_results.csv"
    result_file_24 = r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_58_OHAGEODAMS_2024\ANALYSES\APLOSE\BF\GLIDER_OHAGEODAMS_BF_results.csv"

    # df_BF_26 = read_csv(
    #     Path(result_file_26),
    #     parse_dates=['start_datetime', 'end_datetime']
    # ).dropna(subset=['annotation']).reset_index(drop=True)
    # df_BF_25 = read_csv(
    #     Path(result_file_25),
    #     parse_dates=['start_datetime', 'end_datetime']
    # ).dropna(subset=['annotation']).reset_index(drop=True)
    df_BF_24 = read_csv(
        Path(result_file_24),
        parse_dates=['start_datetime', 'end_datetime']
    ).dropna(subset=['annotation']).reset_index(drop=True)

    # df = concat([df_BF]).sort_values('start_datetime')
    # df_26 = df_BF_26.sort_values('start_datetime')
    # df_26 = df_26.rename(columns={"annotation": "label"})
    # df_25 = df_BF_25.sort_values('start_datetime')
    # df_25 = df_25.rename(columns={"annotation": "label"})
    df_24 = df_BF_24.sort_values('start_datetime')
    df_24 = df_24.rename(columns={"annotation": "label"})

    ## Sorting des data et load
    
    # df_sort26_load,_ = sorting(df_26,verified=False)
    # df_sort25_load,df_false25 = sorting(df_25)
    df_sort24_load,_ = sorting(df_24,verified=False)

    # df_sort26_load.to_csv(r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\PROCESSED\APLOSE\2026BF_sortedresults.csv")
    # df_sort25_load.to_csv(r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_60_OHAGEODAMS_2025\ANALYSES\APLOSE\2025BF_sortedresults.csv")
    df_sort24_load.to_csv(r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_58_OHAGEODAMS_2024\ANALYSES\APLOSE\BF\2024BF_sortedresults.csv")

    # df_false25.to_csv(r"L:\acoustock\DATASETS\GLIDER\DATA\MISSION_60_OHAGEODAMS_2025\ANALYSES\APLOSE\2025BF_falseresults.csv")
