""" Objectif : créer un script qui se base sur le workflow et qui permet d'analyser les critères de vitesse selon
certains filtres et leur corrélation les uns aux autres.
Notamment faire un plot qui montre pour chaque valeur de filtre (ex: pitch=[14,16]) la valeur moyenne, la médianne et
l'écart-type et les percentiles au choix. Faire un histogramme qui résume ca pour chaque filtre
"""
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
import pandas as pd
mpl.use("TkAgg")
SPD_CRITERIAS = ["stw","vz","pitches"]







### Tracé des histogrammes ###

for p in range(14,24,2):
    fig, axs = plt.subplots(1,2, constrained_layout=True)
    fig.suptitle(f"Pitch [{p}, {p+2}]")
    data = pd.read_csv(r"..\..\audio\speed_data_pitch[{}, {}].csv".format(p, p + 2))
    for i,spd_criteria in enumerate(SPD_CRITERIAS[:2]):
        axs[i].hist(data[spd_criteria], 40, density=True)
        axs[i].set_xlabel(spd_criteria+" [cm/s]")
plt.show()