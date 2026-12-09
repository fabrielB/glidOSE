from pathlib import Path

from gpxpy.utils import to_number
from pandas import Timestamp ,Timedelta, read_csv, concat, DataFrame, merge_asof, to_datetime, to_timedelta
import numpy as np
# from setuptools.namespaces import flatten
import pandas as pd
from disclose.utils.visualisation import timeline
from disclose.utils.glider import load_glider_nav, plot_detections_with_nav_data
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.use('TkAgg')
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 9,
})


def vertical_velocity(nav):
    t0 = nav['Timestamp'].iloc[0]
    t_ = (nav['Timestamp'] - t0).dt.total_seconds()
    z_ = nav['Depth']  # en m
    vertical_v = (np.gradient(z_, t_) * 1e2)  # cm/s
    return vertical_v, z_, t_

def compute_stw(nav):
    return np.abs(vertical_velocity(nav)[0])/np.sin(nav['Pitch']*np.pi/180)

if __name__ == "__main__":
    #%% To reload the projet
    ## get annotation dataframe of 2026 campagne
    input_dir26 = Path(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\APRES_MISSION\NAV") # nav 2026
    df_sort26 = read_csv(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_62_OHAGEODAMS_2026\PROCESSED\APLOSE\2026BF_sortedresults.csv",
                         parse_dates=['start_datetime', 'end_datetime']
                         )

    ## get nav dataframe of 2026 campagne
    nav26 = read_csv(input_dir26 / "nav26.csv",
                     parse_dates=['Timestamp'])
    ## get command log's dataframe of 2026 campagne

    command_log26 = read_csv(
        input_dir26 / "SEA034_M062.console.csv",
        sep=';'
    )
    # merge date and time columns into one Timestamp columns for data analysis
    command_log26['Timestamp'] = to_datetime(
        command_log26['Date'] + ' ' + command_log26['Time'],
        format='%d/%m/%Y %H:%M:%S'
    )
    command_log26 = command_log26.drop(columns=['Date', 'Time'])

    ## get annotation dataframe of 2025 campagne
    input_dir25 = Path(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_60_OHAGEODAMS_2025\APRES_MISSION\NAV")  # nav 2025
    df_sort25 = read_csv(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_60_OHAGEODAMS_2025\ANALYSES\APLOSE\2025BF_sortedresults.csv",
                         parse_dates=['start_datetime', 'end_datetime']
                         )
    df_false25 = read_csv(r"L:\acoustock\Bioacoustique\DATASETS\GLIDER\DATA\MISSION_60_OHAGEODAMS_2025\ANALYSES\APLOSE\2025BF_falseresults.csv",
                         parse_dates=['start_datetime', 'end_datetime']
                         )
    nav25 = read_csv(input_dir25 / "nav25.csv",
                     parse_dates=['Timestamp'])
    ## get command log's dataframe of 2026 campagne

    command_log25 = read_csv(
        input_dir25 / "SEA034_M060.console.csv",
        sep=';'
    )
    # merge date and time columns into one Timestamp columns for data analysis
    command_log25['Timestamp'] = to_datetime(
        command_log25['Date'] + ' ' + command_log25['Time'],
        format='%d/%m/%Y %H:%M:%S'
    )
    command_log25 = command_log25.drop(columns=['Date', 'Time'])

    #%% Timeline


    # fig, ax = plt.subplots(1, 1)
    # timeline(df_sort26, ax=ax)
    # ax.set_title('Results 2026')
    # plt.xticks(rotation=10, ha="right")
    # plt.tight_layout()
    # plt.show()

    fig2, ax = plt.subplots(1, 1)
    # timeline(df_false25, ax=ax)
    # for i, scatter in enumerate(ax.collections):
    #     offsets = scatter.get_offsets()
    #     x = offsets[:, 0]
    #     y = offsets[:, 1]
    #     plt.plot(x, y, '*')
    timeline(df_sort25, ax=ax)
    ax.set_title('Results 2025')
    plt.tight_layout()
    # plt.show()

    #%% plot detection with nav data

    # all labels along depth
    plot_detections_with_nav_data(
        df=df_sort25,
        nav=nav25,
        criterion='Depth',
        ticks=Timedelta('1D')
    )
    # plt.show()

    # # all labels along temperature
    # plot_detections_with_nav_data(
    #     df=df_sort26,
    #     nav=nav26,
    #     criterion='Temperature',
    #     ticks=Timedelta('1D')
    # )
    # plt.show()


    #%%ajout du profil du relief sous-marin
    import rasterio
    def get_elevation(coords, elevation_file):
        """
        coords : liste de tuples (lon, lat)
        elevation_file : chemin vers le fichier .tif
        """
        with rasterio.open(elevation_file) as src:
            vals = src.sample(coords)
            profile = [val[0] for val in vals]
        return np.array(profile)

    elevation_f = r'U:\STAGE_GLIDER\ANALYSE\data\depth_grid.tif'  # GEBCO Compilation Group (2026) GEBCO 2026 Grid (doi: 10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa)
    coords_depth = zip(nav26['Lon'], nav26['Lat'])
    coords_depth25 = zip(nav25['Lon'], nav25['Lat'])

    profondeurs_fond = get_elevation(coords_depth, elevation_f)
    profondeurs_fond25 = get_elevation(coords_depth25, elevation_f)

    # one label
    plot_detections_with_nav_data(
        df=df_sort25[df_sort25['label'] == "Australian pygmy blue whale song"],
        nav=nav25,
        criterion='Depth',
        ticks=Timedelta('1D')
    )
    plt.plot(nav25['Timestamp'], profondeurs_fond25, '--k',label='fond marin')
    plt.fill_between(nav25['Timestamp'], profondeurs_fond25.min(), profondeurs_fond25, color='red', alpha=0.2)
    plt.ylim(-2000, 50)
    plt.legend()
    # plt.show()

    # plot_detections_with_nav_data(
    #     df=df_sort26[df_sort26['label'] == "Australian pygmy blue whale song"],
    #     nav=nav26,
    #     criterion='Depth',
    #     ticks=Timedelta('1D')
    # )
    # plt.plot(nav26['Timestamp'], profondeurs_fond, '--k',label='fond marin')
    # plt.fill_between(nav26['Timestamp'], profondeurs_fond.min(), profondeurs_fond, color='red', alpha=0.2)
    # plt.ylim(profondeurs_fond.min(), 50)
    # plt.legend()
    # plt.show()
    # #

    #%%Minutes positives en fonction de la profondeur

    def detection_with_depth(
        df: DataFrame,
        nav: DataFrame,
        min_depth: float = 0.,
        max_depth: float = 1000.,
        depth_resolution: float = 100.,
        wave_depth: float = 3,
    ):
        """ Calcul la proportion de 10-minutes positives en fonction de la profondeur.
        Parameters
        ----------
        df: DataFrame
            APLOSE formatted detection file
        nav: DataFrame
            Navigation data comprising criteria (latitude, longitude, depth...)
            and associated datetimes
        min_depth : float
            Minimum depth of investigation
        max_depth : float
            Maximum depth of investigation
        depth_resolution : float
            Depth resolution of investigation
        wave_depth : float
            Wave depth to add for uncertainty if call is detected at the surface
        """
        labels = df["label"].unique()
        depth_interval = np.arange(min_depth, max_depth, depth_resolution)

        # bornes des tranches ; la première absorbe l'incertitude de surface (wave_depth)
        bin_edges = np.append(depth_interval, max_depth)
        if bin_edges[0] == 0:
            bin_edges[0] = -wave_depth

        glider_timestamps_numeric = [int(ts.timestamp()) for ts in nav["Timestamp"]]
        depth_positive = DataFrame({'Depth': depth_interval})

        for lbl in labels:

            df_1label = df[df["label"] == lbl]
            detections_timestamps_numeric = [
                int(ts.timestamp()) for ts in df_1label["start_datetime"]
            ]
            matching_depths = np.interp(
                detections_timestamps_numeric,
                glider_timestamps_numeric,
                nav['Depth'].astype("float"),
            )
            counts, _, _ = plt.hist(-matching_depths, bins=bin_edges)
            plt.close()  # on ne veut pas afficher un histogramme par label ici
            depth_positive[lbl] = counts

        return depth_positive

    depth_res = 250 # résolution de la profondeur en m (évaluation de la détection par tranche de xx mètres)
    # depth_positive = detection_with_depth(df_sort26,nav26, depth_resolution=depth_res, min_depth=0., max_depth=1000.)
    depth_positive = detection_with_depth(df_sort25,nav25, depth_resolution=depth_res, min_depth=0., max_depth=1000.)



    fig, ax = plt.subplots(layout='constrained')

    res = ax.grouped_bar(depth_positive.iloc[:,1:], tick_labels=depth_positive['Depth'], group_spacing=0.5)
    for container in res.bar_containers:
        ax.bar_label(container, padding=3)

    # Add some text for labels, title, etc.
    ax.set_ylabel('positive 10-min')
    ax.set_xlabel('Depth')
    ax.legend()
    # plt.show()

    fig, axs = plt.subplots(4,2,layout='constrained')
    axs = axs.flatten()
    for i in range(7):
        axs[i].bar(depth_positive['Depth'], height=depth_positive.iloc[:,i+1], width=depth_res)
        axs[i].set_title(f'{depth_positive.columns[i+1]}')
    fig.supxlabel('Depth [m]')
    fig.supylabel('positive 10-min')
    # plt.show()

    #%% Calcul proportion min positive montée vs descente

    def detection_navstate(
        df: pd.DataFrame,
        nav: pd.DataFrame,
    ):
        """ Calcul la proportion de 10-minutes positives en fonction de la profondeur.
        Parameters
        ----------
        df: DataFrame
            APLOSE formatted detection file
        nav: DataFrame
            Navigation data comprising criteria (latitude, longitude, depth...)
            and associated datetimes
        """
        labels = df["label"].unique()
        # labels = ["Dcall", 'Australian pygmy blue whale song', 'P-calls']
        fig, axs = plt.subplots(2,4,layout='constrained')
        axs = axs.flatten()
        for i,lbl in enumerate(labels):
            df_1label = df[df["label"] == lbl]
            matching_navstate = merge_asof(df_1label[["start_datetime"]],
                                           nav[["Timestamp", 'NavState']],
                                           left_on='start_datetime',
                                           right_on='Timestamp',
                                           direction='nearest',
                                           )
            detected_up = matching_navstate[matching_navstate['NavState'].str.contains('up')]
            detected_down = matching_navstate[matching_navstate['NavState'].str.contains('down')]
            sizes = np.array([detected_up.shape[0],detected_down.shape[0]])
            axs[i].pie(sizes, labels=("ascent","descent"), autopct='%1.1f%%')
            axs[i].set_title(lbl)
        return matching_navstate

    # detected_with_navstate = detection_navstate(df_sort26,nav26)
    detected_with_navstate = detection_navstate(df_sort25,nav25)

    # plt.show()

    #%% Détection du mode manuel ou asservi du glider
    def get_pilot_state(command_log):
        """
        Access the pilot state of each yo based on the command log
        Parameters
        ----------
        command_log: DataFrame

        Returns
        -------
        pilot_state: DataFrame
            DataFrame containing the pilot state of each yo
        """
        dive_info = (command_log[(command_log['Message'].str.contains("$SEANAV", regex=False))
                                   & (command_log['Cycle']>5)]).drop_duplicates(subset='Cycle',keep='last')
        dive_info['Pilot_state'] = dive_info['Message'].apply(
            lambda msg: 'Auto all' if all(abs(float(x)) >= 1000 for x in msg.split(',')[3:7])
        else 'Manual all' if all(abs(float(x)) <= 1000 for x in msg.split(',')[3:7])
        else 'Pitch auto' if any(abs(float(x)) >= 1000 for x in msg.split(',')[3:5])
        else 'Ballast auto' if any(abs(float(x)) >= 1000 for x in msg.split(',')[5:7]) else None
        )
        return dive_info[['Cycle','Pilot_state']]

    def pilot_state2nav(yo,pilot_state):
        """ Short function used to add the pilot state to the nav DataFrame
        Parameters
        ----------
        yo: float
        pilot_state: DataFrame
        """
        arr = pilot_state.loc[pilot_state['Cycle']==yo, 'Pilot_state'].values
        if len(arr) == 0:
            return 'None'
        else:
            return str(arr[0])

    pilot_state26 = get_pilot_state(command_log26)
    nav26['Pilot_state'] = nav26['yo'].apply(lambda yo: pilot_state2nav(yo, pilot_state26))

    #
    #%% Tracé GPS sans les sauts de recallage
    import cartopy.crs as ccrs
    import cartopy.io.shapereader as shpreader
    from cartopy.feature import ShapelyFeature
    from geodistpy import geodist


    # Selection des lignes transmitting
    def get_transmitting(nav) :
        nav = nav.copy()
        # compare 2 consecutive index to detect state shifts to 'Transmitting'
        shift_mask = ((nav['NavState'] != nav['NavState'].shift())
                      & ((nav['NavState']=='Transmitting') | (nav['NavState'].shift()=='Transmitting')))
        nav['episode_id'] = shift_mask.cumsum()
        nav_transmitting = nav[(nav['episode_id'] % 2 == 1)] # Selection des indices correspondant à des épisodes de 'Transmitting'
        first_pos = nav_transmitting.groupby('episode_id').first()[['Timestamp','Lat', 'Lon']]
        last_pos = nav_transmitting.groupby('episode_id').last()[['Timestamp','Lat', 'Lon']]
        trace_gps = (
            concat([first_pos, last_pos])
            .sort_index()
            .reset_index()
            .drop_duplicates(subset=['episode_id', 'Lat', 'Lon'])
            .set_index('episode_id')
        )
        return trace_gps, nav_transmitting
    nav_trace26, nav_transmitting26 = get_transmitting(nav25)
    nav_complete_trace26 = nav25.loc[:,['Lat','Lon']]
    # shift_mask = nav26['NavState'] != nav26['NavState'].shift()
    # nav26_shifts = nav26[shift_mask]
    # nav_trace26 = nav26_shifts.loc[nav26['NavState']=='Transmitting',['Lat','Lon']].drop_duplicates(subset=['Lat','Lon'])
    # nav_trace26.to_csv('trace_gps_surface.csv')

    ## Ajout du fond de carte
    # 1. Lire le shapefile (les .shx, .dbf, .prj, .cpg doivent être dans le même dossier)
    reader = shpreader.Reader(r"L:\acoustock\Bioacoustique\DATASETS\OHAGEODAMS\carto\layers\bathy_contours.shp")
    geometries = list(reader.geometries())
    projection = ccrs.PlateCarree()
    shapefile_crs = ccrs.UTM(zone=37, southern_hemisphere=True)

    # 2. Envelopper les géométries dans un ShapelyFeature
    shape_feature = ShapelyFeature(
        geometries,
        shapefile_crs,
        facecolor="none",   # "none" si tu veux juste les contours, sinon une couleur
        edgecolor="black",
        linewidth=0.3
    )

    ## Création de la figure
    lon_min, lon_max, lat_min, lat_max = 77, 78.5,-38, -37
    # lon_min, lon_max, lat_min, lat_max = 75, 80,-40, -35

    fig, ax = plt.subplots(subplot_kw={"projection": projection},
                           figsize=(10,5)
                           )
    ax.add_feature(shape_feature)
    ax.plot(
        nav_complete_trace26["Lon"],
        nav_complete_trace26["Lat"],
        c="red",
        alpha=0.5,
        transform=projection,
        label='estimation+gps'
    )
    ax.scatter(
        nav_trace26["Lon"],
        nav_trace26["Lat"],
        s=10,
        c="black",
        marker="o",
        transform=projection,
    )

    ax.plot(
        nav_trace26["Lon"],
        nav_trace26["Lat"],
        '--',
        c="black",
        transform=projection,
        label='gps only'
    )
    ax.set_extent([lon_min,lon_max,lat_min,lat_max], crs=projection)
    ax.coastlines(resolution='50m')
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.legend()
    # plt.show()

    #%% Calcul et plot de la distance entre chaques yo
    import matplotlib.dates as mdates
    coords_gps = nav_trace26[['Lat', 'Lon']].to_numpy()
    dist_pts_gps =  geodist(coords_gps[0:-1,:],coords_gps[1:,:], metric='meter')
    surface_yo_number = nav_transmitting26['yo'].drop_duplicates()

    fig, [ax1,ax2] = plt.subplots(2,1, figsize=(10,4), constrained_layout=True)
    ax1.scatter(surface_yo_number[1:],dist_pts_gps[1::2],color='r',marker='*')
    ax1.set_ylabel('Distance (m)')
    ax1.set_xlabel('n° de yo')
    ax1.axvspan(17.5,18.5, color='grey', alpha=0.3)
    ax1.axvspan(47.5,48.5, color='grey', alpha=0.3)
    ax1.axvspan(49.5,50.5, color='grey', alpha=0.3)
    ax1.axvspan(51.5,52.5, color='grey', alpha=0.3)
    ax1.axvspan(54.5,55.5, color='grey', alpha=0.3)
    ax1.axvspan(56.5,57.5, color='grey', alpha=0.3, label="no surfacing")
    ax1.grid()
    ax1.legend()
    ax1.set_title('Distance entre chaque surfacing')
    # ax2.scatter(surface_yo_number,dist_pts_gps[::2],color='k',marker='*')
    ax2.scatter(nav_trace26['Timestamp'].iloc[::2],dist_pts_gps[::2],color='k',marker='*')
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d-%H:%M'))
    ax2.set_ylabel('Dérive (m)')
    ax2.set_xlabel('n° de yo')
    ax2.set_xlabel('Time %d-%H:%M')
    # ax2.axvspan(17.5,18.5, color='grey', alpha=0.3)
    # ax2.axvspan(47.5,48.5, color='grey', alpha=0.3)
    # ax2.axvspan(49.5,50.5, color='grey', alpha=0.3)
    # ax2.axvspan(51.5,52.5, color='grey', alpha=0.3)
    # ax2.axvspan(54.5,55.5, color='grey', alpha=0.3)
    # ax2.axvspan(56.5,57.5, color='grey', alpha=0.3, label="no surfacing")
    ax2.grid()
    ax2.legend()
    ax2.set_title('Dérive en surface')
    # plt.show()
    #%% Calcul/analyse de la vitesse

    from geodistpy import geodist

    def get_cauchy_like_nav(nav: DataFrame,
                            time_win: float=10.,
                            ) :
        """
        Get nav data that ressembles the Data analysed in Cauchy 2026 article.
        Meaning 10 min recordings every hour.

        Parameters
        ----------
        nav : DataFrame
            Navigation data comprising criteria (latitude, longitude, depth...)
            and associated datetimes
        time_win : float=10 min
            Duration of selected time window for every hour

        Returns
        -------
        DataFrame
            Navigation data selected within the specified time windows.
        """

        if not (0 < time_win < 60):
            raise ValueError('time_win must be between 0 and 60 minutes')

        start_time = nav['Timestamp'].iloc[0]
        elapsed_time = (nav['Timestamp'] - start_time).dt.total_seconds()   # elapsed time since start time for each sample
        mask = (elapsed_time%3600 <= time_win*60+10)

        return nav[mask]
    ## calcul vitesse verticale
    ### selection de l'intervalle d'intérêt

    nav_intervall = nav25[(nav25["yo"] >= 6)] # selection des yo d'intérêts
    # nav_intervall = nav26[(nav26["yo"] >= 27) & (nav26["yo"] <= 47)] # selection des yo d'intérêts
    # nav_intervall = nav_intervall[nav_intervall['Depth']<-150] # discard value close to surface
    nav_cauchy_like = get_cauchy_like_nav(nav_intervall)
    ### time, depth and velocity vectors
    def vertical_velocity(nav):
        t0 = nav['Timestamp'].iloc[0]
        t_ = (nav['Timestamp']-t0).dt.total_seconds()
        z_ = nav['Depth']  # en m
        vertical_v = (np.gradient(z_,t_)*1e2)  # cm/s
        return vertical_v, z_, t_
    vertical_speed, z, time = vertical_velocity(nav_intervall)
    vertical_speed_cauchy, z_cauchy, t_cauchy = vertical_velocity(nav_cauchy_like)

    ## calcul de la vitesse horizontale (depuis data gps)
    ### Define a list of coordinates
    coords = nav_intervall[['Lat', 'Lon']].to_numpy()
    ### Calculate the distance between pairs of consecutive coordinates in meter
    distances = geodist(coords[0:-1,:],coords[1:,:], metric='meter')
    cumdist = np.concatenate(([0], np.cumsum(distances)))  # n valeurs, alignées sur `time`
    horizontal_speed = np.gradient(cumdist,time)*1e2 # cm/s

    ## calcul de la vitesse absolue
    speed = np.sqrt(horizontal_speed**2 + vertical_speed**2)

    ## Calcul speed through water (STW)
    ### première approx
    #     ______
    #    |\ ) pitch
    #    | \
    def compute_stw(nav):
        return np.abs(vertical_velocity(nav)[0])/np.sin(nav['Pitch']*np.pi/180)
    stw = compute_stw(nav_intervall)
    stw_cauchy = compute_stw(nav_cauchy_like)
    #%% plot speed
    import matplotlib.colors as mcolors
    #
    colors = np.abs(vertical_speed)
    norm_adjusted = mcolors.Normalize(vmin=-20, vmax=20)

    fig,ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 6), gridspec_kw={'width_ratios': [19.5, 0.5]}, constrained_layout=True)
    ax[1,1].set_visible(False)
    line = ax[0,0].scatter(nav_intervall['Timestamp'], -z, c=colors, cmap='jet', norm=norm_adjusted)
    ax[0,0].yaxis.set_inverted(True)  # inverted axis with autoscaling
    fig.colorbar(line,cax=ax[0,1],label=r'$V_z$ en cm/s' )
    ax[0,0].set_xlabel('Time')
    ax[0,0].set_ylabel('Depth')
    # ax[0].set_xlim(0,200_000)
    ax[0,0].grid()

    # ax[1,0].scatter(nav_intervall['Timestamp'], vertical_speed,marker='*', label='Vertical speed', s=3)
    # # ax[1,0].plot(nav_intervall['Timestamp'], horizontal_speed, label='Horizontal Speed')
    # ax[1,0].scatter(nav_intervall['Timestamp'], speed,marker='d', label='Absolut Speed', s=3)
    ax[1,0].scatter(nav_intervall['Timestamp'], np.abs(stw),marker='o', label='STW', s=3)

    ax[1,0].set_ylim(-55,55)
    ax[1,0].legend(markerscale=3)
    # ax[1,0].set_xlim(2026-02-10,2026-02-12)
    ax[1,0].set_xlabel('Time')
    ax[1,0].set_ylabel('V_z [cm/s]')
    ax[1,0].grid()

    # plt.show()

    # ### plot similaire Cauchy 2026 (mesure dix min par heure)
    #
    # colors = np.abs(vertical_speed)
    # norm_adjusted = mcolors.Normalize(vmin=-20, vmax=20)
    # phase_timestamps = ["2026-02-12 05:45:00","2026-02-13 00:15:00","2026-02-15 12:25:00","2026-02-16 19:30:00","2026-02-17 17:25:00"]
    #
    # fig,ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 6), gridspec_kw={'width_ratios': [19.5, 0.5]}, constrained_layout=True)
    # ax[1,1].set_visible(False)
    # line = ax[0,0].scatter(nav_intervall['Timestamp'], -z, s=1.3, c=colors, cmap='jet', norm=norm_adjusted)
    # ax[0,0].yaxis.set_inverted(True)  # inverted axis with autoscaling
    # fig.colorbar(line,cax=ax[0,1],label=r'$V_z$ en cm/s' )
    # ax[0,0].set_xlabel('Time')
    # ax[0,0].set_ylabel('Depth')
    # ax[0,0].set_xlim(
    #   Timestamp('2026-02-10'),
    #   Timestamp('2026-02-19')
    # )
    # ax[0,0].grid()
    #
    # # ax[1,0].scatter(nav_cauchy_like['Timestamp'], vertical_speed_cauchy,marker='*', label='Vertical speed', s=3)
    # # signed speed + pilot state in diffenrent colors
    # ax[1,0].scatter(nav_cauchy_like.loc[nav_cauchy_like['Pilot_state']=='Auto all','yo'], stw_cauchy[nav_cauchy_like['Pilot_state']=='Auto all'], marker='o', label='STW auto pilot', s=3)
    # ax[1,0].scatter(nav_cauchy_like.loc[nav_cauchy_like['Pilot_state']=='Manual all','yo'], stw_cauchy[nav_cauchy_like['Pilot_state']=='Manual all'], marker='o', label='STW manual pilot', s=3)
    # ax[1,0].scatter(nav_cauchy_like.loc[nav_cauchy_like['Pilot_state']=='Pitch auto','yo'], stw_cauchy[nav_cauchy_like['Pilot_state']=='Pitch auto'], marker='o', label='STW auto pitch', s=3)
    # ax[1,0].scatter(nav_cauchy_like.loc[nav_cauchy_like['Pilot_state']=='Ballast auto','yo'], stw_cauchy[nav_cauchy_like['Pilot_state']=='Ballast auto'], marker='o', label='STW auto ballast', s=3)
    #
    # # signed speed
    # # ax[1,0].scatter(nav_cauchy_like['Timestamp'], stw_cauchy, marker='o', label='STW ascent', s=3)
    # # unsigned speed (different color)
    # # ax[1,0].scatter(nav_cauchy_like.loc[stw_cauchy>=0,'Timestamp'], stw_cauchy[stw_cauchy>=0],marker='o', label='STW ascent', s=3)
    # # ax[1,0].scatter(nav_cauchy_like.loc[stw_cauchy<0,'Timestamp'], -stw_cauchy[stw_cauchy<0],marker='o', label='STW descent', s=3)
    #
    # # ax[1,0].set_ylim(0,80)
    # ax[1,0].set_ylim(-80,80)
    # ax[1,0].legend(markerscale=3)
    # # ax[1,0].set_xlim(
    # #   Timestamp('2026-02-10'),
    # #   Timestamp('2026-02-19')
    # # )
    # # ax[1,0].set_xlabel('Time')
    # ax[1,0].set_xlabel('yo')
    # ax[1,0].set_ylabel('Speed [cm/s]')
    # ax[1,0].grid()
    # # for ts in phase_timestamps:
    # #     ax[0,0].axvline(Timestamp(ts),c='k', ls='dashed')
    # #     ax[1,0].axvline(Timestamp(ts),c='k', ls='dashed')
    # plt.show()


    #%%
    # Comparaison speed et derive en surface

    fig, ax = plt.subplots(1, 1)
    # ax.plot(nav_intervall['Timestamp'], vertical_speed, label='Vertical speed')
    ax.plot(nav_intervall['Timestamp'], horizontal_speed, label='Horizontal Speed')
    ax.plot(nav_intervall['Timestamp'], speed, label='Absolut Speed')
    ax.set_ylim(0,1000)

    ax2 = ax.twinx()
    ax2.scatter(nav_trace26['Timestamp'].iloc[1::2],dist_pts_gps[::2],color='k',marker='*')
    ax2.set_ylabel('Dérive (m)')
    ax.grid()
    # plt.show()

    #%% Plot des détéction de pygmy blue whales en fonction de la vitesse.


    def detection_with_speed(
        df: DataFrame,
        nav: DataFrame,
        speed_resolution: float = 5,
        max_speed: float = 70,
    ):
        """ Calcul la proportion de 10-minutes positives en fonction de la vitesse.
        Parameters
        ----------
        df: DataFrame
            APLOSE formatted detection file
        nav: DataFrame
            Navigation data comprising criteria (latitude, longitude, depth...)
            and associated datetimes
        speed_resolution : float
            Speed resolution of investigation in cm/s

        """
        labels = df["label"].unique()
        stw_ = (compute_stw(nav))
        speed_interval = np.arange(0, max_speed, speed_resolution)

        # bornes des tranches ;
        bin_edges = np.append(speed_interval, max_speed)

        glider_timestamps_numeric = [int(ts.timestamp()) for ts in nav["Timestamp"]]
        speed_positive = DataFrame({'Speed': speed_interval})

        for lbl in labels:
            df_1label = df[df["label"] == lbl]
            detections_timestamps_numeric = [
                int(ts.timestamp()) for ts in df_1label["start_datetime"]
            ]
            matching_speed = np.interp(
                detections_timestamps_numeric,
                glider_timestamps_numeric,
                stw_,
            )
            counts, _, _ = plt.hist(np.abs(matching_speed), bins=bin_edges)
            plt.close()  # on ne veut pas afficher un histogramme par label ici
            speed_positive[lbl] = counts

        return speed_positive

    speed_res = 5
    speed_positive = detection_with_speed(df_sort25,nav25, speed_resolution=speed_res)



    fig, ax = plt.subplots(layout='constrained')

    res = ax.grouped_bar(speed_positive.iloc[:,1:], tick_labels=speed_positive['Speed'], group_spacing=0.5)
    for container in res.bar_containers:
        ax.bar_label(container, padding=3)

    # Add some text for labels, title, etc.
    ax.set_ylabel('positive 10-min')
    ax.set_xlabel('Speed [cm/s]')
    ax.legend()
    # plt.show()

    fig, axs = plt.subplots(2,4,layout='constrained')
    axs = axs.flatten()
    for i in range(7):
        axs[i].bar(speed_positive['Speed'], height=speed_positive.iloc[:,i+1], width=speed_res/2)
        axs[i].set_title(f'{speed_positive.columns[i+1]}')
    fig.supxlabel('speed [cm/s]')
    fig.supylabel('positive 10-min')
    # plt.show()
    # #%% Tri des yo par intervalle de stw moyenne
    # def sort_yo_with_speed(
    #     df: DataFrame,
    #     nav: DataFrame,
    #     speed_resolution: float = 10,
    #     min_speed: float | None = 10,
    #     max_speed: float | None = None,
    # ):
    #     """ Trie les yo en fonction de leur vitesse (stw) moyenne.
    #     Parameters
    #     ----------
    #     nav: DataFrame
    #         Navigation data comprising criteria (latitude, longitude, depth...)
    #         and associated datetimes
    #     speed_resolution : float
    #         Speed resolution of investigation in cm/s
    #
    #     """
    #     stw_ = compute_stw(nav)
    #     max_speed = stw_.max() if max_speed is None else max_speed
    #     min_speed = stw_.min() if min_speed is None else min_speed
    #
    #     speed_interval = np.arange(min_speed, max_speed, speed_resolution)
    #
    #     # bornes des tranches ;
    #     bin_edges = np.append(speed_interval, max_speed)
    #
    #     glider_timestamps_numeric = [int(ts.timestamp()) for ts in nav["Timestamp"]]
    #     speed_yo = DataFrame({'Speed': speed_interval})
    #
    #
    #
    #     return speed_positive
    #
    #
    #
