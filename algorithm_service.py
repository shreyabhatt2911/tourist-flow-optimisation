# %% [markdown]
# # Libraries

# %%
import os
import requests
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import xarray as xr
import folium
import googlemaps
import polyline
from datetime import datetime, timezone
from itertools import zip_longest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import ipywidgets as widgets
from ipywidgets import interact, Output, IntSlider, VBox
from IPython.display import clear_output, display
import urllib.parse
from collections import defaultdict

# %% [markdown]
# # Dataset

# %%
# Global data structures
df = None
coords = None
loc2dist = None
transition_prob = None
popularity = None
time_profile = None
pressure_lookup = None


def _initialize_data():
    """Load and prepare all data structures for recommendations."""
    global df, coords, loc2dist, transition_prob, popularity, time_profile, pressure_lookup

    if df is not None:
        return  # Already initialized

    df = pd.read_csv("Testen CC script_2025-12-09-1545.csv")

    df["DATUM"] = pd.to_datetime(df["DATUM"])
    df = df[df["DATUM"] >= "2019-01-01"]  # Valid data starts here
    df["is_recovery"] = df["DATUM"] < "2022-04-01"

    df["HOUR"] = df["DATUM"].dt.hour
    df["DayOfWeek"] = df["DATUM"].dt.day_name()
    df["Month"] = df["DATUM"].dt.month

    df["LOCATIE"] = df["LOCATIE"].str.replace("_", " ").str.strip()

    cluster_data = df.pivot_table(
        index="LOCATIE", columns="HOUR", aggfunc="size", fill_value=0
    )
    cluster_data_norm = cluster_data.div(cluster_data.sum(axis=1), axis=0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cluster_data_norm)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    loc_cluster_map = pd.Series(cluster_labels, index=cluster_data.index).to_dict()
    df["Cluster_Label"] = df["LOCATIE"].map(loc_cluster_map)

    location_info = {
        "Rijksmuseum": {"coords": [52.359997, 4.885219], "type": "Indoor"},
        "Moco Museum": {"coords": [52.358658, 4.883991], "type": "Indoor"},
        "Rembrandt Huis": {"coords": [52.369325, 4.901309], "type": "Indoor"},
        "Lookout": {"coords": [52.384379, 4.901306], "type": "Outdoor"},
        "Amsterdam Circle Line": {"coords": [52.3779, 4.8995], "type": "Outdoor"},
        "Onze lieve heer op solder": {"coords": [52.3752, 4.8988], "type": "Indoor"},
        "Stedelijk Museum": {"coords": [52.358102, 4.879793], "type": "Indoor"},
        "Hortus Botanicus": {"coords": [52.366967, 4.907718], "type": "Outdoor"},
        "Diamant Museum Amsterdam": {"coords": [52.359853, 4.883726], "type": "Indoor"},
        "De Kat Verfmolen": {"coords": [52.474668, 4.817688], "type": "Outdoor"},
        "Micropia": {"coords": [52.366579, 4.912643], "type": "Indoor"},
        "Artis Royal zoo": {"coords": [52.366050, 4.916300], "type": "Outdoor"},
        "Museum Van Loon": {"coords": [52.363711, 4.893817], "type": "Indoor"},
        "Huis Willet Holthuysen": {"coords": [52.364858, 4.897819], "type": "Indoor"},
        "De Oude Kerk": {"coords": [52.374351, 4.897972], "type": "Indoor"},
        "Rederij Lovers": {"coords": [52.3784, 4.8989], "type": "Outdoor"},
        "NEMO Science Museum": {"coords": [52.374136, 4.912382], "type": "Indoor"},
        "Amsterdam Tulip Museum": {"coords": [52.376887, 4.882142], "type": "Indoor"},
        "This is Holland": {"coords": [52.383790, 4.903423], "type": "Indoor"},
        "Outsider Art Museum": {"coords": [52.3650, 4.9025], "type": "Indoor"},
        "Amsterdam Museum aan de Amstel": {
            "coords": [52.3650, 4.9025],
            "type": "Indoor",
        },
        "HART": {"coords": [52.3650, 4.9025], "type": "Indoor"},
        "Stromma": {"coords": [52.3777, 4.9000], "type": "Outdoor"},
        "Joods Historisch Museum": {"coords": [52.3671, 4.9063], "type": "Indoor"},
        "Amsterdam Icebar Xtracold": {"coords": [52.3663, 4.8993], "type": "Indoor"},
        "Volendams Museum": {"coords": [52.4975, 5.0633], "type": "Indoor"},
        "Rent  Event Volendam": {"coords": [52.4950, 5.0700], "type": "Outdoor"},
        "Madame Tussauds Amsterdam": {"coords": [52.3727, 4.8926], "type": "Indoor"},
        "Eye Film Institute Netherlands": {
            "coords": [52.3844, 4.9003],
            "type": "Indoor",
        },
        "Amsterdam Museum": {"coords": [52.3705, 4.8904], "type": "Indoor"},
        "Heineken Experience": {"coords": [52.3579, 4.8917], "type": "Indoor"},
        "Yellowbike": {"coords": [52.3766, 4.8943], "type": "Outdoor"},
        "Blue Boat Company": {"coords": [52.3606, 4.8834], "type": "Outdoor"},
        "A Bike": {"coords": [52.3620, 4.8820], "type": "Outdoor"},
        "Pijpenkabinet": {"coords": [52.3647, 4.8875], "type": "Indoor"},
        "Amsterdam Boat Cruises": {"coords": [52.3780, 4.8980], "type": "Outdoor"},
        "Museum van het Nederlands Uurwerk": {
            "coords": [52.4740, 4.8160],
            "type": "Indoor",
        },
        "Zaans Museum": {"coords": [52.4735, 4.8190], "type": "Indoor"},
        "Grachtenmuseum": {"coords": [52.3662, 4.8879], "type": "Indoor"},
        "Fabrique des Lumieres": {"coords": [52.3865, 4.8727], "type": "Indoor"},
        "Huis Marseille": {"coords": [52.3663, 4.8845], "type": "Indoor"},
        "Rembrandts Amsterdam Experience": {
            "coords": [52.3655, 4.8950],
            "type": "Indoor",
        },
        "De Nieuwe Kerk": {"coords": [52.3739, 4.8924], "type": "Indoor"},
        "Portugeese Synagoge": {"coords": [52.3675, 4.9064], "type": "Indoor"},
        "Rijksmuseum Muiderslot": {"coords": [52.3338, 5.0709], "type": "Outdoor"},
        "Van Gogh museum": {"coords": [52.3584, 4.8811], "type": "Indoor"},
        "Wereldmuseum Tropenmuseum": {"coords": [52.3629, 4.9216], "type": "Indoor"},
        "MacBike Amsterdam CS": {"coords": [52.3785, 4.9006], "type": "Outdoor"},
        "Het Jonge Schaap Houtmolen": {"coords": [52.4750, 4.8180], "type": "Outdoor"},
        "Wevershuis": {"coords": [52.4755, 4.8190], "type": "Indoor"},
        "MacBike Vondelpark": {"coords": [52.3615, 4.8825], "type": "Outdoor"},
        "Houseboat Museum   Woonbootmuseum": {
            "coords": [52.3670, 4.8826],
            "type": "Indoor",
        },
        "Het Scheepvaart museum": {"coords": [52.3716, 4.9150], "type": "Indoor"},
        "National Holocaust Museum": {"coords": [52.3665, 4.9080], "type": "Indoor"},
        "WIA Walking Tour": {"coords": [52.3730, 4.8930], "type": "Outdoor"},
        "MacBike Waterlooplein": {"coords": [52.3685, 4.9030], "type": "Outdoor"},
        "Body Worlds": {"coords": [52.3734, 4.8940], "type": "Indoor"},
        "NXT Museum": {"coords": [52.3920, 4.9080], "type": "Indoor"},
        "Verzetsmuseum": {"coords": [52.3677, 4.9127], "type": "Indoor"},
        "Oliemolen de Zoeker": {"coords": [52.4745, 4.8170], "type": "Outdoor"},
        "Rondvaart Haarlem Smidtje": {"coords": [52.3810, 4.6390], "type": "Outdoor"},
        "De Zaansche Molen Molenmuseum": {
            "coords": [52.4738, 4.8185],
            "type": "Indoor",
        },
        "Molen van Sloten  Kuiperijmuseum": {
            "coords": [52.3425, 4.7950],
            "type": "Outdoor",
        },
        "DIY Foodie Tour": {"coords": [52.3750, 4.8850], "type": "Outdoor"},
        "Allard Pierson Museum": {"coords": [52.3689, 4.8936], "type": "Indoor"},
        "Foam Fotografiemuseum": {"coords": [52.3636, 4.8916], "type": "Indoor"},
        "Architectuurcentrum Amsterdam": {
            "coords": [52.3725, 4.9100],
            "type": "Indoor",
        },
        "Amsterdam ArenA Stadiontours": {"coords": [52.3144, 4.9419], "type": "Indoor"},
        "De Bonte Hen Oliemolen": {"coords": [52.4755, 4.8175], "type": "Outdoor"},
        "Luther Museum": {"coords": [52.3650, 4.9090], "type": "Indoor"},
        "Mokumboot": {"coords": [52.3550, 4.8900], "type": "Outdoor"},
        "Volendam Marken Express": {"coords": [52.4960, 5.0750], "type": "Outdoor"},
        "Red Light Secrets": {"coords": [52.3740, 4.8985], "type": "Indoor"},
        "Fashion for Good": {"coords": [52.3690, 4.8910], "type": "Indoor"},
        "Kuiperij Tiemstra": {"coords": [52.4730, 4.8180], "type": "Indoor"},
        "Tony Chocolonely Super Store": {"coords": [52.3755, 4.8965], "type": "Indoor"},
        "ARTIS Groote Museum": {"coords": [52.3662, 4.9160], "type": "Indoor"},
        "MacBike Oosterdok": {"coords": [52.3765, 4.9060], "type": "Outdoor"},
        "Multatuli Museum": {"coords": [52.3750, 4.8900], "type": "Indoor"},
        "Teylermuseum": {"coords": [52.3805, 4.6400], "type": "Indoor"},
        "Frans Hals Museum": {"coords": [52.3795, 4.6330], "type": "Indoor"},
        "De Drie Fleschjes": {"coords": [52.3740, 4.8920], "type": "Indoor"},
        "House of Bols": {"coords": [52.3582, 4.8805], "type": "Indoor"},
        "Fun Forest": {"coords": [52.3160, 4.8450], "type": "Outdoor"},
        "Forteiland Pampus": {"coords": [52.3645, 5.0690], "type": "Outdoor"},
        "Embassy of the Free Mind": {"coords": [52.3755, 4.8870], "type": "Indoor"},
        "Naarden Vestingmuseum": {"coords": [52.2960, 5.1630], "type": "Outdoor"},
        "Straat Museum": {"coords": [52.4000, 4.8940], "type": "Indoor"},
        "Geelvinck Pianola Museum": {"coords": [52.3780, 4.8830], "type": "Indoor"},
        "Zaanferry": {"coords": [52.3785, 4.8990], "type": "Outdoor"},
        "Boom Chicago": {"coords": [52.3660, 4.8800], "type": "Indoor"},
        "Tsaar Peterhuis": {"coords": [52.4350, 4.8230], "type": "Indoor"},
        'NEMO "De Studio"': {"coords": [52.3710, 4.9180], "type": "Indoor"},
        "Cultuurferry": {"coords": [52.3780, 4.9000], "type": "Outdoor"},
        "Our House": {"coords": [52.3660, 4.8970], "type": "Indoor"},
        "Verwey Museum Haarlem": {"coords": [52.3815, 4.6380], "type": "Indoor"},
        "Het Schip": {"coords": [52.3880, 4.8720], "type": "Indoor"},
        "Zuiderzeemuseum Enkhuizen": {"coords": [52.7050, 5.2950], "type": "Outdoor"},
        "Amsterbike": {"coords": [52.3760, 4.9080], "type": "Outdoor"},
        "Cobra Museum": {"coords": [52.3040, 4.8600], "type": "Indoor"},
        "DIY Foodie Tour Jordaan": {"coords": [52.3760, 4.8800], "type": "Outdoor"},
        "The Amsterdam Dungeon": {"coords": [52.3710, 4.8920], "type": "Indoor"},
        "De Dageraad": {"coords": [52.3480, 4.9030], "type": "Indoor"},
        "Yellowbike Noord Tour": {"coords": [52.3850, 4.9000], "type": "Outdoor"},
        "Museum Tot Zover": {"coords": [52.3510, 4.9350], "type": "Indoor"},
        "Singer Laren": {"coords": [52.2580, 5.2230], "type": "Indoor"},
        "Hollandsche Schouwburg": {"coords": [52.3670, 4.9110], "type": "Indoor"},
        "De Schoolmeester Molen": {"coords": [52.4650, 4.8050], "type": "Outdoor"},
        "Vincent meets Rembrandt": {"coords": [52.3730, 4.8930], "type": "Indoor"},
    }

    df["info"] = df["LOCATIE"].map(location_info)
    df["Latitude"] = df["info"].apply(
        lambda x: x["coords"][0] if isinstance(x, dict) else None
    )
    df["Longitude"] = df["info"].apply(
        lambda x: x["coords"][1] if isinstance(x, dict) else None
    )
    df["Venue_Type"] = df["info"].apply(
        lambda x: x["type"] if isinstance(x, dict) else "Indoor"
    )
    df.drop(columns=["info"], inplace=True)

    coords = df[["LOCATIE", "Latitude", "Longitude"]].drop_duplicates().copy()

    loc2dist = None
    if "STADSDEEL" in df.columns:
        loc2dist = df[["LOCATIE", "STADSDEEL"]].drop_duplicates().copy()

    df_sorted = df.sort_values(["CCID_UPPER", "DATUM"])
    df_sorted["Next_Location"] = df_sorted.groupby("CCID_UPPER")["LOCATIE"].shift(-1)

    transitions = (
        df_sorted.dropna(subset=["Next_Location"])
        .groupby(["LOCATIE", "Next_Location"])
        .size()
        .reset_index(name="count")
    )

    transition_prob = transitions.assign(
        total=lambda x: x.groupby("LOCATIE")["count"].transform("sum")
    ).assign(prob=lambda x: x["count"] / x["total"])

    popularity = (
        df.groupby("LOCATIE")
        .size()
        .reset_index(name="visits")
        .assign(pop_norm=lambda x: x["visits"] / x["visits"].max())
    )

    time_profile = df.groupby(["LOCATIE", "HOUR"]).size().reset_index(name="traffic")
    time_profile["traffic_norm"] = time_profile.groupby("LOCATIE")["traffic"].transform(
        lambda x: x / x.max()
    )

    pressure_table = (
        df.groupby(["STADSDEEL", "HOUR"]).size().reset_index(name="visitors")
    )
    district_avg = (
        pressure_table.groupby("STADSDEEL")["visitors"]
        .mean()
        .rename("district_avg")
        .reset_index()
    )
    pressure_table = pressure_table.merge(district_avg, on="STADSDEEL", how="left")
    pressure_table["pressure"] = (
        pressure_table["visitors"] / pressure_table["district_avg"]
    )
    pressure_table["pressure_capped"] = pressure_table["pressure"].clip(
        lower=0, upper=3
    )
    pressure_lookup = pressure_table.set_index(["STADSDEEL", "HOUR"])[
        "pressure_capped"
    ].to_dict()


# Initialize data on import
_initialize_data()


# %% [markdown]
# ## Real-time Weather (KNMI)


class KeyManager:
    def __init__(self, paths):
        self.api_key = None

        for path in paths:
            key = self._load_from_path(path)
            if key:
                self.api_key = key
                self.source = path
                break

    def _load_from_path(self, path):
        if os.path.exists(path):
            with open(path, "r") as f:
                content = f.read().strip()
                # Ensure the file isn't empty
                return content if content else None
        return None

    def update_from_upload(self, change):
        if not change["new"]:
            return
        uploaded_file = change["new"][0]
        content = bytes(uploaded_file["content"]).decode("utf-8").strip()
        self.api_key = content


# %% [markdown]
# #### KNMI

# %%
key_paths = ["knmi-key.txt"]  # User's personal KNMI API key

km = KeyManager(paths=key_paths)

uploader = widgets.FileUpload(accept=".txt", multiple=False)
uploader.observe(km.update_from_upload, names="value")

if not km.api_key:
    display(uploader)

# %% [markdown]
# #### Google

# %%
google_key_paths = ["google-key.txt"]  # User's personal Google API key

gm_key_manager = KeyManager(paths=google_key_paths)

uploader_google = widgets.FileUpload(accept=".txt", multiple=False)
uploader_google.observe(gm_key_manager.update_from_upload, names="value")

if not gm_key_manager.api_key:
    display(uploader_google)

# %% [markdown]
# ### Functions


# %%
def haversine_km(lat1, lon1, lat2, lon2):
    """
    Vectorized haversine distance (km).
    lat2, lon2 can be pandas Series.
    """
    R = 6371.0  # Earth radius in km

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def get_nearest_station(ds, user_lat, user_lon):
    station_lats = ds["lat"].values
    station_lons = ds["lon"].values
    station_codes = ds["station"].values

    distances = haversine_km(user_lat, user_lon, station_lats, station_lons)
    nearest_index = np.argmin(distances)
    station_code = station_codes[nearest_index]

    return nearest_index, station_code


def gmaps_directions_link(origin_lat, origin_lon, dest_lat, dest_lon, mode="walking"):
    """
    Generates a standard Google Maps Directions URL.
    Reference: https://developers.google.com/maps/documentation/urls/get-started#directions-action
    """
    base_url = "https://www.google.com/maps/dir/?api=1"

    params = {
        "origin": f"{origin_lat},{origin_lon}",
        "destination": f"{dest_lat},{dest_lon}",
        "travelmode": mode,
    }

    # Returns: https://www.google.com/maps/dir/?api=1&origin=...&destination=...&travelmode=...
    return f"{base_url}&{urllib.parse.urlencode(params)}"


def get_live_weather_knmi(location):
    """Fetches real-time weather with multiple fail-safes."""
    api_key = km.api_key

    default_weather = {
        "Temperature_C": 15.0,
        "Rain_mm": 0.0,
        "Wind_kmh": 3.0,
        "Is_Raining": False,
        "Is_Windy": False,
        "Source": "Fail-safe",
    }

    # Get lat and lon depending on user location
    loc = df[df["LOCATIE"] == location]
    if loc.empty:
        return default_weather
    user_lat = float(loc["Latitude"].iloc[0])
    user_lon = float(loc["Longitude"].iloc[0])

    dataset_name = "10-minute-in-situ-meteorological-observations/versions"
    dataset_version = "1.0"
    base_url = f"https://api.dataplatform.knmi.nl/open-data/v1/datasets/{dataset_name}/{dataset_version}/files"

    headers = {"Authorization": api_key}

    try:
        # Get latest filename
        timestamp = (
            datetime.now(timezone.utc).date().strftime("%Y-%m-%dT%H:%M:%S+00:00")
        )
        response = requests.get(
            base_url,
            headers=headers,
            params={"orderBy": "created", "begin": timestamp, "maxKeys": 3},
        )

        if response.status_code != 200:
            return default_weather

        files = response.json()["files"]
        files = sorted(files, key=lambda x: x["filename"], reverse=True)
        filename = files[0]["filename"]

        # Get download URL
        dl_url_info = requests.get(f"{base_url}/{filename}/url", headers=headers).json()
        download_url = dl_url_info["temporaryDownloadUrl"]

        # Download and Parse
        nc_content = requests.get(download_url).content
        with open("temp_weather.nc", "wb") as f:
            f.write(nc_content)

        ds = xr.open_dataset("temp_weather.nc", engine="netcdf4")

        # Fixing the 'station' error: Find index of station '240' (Schiphol)
        # We use .where and .dropna to find the station row regardless of coordinate names
        idx, code = get_nearest_station(ds, user_lat, user_lon)
        # station_data = ds.sortby("time").isel(time=-1)
        station_data = ds.isel(station=idx, time=-1).squeeze()

        # ---- Temperature ----
        # 10-min mean temp
        if "ta" in station_data:
            temp_c = station_data["ta"].item()
        # last reported max temp
        elif "tx" in station_data:
            temp_c = station_data["tx"].item()
        else:
            # set some default-fallback
            temp_c = 15.0

        # ---- Rain ----
        # 10-min rain amount
        if "R1H" in station_data:
            rain = station_data["R1H"].item()
            if rain < 0:
                rain = 0.0
        elif "pr" in station_data:
            rain = 0.0
        else:
            rain = 0.0

        # ---- Is_Raining ----
        if "pr" in station_data and station_data["pr"].item() > 0:
            is_raining = True
        else:
            is_raining = rain > 0.1

        # ---- Wind ----
        # 10-min wind-speed in km/h
        wind = station_data["ff"].item() if "ff" in station_data else 3.0
        wind = round(wind * 3.6, 2)

        # ---- Visibility ----
        if "vv" in station_data:
            vis_raw = station_data["vv"].item()

            # KNMI specific handling for code 0-89 vs actual meters
            if vis_raw < 0:
                visibility = 10000  # Default to clear if error
            else:
                visibility = vis_raw
        else:
            visibility = 10000  # Assume clear

        # ---- Wind Gusts ----
        if "fx" in station_data:
            gust_ms = station_data["fx"].item()
            gust_kmh = gust_ms * 3.6  # Convert to km/h
        else:
            gust_kmh = wind  # Fallback to avg speed

        # ---- Sunshine ----
        if "ss" in station_data:
            sun_raw = station_data["ss"].item()
            is_sunny = sun_raw > 10  # If more than 1 min of sun in last 10 mins
        else:
            is_sunny = False

        current_weather = {
            "Temperature_C": float(temp_c),
            "Rain_mm": float(rain),
            "Wind_kmh": float(wind),
            "Visibility_m": float(visibility),
            "Gust_kmh": float(gust_kmh),
            "Is_Sunny": is_sunny,
            "Is_Raining": is_raining,
            "Is_Windy": wind
            > 24.0,  # According to Beaufort windscale - mean moderate breeze
            "Source": "KNMI Live",
            "KNMI_Station": str(code),
        }

        ds.close()
        return current_weather

    except Exception:
        return default_weather


# %% [markdown]
# # Recommendation System

# %% [markdown]
# **Explanation of the code**
#
# 1. Sort data by visitations in order and by time
# 2. Add to each transaction/visit the next location that is being visited (by time)
# 3. Calculate the conditional probability of visiting a location given that you are at one location (transition_prob)
#     So: How many times do people go from A → B? Calculated by: P(B | A) = Count(A→B) / Total transitions/visits from A
#
# Next, we are going to calculate the three parameters (novelty, diversity, time slots)
# To ensure stability, we normalized the parameter score.
# We assume the following:
# 1. Each transaction is a visit.
# 2. Crowdness is defined by busyness. Score = 1 - normalized busyness
#     So: How busy is each location per hour? Score = 1 - normalized busyness
#     For busy hours → low score, otherwise quiet hours → high score
# 3. Popularity is defined by how many visits per location.
#     So: Novelty = 1 - normalized visits
#     For a very popular place → low novelty, otherwise for a rarely visited place → high novelty
# 4. Weather is added to ensure enjoyable experience. Weather is fetched using KNMI 10-min realtime API, which is dependent
#     on the nearest weather station in contrast to the user location.
#     The weather's parameters are: wind, rain and temp according to the: Beaufort Wind Scale, KNMI - Neerslag en verdamping (Klimaat van Nederland 1) (1980), and Köppen-Geiger Cfb (Temperate Oceanic).
#     The weights are based on the Holiday Climate Index (HCI:Urban) logic taking also into account the Holiday seasons in combination with different scenarios like "Sunny Day in the Summer" etc.
# 5. Combining the above, The final score can be calculated as:
#     FinalScore = (w_rel  * Relevance) + (w_nov  * Novelty) + (w_time * TimeScore) + (w_weather * WeatherScore)
#     Where the weights control the following:
#     - w_rel: controls how much we care about enjoyment
#     - w_nov: controls how adventurous / less popular
#     - w_time: controls avoiding crowded periods
#     - w_weather: controls how much weather has influence on indoor/outdoor attractions
#
# Regarding the Diversity, we added (for now!!) Maximum Marginal Relevance (MMR), as it would not be enjoyable to have only museums after each visit.
# The MMR locations are determined by the similarity scores and relevance score.
#     mmr = λ * final_score  − (1 − λ) * similarity_to_already_selected
# λ determines the balance between quality (high) and diversity (low).
# It might be best to recommend locations and penalizes the location that are too similar to those already visited.
#
# Regarding tourist next location, we added (for now!!) the cosine_similarity, which calculates the normalized dot product between two samples (Location1, Location2), depending on their transition probability.
# This means that example: If tourists who go to Rijksmuseum rarely go to a nightclub next, and tourists who go to Vondelpark behave differently,
# their similarity is low.
#

# %% [markdown]
# **Current assumptions**
#
# 1.
#
#
# NOTE: weights are currently chosen based on eye-balling. However, this needs to be done correctly to ensure accurate/close to real world values.

# %% [markdown]
# ## Algorithm functions


# %%
def enjoyment_score(start_loc):
    """Transition relevance score P(B|A)."""
    return transition_prob[transition_prob["LOCATIE"] == start_loc][
        ["Next_Location", "prob"]
    ]


def hybrid_relevance_score(start_loc, alpha=0.6):
    """
    Hybrid relevance combining direct transitions with similarity-based transitions.

    This solves the near-zero relevance problem when a location has few/no direct
    transitions from the starting location.

    Formula: relevance = alpha * direct_transition + (1 - alpha) * similarity_score

    Parameters:
    - start_loc: Current location
    - alpha: Weight for direct transitions (default 0.6 = 60% direct, 40% similarity)

    Returns:
    - DataFrame with LOCATIE and hybrid relevance scores
    """
    # Get all unique locations
    all_locations = df["LOCATIE"].unique()

    # 1. Direct transition probabilities P(B|A)
    direct = transition_prob[transition_prob["LOCATIE"] == start_loc][
        ["Next_Location", "prob"]
    ]
    direct = direct.rename(columns={"Next_Location": "LOCATIE", "prob": "direct_prob"})

    # 2. Similarity-based scores (from pre-computed similarity matrix)
    if start_loc in similarity_matrix.index:
        sim_scores = similarity_matrix.loc[start_loc].reset_index()
        sim_scores.columns = ["LOCATIE", "similarity"]
    else:
        # Fallback if start_loc not in similarity matrix
        sim_scores = pd.DataFrame({"LOCATIE": all_locations, "similarity": 0.0})

    # 3. Create full candidate list with all locations
    candidates = pd.DataFrame({"LOCATIE": all_locations})

    # 4. Merge direct probabilities and similarity
    candidates = candidates.merge(direct, on="LOCATIE", how="left")
    candidates = candidates.merge(sim_scores, on="LOCATIE", how="left")

    # Fill missing values with 0
    candidates["direct_prob"] = candidates["direct_prob"].fillna(0)
    candidates["similarity"] = candidates["similarity"].fillna(0)

    # 5. Normalize both components to [0, 1] for fair combination
    max_direct = candidates["direct_prob"].max()
    if max_direct > 0:
        candidates["direct_norm"] = candidates["direct_prob"] / max_direct
    else:
        candidates["direct_norm"] = 0.0

    max_sim = candidates["similarity"].max()
    if max_sim > 0:
        candidates["sim_norm"] = candidates["similarity"] / max_sim
    else:
        candidates["sim_norm"] = 0.0

    # 6. Hybrid score: weighted combination
    candidates["relevance"] = (
        alpha * candidates["direct_norm"] + (1 - alpha) * candidates["sim_norm"]
    )

    # Exclude self-recommendation
    candidates = candidates[candidates["LOCATIE"] != start_loc]

    return candidates[["LOCATIE", "relevance", "direct_prob", "similarity"]]


def novelty_score():
    """Inverse popularity. (Percentile-based)"""
    nov = popularity.copy()
    nov["novelty"] = 1 - nov["pop_norm"].rank(pct=True)
    return nov[["LOCATIE", "novelty"]]


def time_score(target_hour):
    """Avoid busy periods. (Location-based)

    If no historical data exists for a location at the target hour,
    we assume it's CLOSED (score=0) rather than using an average.
    """
    t = time_profile.copy()
    t["time_score"] = 1 - t["traffic_norm"]

    # Get scores for the target hour only
    hour_data = t[t["HOUR"] == target_hour][["LOCATIE", "time_score"]]

    # Get all unique locations
    all_locations = t[["LOCATIE"]].drop_duplicates()

    # Merge: locations missing in hour_data will have NaN
    result = all_locations.merge(hour_data, on="LOCATIE", how="left")

    # STRICT: No data for this hour = CLOSED (score = 0)
    result["time_score"] = result["time_score"].fillna(0.0)

    return result


# %%
def normalize(series):
    """Min-Max normalization to bring values to [0, 1]."""
    smin = series.min()
    smax = series.max()
    # Handle case where all values are equal (avoid div by zero)
    if smax == smin:
        return np.ones_like(series) * 0.5
    return (series - smin) / (smax - smin)


# Weather conditions
def classify_rain(rain_mm):
    if rain_mm == 0:
        return "No Rain"
    elif rain_mm < 2:
        return "Light Rain"
    elif rain_mm < 10:
        return "Moderate Rain"
    else:
        return "Heavy Rain"


def classify_wind(wind_kmh):
    if wind_kmh < 12:
        return "Calm"
    elif wind_kmh < 29:
        return "Windy"
    elif wind_kmh < 50:
        return "Strong Wind"
    else:
        return "Storm Risk"


def classify_temperature(temp_c):
    if temp_c < 0:
        return "Freezing Cold"
    elif temp_c < 8:
        return "Cold"
    elif temp_c < 16:
        return "Cool"
    elif temp_c < 24:
        return "Comfortable"
    elif temp_c < 30:
        return "Warm"
    else:
        return "Hot"


def classify_visibility(vis_m):
    """Classify visibility based on meteorological standards."""
    if vis_m < 200:
        return "Dense Fog"
    elif vis_m < 1000:
        return "Foggy"
    elif vis_m < 4000:
        return "Hazy"
    elif vis_m < 10000:
        return "Moderate"
    else:
        return "Clear"


def classify_gusts(gust_kmh):
    """Classify wind gusts based on Beaufort-derived thresholds."""
    if gust_kmh < 20:
        return "Calm"
    elif gust_kmh < 40:
        return "Gusty"
    elif gust_kmh < 60:
        return "Strong Gusts"
    else:
        return "Dangerous"


def cluster_time_weight_adjustment(hour, dominant_cluster):
    # Default softness
    boost_nov = 1.0
    boost_time = 1.0
    boost_rel = 1.0

    # Night (17-22)
    if 17 <= hour <= 22:
        if dominant_cluster == 1:  # Assuming 1 is Nightlife/Dinner
            boost_time *= 1.2
            boost_rel *= 1.1
            boost_nov *= 1.1
        else:
            boost_nov *= 1.6
            boost_time *= 0.8

    # Morning (8-11)
    elif 8 <= hour < 11:
        if dominant_cluster == 2:  # Assuming 2 is Museum/Morning
            boost_rel *= 1.1
            boost_time *= 1.1
        else:
            boost_nov *= 1.3

    # Blended Daytime
    elif 11 <= hour <= 15:
        # DO NOT penalize if cluster=0 or cluster=2
        if dominant_cluster in [0, 2]:
            boost_rel *= 1.05  # tiny encouragement
        else:
            boost_nov *= 1.3  # avoid nightlife here

    # Late Afternoon
    elif 15 < hour < 17:
        boost_nov *= 1.2  # spreading is valuable here

    # Late Evening / Early Morning
    else:
        if dominant_cluster == 1:
            boost_rel *= 1.2
        else:
            boost_nov *= 1.4

    return boost_rel, boost_nov, boost_time


def context_weight_controller(
    weather_condition,
    hour,
    month,
    day_of_week,
    dominant_cluster,
    w_rel,
    w_nov,
    w_time,
    w_weather,
):
    """
    Returns dynamic weights:
    w_rel, w_nov, w_time, w_weather
    Now influenced by:
    - Weather
    - Month (Season)
    - Day of Week
    - Time of Day
    """
    # Weather Context
    if weather_condition < 0.35:  # Bad weather
        w_weather *= 2.2
        w_time *= 1.3
        w_rel *= 0.9
        w_nov *= 0.8
    elif weather_condition > 0.75:  # Great weather
        w_nov *= 1.6
        w_rel *= 1.1
        w_weather *= 0.7
        w_time *= 0.9

    # Season Context
    if month in [11, 12, 1, 2]:  # Winter (Nov–Feb) → weather matters more, novelty less
        w_weather *= 1.4
        w_time *= 1.2
        w_nov *= 0.8
    elif month in [5, 6, 7, 8]:  # Summer (May–Aug) → novelty & relevance rise
        w_nov *= 1.4
        w_rel *= 1.2
        w_weather *= 0.8
    else:  # Shoulder seasons (Mar–Apr–Sep–Oct)
        w_time *= 1.1

    # Day Context (Weekend vs Weekday)
    if day_of_week >= 5:  # Sat/Sun
        w_time *= 1.3
        w_weather *= 1.1
    else:  # WEEKDAY: people follow more structured routes
        w_rel *= 1.2

    # Time/Cluster Context
    boost_rel, boost_nov, boost_time = cluster_time_weight_adjustment(
        hour, dominant_cluster
    )

    w_rel *= boost_rel
    w_nov *= boost_nov
    w_time *= boost_time

    # Normalize weights to sum to 1
    total = w_rel + w_nov + w_time + w_weather
    return w_rel / total, w_nov / total, w_time / total, w_weather / total


def get_penalties(rain, wind, temp, visibility=10000, gust=None):
    """Calculate raw penalties based on weather metrics.

    Args:
        rain: Rain in mm (last hour)
        wind: Average wind speed in km/h
        temp: Temperature in Celsius
        visibility: Visibility in meters (default 10000 = clear)
        gust: Wind gust in km/h (if None, uses wind speed)

    Returns:
        Tuple of (rain_p, wind_p, temp_p, vis_p, gust_p)
    """
    # Based on KNMI - Neerslag en verdamping (Klimaat van Nederland 1) (1980)
    # Rain
    if rain >= 10:
        rain_p = 1.0  # Heavy
    elif rain >= 0.1:
        rain_p = 0.5  # Moderate
    else:
        rain_p = 0.25  # Light/None

    # Based on Beaufort Wind Scale
    # Wind
    if wind >= 29:
        wind_p = 1.0  # Strong
    elif wind >= 12:
        wind_p = 0.35  # Windy
    else:
        wind_p = 0.15  # Calm

    # Based on Köppen-Geiger Cfb (Temperate Oceanic) thresholds
    # Temp (Cfb standards)
    if temp < -3:
        temp_p = 1.0  # Freezing
    elif temp < 10:
        temp_p = 0.6  # Cold
    elif temp >= 30:
        temp_p = 0.7  # Hot
    elif temp >= 22:
        temp_p = 0.1  # Warm
    else:
        temp_p = 0.2  # Comfortable

    # Visibility penalty (critical for outdoor navigation/enjoyment)
    if visibility < 200:
        vis_p = 1.0  # Dense fog
    elif visibility < 1000:
        vis_p = 0.7  # Foggy
    elif visibility < 4000:
        vis_p = 0.3  # Hazy
    else:
        vis_p = 0.0  # Clear/Good

    # Gust penalty (sudden gusts more dangerous than steady wind)
    gust_val = gust if gust is not None else wind
    if gust_val >= 60:
        gust_p = 1.0  # Dangerous
    elif gust_val >= 40:
        gust_p = 0.6  # Strong gusts
    elif gust_val >= 20:
        gust_p = 0.2  # Gusty
    else:
        gust_p = 0.0  # Calm

    return rain_p, wind_p, temp_p, vis_p, gust_p


def get_seasonal_weights(month):
    # Weights based on the Holiday Climate Index (HCI:Urban) logic
    w_rain, w_wind, w_temp = 0, 0, 0

    if month in [11, 12, 1, 2]:
        # Winter: Wind is the major factor due to wind-chill
        w_rain, w_wind, w_temp = 0.35, 0.40, 0.25
        return w_rain, w_wind, w_temp
    elif month in [5, 6, 7, 8]:
        # Summer: Temperature is the dominant "pull" factor for tourists
        w_rain, w_wind, w_temp = 0.20, 0.20, 0.60
        return w_rain, w_wind, w_temp
    else:
        # Rainy seasons: Rain is the most unpredictable/deterring factor
        w_rain, w_wind, w_temp = 0.45, 0.25, 0.30
        return w_rain, w_wind, w_temp


def compute_weather_condition_score(weather):
    """Calculate overall weather comfort score (0-1).

    Now includes visibility and sunshine for better outdoor assessment.
    """
    temp = weather["Temperature_C"]
    rain = weather["Rain_mm"]
    wind = weather["Wind_kmh"]
    visibility = weather.get("Visibility_m", 10000)
    is_sunny = weather.get("Is_Sunny", False)

    # Temperature comfort
    if temp >= 22:
        t = 1.0
    elif 10 <= temp < 22:
        t = 0.8
    elif -3 <= temp < 10:
        t = 0.4
    else:
        t = 0.1

    # Rain comfort
    if rain >= 10:
        r = 0.0
    elif rain >= 0.1:
        r = 0.4
    else:
        r = 1.0

    # Wind comfort
    if wind >= 29:
        w = 0.2
    elif wind >= 12:
        w = 0.6
    else:
        w = 1.0

    # Visibility comfort (new)
    if visibility < 1000:
        v = 0.2
    elif visibility < 4000:
        v = 0.6
    else:
        v = 1.0

    # Sunshine bonus (new)
    sun_bonus = 0.15 if is_sunny else 0.0

    # Weighted average with sunshine bonus capped at 1.0
    base_score = (t + r + w + v) / 4
    return min(1.0, base_score + sun_bonus)


def compute_weather_score(weather_df, attraction_type, month):
    """Calculate weather-adjusted score for an attraction type.

    Now incorporates visibility, gusts, and sunshine for more accurate scoring.
    """
    rain = weather_df["Rain_mm"]
    wind = weather_df["Wind_kmh"]
    temp = weather_df["Temperature_C"]
    visibility = weather_df.get("Visibility_m", 10000)
    gust = weather_df.get("Gust_kmh", wind)
    is_sunny = weather_df.get("Is_Sunny", False)

    rain_p, wind_p, temp_p, vis_p, gust_p = get_penalties(
        rain, wind, temp, visibility, gust
    )
    w_rain, w_wind, w_temp = get_seasonal_weights(month)

    # Proportional weights for new factors (visibility matters more for outdoor)
    w_vis = 0.15 if attraction_type == "outdoor" else 0.05
    w_gust = 0.10 if attraction_type == "outdoor" else 0.02

    # Normalize classic weights to leave room for new factors
    classic_factor = 1.0 - w_vis - w_gust
    w_rain *= classic_factor
    w_wind *= classic_factor
    w_temp *= classic_factor

    total_penalty = (
        (w_rain * rain_p)
        + (w_wind * wind_p)
        + (w_temp * temp_p)
        + (w_vis * vis_p)
        + (w_gust * gust_p)
    )

    # Sunshine bonus for outdoor (people enjoy sunny outdoor activities more)
    sun_bonus = 0.1 if (is_sunny and attraction_type == "outdoor") else 0.0

    if attraction_type == "indoor":
        # For indoor, we want high penalty weather to result in a HIGH score
        # (People want to go inside when it's raining/cold/foggy)
        return min(1.0, 0.4 + (0.6 * total_penalty))
    elif attraction_type == "outdoor":
        return max(0, min(1.0, (1 - total_penalty) + sun_bonus))
    else:
        # mixed
        return 1 - (0.5 * total_penalty)


def attach_weather_scores(candidates, location, month, weather_override=None):
    """
    Attach weather scores to all candidate locations.

    Parameters:
    - candidates: DataFrame of candidate locations
    - location: Current location (to get weather data)
    - month: Current month (1-12) for seasonal weighting
    - weather_override: Optional dict with manual weather data. If None, fetches from KNMI.
                       Expected keys: Temperature_C, Rain_mm, Wind_kmh, Visibility_m, Gust_kmh, Is_Sunny
    """
    # Use override if provided, otherwise fetch from KNMI
    if weather_override is not None:
        weather = {
            "Temperature_C": weather_override.get("Temperature_C", 15.0),
            "Rain_mm": weather_override.get("Rain_mm", 0.0),
            "Wind_kmh": weather_override.get("Wind_kmh", 3.0),
            "Visibility_m": weather_override.get("Visibility_m", 10000),
            "Gust_kmh": weather_override.get(
                "Gust_kmh", weather_override.get("Wind_kmh", 3.0)
            ),
            "Is_Sunny": weather_override.get("Is_Sunny", False),
            "Is_Raining": weather_override.get("Rain_mm", 0) > 0.5,
            "Is_Windy": weather_override.get("Wind_kmh", 0) > 20,
            "Source": "Manual Override",
        }
    else:
        weather = get_live_weather_knmi(location=location)

    scores = []

    for _, row in candidates.iterrows():
        loc = row["LOCATIE"]

        loc_type = (
            df[df["LOCATIE"] == loc]["Venue_Type"].iloc[0]
            if not df[df["LOCATIE"] == loc].empty
            else "indoor"
        ).lower()

        s = compute_weather_score(weather, loc_type, month)
        scores.append(s)

    candidates["weather_score"] = scores

    # Add weather classifications for display
    candidates["Rain_Level"] = classify_rain(weather["Rain_mm"])
    candidates["Wind_Level"] = classify_wind(weather["Wind_kmh"])
    candidates["Temp_Level"] = classify_temperature(weather["Temperature_C"])
    candidates["Visibility_Level"] = classify_visibility(
        weather.get("Visibility_m", 10000)
    )
    candidates["Gust_Level"] = classify_gusts(
        weather.get("Gust_kmh", weather["Wind_kmh"])
    )
    candidates["Is_Sunny"] = weather.get("Is_Sunny", False)

    return candidates


# %%
def build_similarity():
    mat = transition_prob.pivot(
        index="LOCATIE", columns="Next_Location", values="prob"
    ).fillna(0)
    sims = cosine_similarity(mat)
    return pd.DataFrame(sims, index=mat.index, columns=mat.index)


similarity_matrix = build_similarity()


# %%
def mmr_rerank(candidates, k=5, lambda_div=0.7):
    candidates = candidates.copy()
    selected = []

    while len(selected) < k and not candidates.empty:
        if not selected:
            choice = candidates.iloc[0]
            selected.append(choice)
            candidates = candidates.iloc[1:]
            continue

        scores = []
        for _, row in candidates.iterrows():
            sim = max([similarity_matrix.loc[row.LOCATIE, s.LOCATIE] for s in selected])
            mmr = lambda_div * row["FinalScore"] - (1 - lambda_div) * sim
            scores.append(mmr)

        candidates.loc[:, "mmr"] = scores
        best = candidates.sort_values("mmr", ascending=False).iloc[0]
        selected.append(best)
        candidates = candidates.drop(best.name)

    return pd.DataFrame(selected)


# %% [markdown]
# ## Algorithm

# %%

# If you don't already have these counters defined elsewhere, define them once:
try:
    rec_counts
except NameError:
    rec_counts = defaultdict(int)

try:
    assigned_counts
except NameError:
    assigned_counts = defaultdict(int)

try:
    district_hour_counts
except NameError:
    district_hour_counts = defaultdict(int)


def recommend(
    start_loc,
    hour=datetime.now().hour,
    # base weights
    w_rel=0.6,
    w_nov=0.2,
    w_time=0.2,
    w_weather=0.2,
    # ranking / diversity
    k=5,
    diversity_lambda=0.7,
    # practicality
    travel_mode="walk",  # "walk" | "bike" | "transit"
    w_dist=0.0,  # optional soft distance penalty
    # popularity controls
    top_pct=0.10,  # hard filter: remove top X% most popular
    w_pop=0.25,  # soft popularity penalty
    # load balancing (location-level)
    w_load=0.15,  # penalize repeated recommendations (session)
    # expected crowd controls (using your relative pressure)
    w_pressure=0.20,  # district×hour relative pressure penalty (pressure_capped)
    # hour-based throttling (prevents "everyone at 12:00 goes to same place")
    cap_min=5,  # minimum allowed "recommendation capacity" per loc per hour
    cap_scale=30,  # extra capacity when time_score is high (quiet)
    w_cap=0.60,  # penalty strength as loc/hour approaches cap
    # optional district-hour throttling (stronger city-level spreading)
    w_dcap=0.10,  # district-hour load penalty (log)
    # optional: pass in your own counters (streamlit session_state etc.)
    counts=None,
    counts_loc_hour=None,
    counts_dist_hour=None,
    # weather override (for manual weather scenarios from dashboard)
    weather_override=None,
):
    """
    Returns a dataframe of recommendations with clickable Google Maps links.

    Includes:
    - base score (relevance + novelty + time + weather)
    - distance cap by travel_mode + optional distance penalty
    - popularity guardrail (hard) + popularity penalty (soft)
    - district×hour relative pressure penalty (pressure_capped) if available
    - session load balancing (rec_count)
    - loc×hour throttling (cap) using time_score + assigned_counts
    - optional district×hour load balancing (log penalty)
    """

    # wire counters
    if counts is None:
        counts = rec_counts
    if counts_loc_hour is None:
        counts_loc_hour = assigned_counts
    if counts_dist_hour is None:
        counts_dist_hour = district_hour_counts

    current_month = datetime.now().month

    # -----------------------
    # relevance (hybrid: direct transitions + similarity fallback)
    # -----------------------
    rel = hybrid_relevance_score(start_loc, alpha=0.6)

    # -----------------------
    # other scores
    # -----------------------
    nov = novelty_score()
    tm = time_score(hour)  # must provide LOCATIE, time_score
    ven = df[["LOCATIE", "Venue_Type"]].drop_duplicates()

    trans_prob_filtered = transition_prob[transition_prob["LOCATIE"] == start_loc][
        ["Next_Location", "prob"]
    ].rename(columns={"Next_Location": "LOCATIE"})

    # -----------------------
    # candidates
    # -----------------------
    cand = (
        rel.merge(nov, on="LOCATIE", how="left")
        .merge(tm, on="LOCATIE", how="left")
        .merge(ven, on="LOCATIE", how="left")
    )

    # attach popularity
    cand = cand.merge(popularity[["LOCATIE", "pop_norm"]], on="LOCATIE", how="left")
    cand["pop_norm"] = cand["pop_norm"].fillna(0)

    # attach weather
    cand = attach_weather_scores(
        cand, location=start_loc, month=current_month, weather_override=weather_override
    )

    # -----------------------
    # practicality: distance cap
    # -----------------------
    origin_row = coords[coords["LOCATIE"] == start_loc].head(1)
    if not origin_row.empty:
        o_lat = float(origin_row["Latitude"].iloc[0])
        o_lon = float(origin_row["Longitude"].iloc[0])

        if "Latitude" not in cand.columns or "Longitude" not in cand.columns:
            cand = cand.merge(coords, on="LOCATIE", how="left")

        cand["dist_km"] = haversine_km(
            o_lat, o_lon, cand["Latitude"], cand["Longitude"]
        )

        caps = {"walk": 2.0, "bike": 5.0, "transit": 10.0}
        max_km = caps.get(travel_mode, 2.0)
        cand = cand[cand["dist_km"] <= max_km].copy()
    else:
        cand["dist_km"] = np.nan

    # -----------------------
    # popularity guardrail (hard)
    # -----------------------
    if top_pct and top_pct > 0:
        thr = popularity["pop_norm"].quantile(1 - top_pct)
        cand = cand[cand["pop_norm"] <= thr].copy()

    # -----------------------
    # base score
    # -----------------------
    cand["FinalScore"] = (
        w_rel * cand["relevance"]
        + w_nov * cand["novelty"]
        + w_time * cand["time_score"]
        + w_weather * cand["weather_score"]
    )

    # popularity penalty (soft)
    if w_pop and w_pop != 0:
        cand["FinalScore"] = cand["FinalScore"] - w_pop * cand["pop_norm"]

    # optional distance penalty (soft)
    if w_dist and "dist_km" in cand.columns:
        cand["FinalScore"] = cand["FinalScore"] - w_dist * cand["dist_km"].fillna(0)

    # -----------------------
    # district × hour relative pressure (pressure_capped)
    # -----------------------
    # only if loc2dist + pressure_lookup exist
    if (
        ("loc2dist" in globals())
        and (loc2dist is not None)
        and ("pressure_lookup" in globals())
    ):
        cand = cand.merge(loc2dist, on="LOCATIE", how="left")

        cand["pressure_capped"] = cand["STADSDEEL"].map(
            lambda d: pressure_lookup.get((d, hour), np.nan)
        )

        # neutral fallback: 1.0 means "normal"
        cand["pressure_capped"] = cand["pressure_capped"].fillna(1.0)

        # penalize high-pressure districts
        cand["FinalScore"] = cand["FinalScore"] - w_pressure * cand["pressure_capped"]
    else:
        cand["pressure_capped"] = np.nan

    # -----------------------
    # loc × hour throttling (cap) using time_score + assigned_so_far
    # -----------------------
    # cap grows when time_score is high (quiet)
    # penalty grows as assigned/cap increases
    cand["cap"] = (
        (cap_min + cap_scale * cand["time_score"].fillna(0.5))
        .clip(lower=1)
        .astype(float)
    )
    cand["assigned_so_far"] = (
        cand["LOCATIE"]
        .map(lambda loc: counts_loc_hour.get((loc, hour), 0))
        .fillna(0)
        .astype(int)
    )

    fill = cand["assigned_so_far"] / cand["cap"].replace(0, 1)
    cand["FinalScore"] = cand["FinalScore"] - w_cap * (fill**2)

    # -----------------------
    # session load balancing (location)
    # -----------------------
    cand["rec_count"] = (
        cand["LOCATIE"].map(lambda x: counts.get(x, 0)).fillna(0).astype(int)
    )
    cand["FinalScore"] = cand["FinalScore"] - w_load * np.log1p(cand["rec_count"])

    # -----------------------
    # optional district-hour load balancing
    # -----------------------
    if "STADSDEEL" in cand.columns and w_dcap and w_dcap != 0:
        cand["dist_hour_count"] = (
            cand["STADSDEEL"]
            .map(lambda d: counts_dist_hour.get((d, hour), 0))
            .fillna(0)
            .astype(int)
        )
        cand["FinalScore"] = cand["FinalScore"] - w_dcap * np.log1p(
            cand["dist_hour_count"]
        )
    else:
        cand["dist_hour_count"] = 0

    # sort + diversity rerank
    cand = cand.sort_values("FinalScore", ascending=False)
    ranked = mmr_rerank(cand, k=k, lambda_div=diversity_lambda)

    # -----------------------
    # score normalization (0-100 scale for interpretability)
    # -----------------------
    # This makes the output more intuitive without changing rankings
    score_min = ranked["FinalScore"].min()
    score_max = ranked["FinalScore"].max()
    if score_max > score_min:
        ranked["NormalizedScore"] = (
            (ranked["FinalScore"] - score_min) / (score_max - score_min) * 100
        ).round(1)
    else:
        ranked["NormalizedScore"] = 50.0  # Default when all scores are equal
    ranked["NormalizedScore"] = ranked["NormalizedScore"].clip(0, 100)  # Ensure bounds

    # -----------------------
    # update counters AFTER final selection
    # -----------------------
    for loc in ranked["LOCATIE"].tolist():
        counts[loc] += 1
        counts_loc_hour[(loc, hour)] += 1

    if "STADSDEEL" in ranked.columns:
        for d in ranked["STADSDEEL"].dropna().tolist():
            counts_dist_hour[(d, hour)] += 1

    # merge transition prob for info
    result = ranked.merge(trans_prob_filtered, on="LOCATIE", how="left")

    # -----------------------
    # google maps link
    # -----------------------
    origin_row2 = coords[coords["LOCATIE"] == start_loc].head(1)
    if not origin_row2.empty:
        o_lat2 = float(origin_row2["Latitude"].iloc[0])
        o_lon2 = float(origin_row2["Longitude"].iloc[0])

        if "Latitude" not in result.columns or "Longitude" not in result.columns:
            result = result.merge(coords, on="LOCATIE", how="left")

        mode_map = {"walk": "walking", "bike": "bicycling", "transit": "transit"}
        gm_mode = mode_map.get(travel_mode, "walking")

        result["gmaps_link"] = result.apply(
            lambda r: (
                gmaps_directions_link(
                    o_lat2, o_lon2, r["Latitude"], r["Longitude"], mode=gm_mode
                )
                if pd.notna(r.get("Latitude")) and pd.notna(r.get("Longitude"))
                else None
            ),
            axis=1,
        )
    else:
        result["gmaps_link"] = None

    result["maps"] = result["gmaps_link"].apply(
        lambda x: (
            f'<a href="{x}" target="_blank">open in maps</a>' if pd.notna(x) else ""
        )
    )

    # output columns (keep everything you need for debugging + report)
    # NormalizedScore added for interpretability (0-100 scale)
    cols = [
        "LOCATIE",
        "NormalizedScore",
        "FinalScore",
        "relevance",
        "novelty",
        "time_score",
        "weather_score",
        "pop_norm",
        "dist_km",
        "pressure_capped",
        "cap",
        "assigned_so_far",
        "rec_count",
        "dist_hour_count",
        "prob",
        "Venue_Type",
        "maps",
    ]
    return result[cols]


if __name__ == "__main__":
    # %%
    recommend("Rijksmuseum", hour=12, travel_mode="walk")[
        ["LOCATIE", "FinalScore", "pressure_capped", "rec_count", "maps"]
    ].head(10)

    # %%
    cols = [
        "LOCATIE",
        "FinalScore",
        "relevance",
        "novelty",
        "time_score",
        "weather_score",
        "pop_norm",
        "pressure_capped",
        "dist_km",
        "cap",
        "assigned_so_far",
        "rec_count",
        "prob",
        "Venue_Type",
        "maps",
    ]

    # %%
    out = recommend("Rijksmuseum", hour=12, travel_mode="walk").sort_values(
        "FinalScore", ascending=False
    )
    out[[c for c in cols if c in out.columns]].head(10)

    # %%
    out = recommend("Rijksmuseum", hour=12, travel_mode="walk").sort_values(
        "FinalScore", ascending=False
    )
    out[[c for c in cols if c in out.columns]].head(10)

    # %%
    recommend("Rijksmuseum", hour=12, travel_mode="walk")[
        ["LOCATIE", "FinalScore", "pressure_capped", "rec_count", "maps"]
    ].head(10)

    # %%
    recommend("Rijksmuseum", hour=12, travel_mode="walk")[
        ["LOCATIE", "FinalScore", "pressure_capped", "rec_count", "maps"]
    ].head(10)

    # %%
    recommend("Rijksmuseum", hour=12, travel_mode="walk")[
        ["LOCATIE", "FinalScore", "pressure_capped", "rec_count", "maps"]
    ].head(10)

    # %%
    recommend(
        start_loc="Rijksmuseum",
        # hour=,         # User-specific
        # month=,        # User-specific
        # day=,          # User-specific
        w_rel=0.8,  # Enjoyment/transition relevance
        w_nov=0.2,  # Novelty
        w_time=0.8,  # Time avoidance (influence)
        w_weather=0.7,  # Weather suitability
        # diversity_lambda=,  # User-specific
        travel_mode="walk",  # Method of traveling
        # radius_km=50.0,  # Locations within radius
        k=5,  # Amount of recommendations
    )

    # %% [markdown]
    # ## Recommendated Routes

    # %% [markdown]
    # #### Fastest Routes (Google)

    # %%
    ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"

    # Map user-friendly labels -> Routes API travelMode values
    MODE_MAP = {
        "driving": "DRIVE",
        "walking": "WALK",
        "bicycle": "BICYCLE",
        "transit": "TRANSIT",
    }

    def compute_route_routes_api(
        api_key, origin_latlon, dest_latlon, travel_mode="DRIVE"
    ):
        """
        Calls Google Routes API (New): directions/v2:computeRoutes
        Returns (duration_text, distance_text, encoded_polyline)
        """
        o_lat, o_lon = origin_latlon
        d_lat, d_lon = dest_latlon

        body = {
            "origin": {
                "location": {
                    "latLng": {"latitude": float(o_lat), "longitude": float(o_lon)}
                }
            },
            "destination": {
                "location": {
                    "latLng": {"latitude": float(d_lat), "longitude": float(d_lon)}
                }
            },
            "travelMode": travel_mode,
            "computeAlternativeRoutes": False,
        }

        # Traffic-aware routing preference only makes sense for driving
        if travel_mode == "DRIVE":
            body["routingPreference"] = "TRAFFIC_AWARE"

        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
            # Field mask keeps response small and (often) required
            "X-Goog-FieldMask": "routes.duration,routes.distanceMeters,routes.polyline.encodedPolyline",
        }

        resp = requests.post(ROUTES_URL, json=body, headers=headers, timeout=20)
        if resp.status_code != 200:
            raise RuntimeError(f"{resp.status_code}: {resp.text}")

        data = resp.json()
        routes = data.get("routes", [])
        if not routes:
            return None, None, None

        r0 = routes[0]
        duration_raw = r0.get("duration")  # often like "1532s"
        distance_m = r0.get("distanceMeters")
        encoded = (r0.get("polyline") or {}).get("encodedPolyline")

        # friendly formatting
        duration_text = duration_raw
        if isinstance(duration_raw, str) and duration_raw.endswith("s"):
            try:
                mins = round(int(duration_raw[:-1]) / 60)
                duration_text = f"{mins} min"
            except Exception:
                pass

        distance_text = (
            f"{round(distance_m / 1000, 2)} km"
            if isinstance(distance_m, (int, float))
            else None
        )

        return duration_text, distance_text, encoded

    def plot_recommendation_route(start_loc, mode_label="driving"):
        if not gm_key_manager.api_key:
            print("❌ missing google maps api key")
            return None

        travel_mode = MODE_MAP.get(mode_label, "DRIVE")

        # get recommendations (your existing function)
        next_locs = recommend(start_loc)

        # origin coords
        current_row = df[df["LOCATIE"] == start_loc].iloc[0]
        start_coords = (current_row["Latitude"], current_row["Longitude"])

        # folium map
        m = folium.Map(location=start_coords, zoom_start=13, tiles="OpenStreetMap")

        folium.Marker(
            location=start_coords,
            popup=f"START: {start_loc}",
            icon=folium.Icon(color="blue", icon="info-sign"),
        ).add_to(m)

        for _, row in next_locs.iterrows():
            loc_name = row["LOCATIE"]

            try:
                target_row = df[df["LOCATIE"] == loc_name].iloc[0]
                target_coords = (target_row["Latitude"], target_row["Longitude"])

                duration, distance, encoded_line = compute_route_routes_api(
                    api_key=gm_key_manager.api_key,
                    origin_latlon=start_coords,
                    dest_latlon=target_coords,
                    travel_mode=travel_mode,
                )

                if not encoded_line:
                    print(f"no route for {loc_name}")
                    continue

                decoded_path = polyline.decode(encoded_line)

                folium.PolyLine(
                    locations=decoded_path,
                    color="red",
                    weight=4,
                    opacity=0.7,
                    tooltip=f"{loc_name}: {duration} ({distance})",
                ).add_to(m)

                folium.Marker(
                    location=target_coords,
                    popup=f"<b>{loc_name}</b><br>{mode_label}<br>{duration}<br>{distance}",
                    icon=folium.Icon(color="green", icon="star"),
                ).add_to(m)

            except Exception as e:
                print(f"skipping {loc_name}: {e}")
                continue

        return m

    # ---------------- UI ----------------

    all_locations = sorted(df["LOCATIE"].unique().tolist())

    location_search = widgets.Combobox(
        placeholder="where are you now?",
        options=all_locations,
        description="location:",
        ensure_option=True,
        layout=widgets.Layout(width="400px"),
    )

    mode_dropdown = widgets.Dropdown(
        options=list(MODE_MAP.keys()),
        value="driving",
        description="mode:",
        layout=widgets.Layout(width="250px"),
    )

    route_button = widgets.Button(
        description="get recommendations", button_style="primary", icon="search"
    )

    output_area = widgets.Output()

    def on_button_clicked(b):
        with output_area:
            clear_output(wait=True)
            user_input = location_search.value
            mode_label = mode_dropdown.value

            if not user_input:
                print("please select a location")
                return

            print(f"📍 current location set to: {user_input}")
            print(f"🧭 travel mode: {mode_label}")
            print("🔍 calculating routes to recommendations...")

            final_map = plot_recommendation_route(user_input, mode_label=mode_label)
            if final_map:
                display(final_map)

    route_button.on_click(on_button_clicked)

    display(location_search, mode_dropdown, route_button, output_area)
