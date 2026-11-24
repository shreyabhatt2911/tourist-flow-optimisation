import logging

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium

from tourist_flow import config
from tourist_flow import weather as tf_weather
from tourist_flow.data import DataError, build_city_data, load_visits
from tourist_flow.recommend import recommend

logger = logging.getLogger(__name__)

# Filled in by _init_city() right after st.set_page_config (see below).
CITY = None
ALGO_AVAILABLE = False
ALGO_ERROR = None

# Optional: only needed for the Google Maps view. Read from the environment,
# a .env file or Streamlit secrets (see tourist_flow/config.py).
GOOGLE_MAPS_KEY = config.get_google_maps_api_key()


@st.cache_resource(show_spinner="Loading visit data...")
def _load_visits():
    return load_visits()


@st.cache_resource(show_spinner="Loading visit data...")
def _load_city():
    """Load the visits and precompute all lookups once per server process."""
    return build_city_data(_load_visits())


@st.cache_resource(show_spinner="Fitting the crowding model...")
def _load_fitted():
    """Choice model, dwell, capacity and forecast for the priced method (fitted on the training period)."""
    from tourist_flow.eval.crowding import MIN_CAPACITY
    from tourist_flow.eval.fit import fit
    from tourist_flow.eval.run import SAMPLE_MIN_CAPACITY

    is_sample = config.get_data_path().resolve() == config.DEFAULT_DATA_PATH.resolve()
    return fit(_load_visits(), min_capacity=SAMPLE_MIN_CAPACITY if is_sample else MIN_CAPACITY)


def _fitted_or_none():
    try:
        return _load_fitted()
    except (ValueError, DataError):
        logger.exception("The priced method is unavailable")
        return None


@st.cache_data(ttl=config.WEATHER_CACHE_TTL_S, show_spinner=False)
def _live_weather(lat, lon):
    """Latest KNMI weather, refreshed at most every few minutes."""
    return tf_weather.get_live_weather(lat, lon)


def _init_city():
    global CITY, ALGO_AVAILABLE, ALGO_ERROR
    try:
        CITY = _load_city()
        ALGO_AVAILABLE = True
    except DataError as exc:
        ALGO_ERROR = str(exc)


def _fraction(value):
    """Clamp a value to 0-1 for st.progress."""
    return float(min(max(value, 0.0), 1.0))


# --- UI Helpers ---

def get_crowd_status(time_score):
    """Returns emoji and label for crowd level."""
    if time_score > 0.7:
        return "🟢", "Quiet"
    elif time_score > 0.4:
        return "🟡", "Moderate"
    else:
        return "🔴", "Busy"


def get_weather_status(rain, wind, gust=None, is_sunny=False, visibility=10000):
    """Returns emoji and label for weather based on KNMI thresholds."""
    effective_gust = gust if gust is not None else wind

    if rain > 0.5:
        return "🌧️", "Rainy"
    elif visibility < 1000:
        return "🌫️", "Foggy"
    elif effective_gust > 40:
        return "🌬️", "Gusty"
    elif wind > 25:
        return "💨", "Windy"
    elif is_sunny:
        return "☀️", "Sunny"
    else:
        return "☁️", "Cloudy"


def estimate_travel_time(dist_km, mode="walk"):
    """Estimate travel time in minutes. Walk=12min/km, Bike=4min/km, Transit=3min/km."""
    speed_factors = {"walk": 12, "bike": 4, "transit": 3}
    factor = speed_factors.get(mode, 12)
    return int(dist_km * factor) if pd.notna(dist_km) else 5


def get_dominant_factor(scores, weights):
    """Find which factor contributes most to final score."""
    contributions = {}
    for factor, score in scores.items():
        weight = weights.get(factor, 0)
        contributions[factor] = score * weight

    dominant = max(contributions, key=contributions.get)
    return dominant, contributions[dominant]


# --- Data Helpers ---

def get_all_locations():
    """Get all unique locations."""
    if ALGO_AVAILABLE and CITY.visits is not None:
        return sorted(CITY.locations)
    return []


def get_crowd_pressure(hour):
    """Calculate crowd pressure for districts at a given hour."""
    if not ALGO_AVAILABLE or CITY.visits is None:
        return pd.DataFrame()
    
    # Get unique districts
    districts = list(CITY.districts)
    
    results = []
    for district in districts:
        pressure = CITY.pressure_lookup.get((district, hour), 0.0)
        load = int(pressure * 50)
        
        if pressure > 1.5:
            status = 'busy'
        elif pressure > 0.8:
            status = 'moderate'
        else:
            status = 'quiet'
        
        results.append({
            'District': district,
            'Pressure': pressure,
            'Load': load,
            'Status': status
        })
    
    return pd.DataFrame(results)


def get_location_crowd_data(hour):
    """Get crowd/traffic data for all locations at a given hour."""
    if not ALGO_AVAILABLE or CITY.time_profile is None:
        return pd.DataFrame()
    
    hour_data = CITY.time_profile[CITY.time_profile['HOUR'] == hour].copy()
    result = hour_data.merge(CITY.coords, on='LOCATIE', how='left')
    result = result.rename(columns={
        'Latitude': 'lat',
        'Longitude': 'lon',
        'traffic_norm': 'traffic_level'
    })
    
    if 'traffic_level' not in result.columns:
        result['traffic_level'] = 0.0
    result['traffic_level'] = result['traffic_level'].fillna(0.0)
    
    return result[['LOCATIE', 'lat', 'lon', 'traffic_level']].dropna(subset=['lat', 'lon'])


def get_busy_locations(hour, threshold=0.7):
    """Get locations that are busy at a given hour."""
    crowd_data = get_location_crowd_data(hour)
    return crowd_data[crowd_data['traffic_level'] >= threshold]


def get_quiet_locations(hour, threshold=0.3):
    """Get locations that are quiet at a given hour."""
    crowd_data = get_location_crowd_data(hour)
    return crowd_data[crowd_data['traffic_level'] <= threshold]


# --- Tab 1 Helpers ---

def get_hourly_pressure_trend():
    """Get avg city-wide pressure for each hour (0-23)."""
    if not ALGO_AVAILABLE or CITY.pressure_lookup is None:
        return pd.DataFrame({'Hour': range(24), 'Pressure': [0.0]*24, 'Load': [0]*24})
    
    results = []
    districts = list(CITY.districts)
    
    for hour in range(24):
        pressures = []
        for district in districts:
            p = CITY.pressure_lookup.get((district, hour), 0.0)
            pressures.append(p)
        
        avg_pressure = np.mean(pressures) if pressures else 1.0
        results.append({
            'Hour': hour,
            'Pressure': avg_pressure,
            'Load': int(avg_pressure * 50)
        })
    
    return pd.DataFrame(results)


def get_city_metrics(hour):
    """Calculate city-wide KPIs for dashboard header."""
    if not ALGO_AVAILABLE:
        return {
            'city_load': 0,
            'busiest_district': "—",
            'peak_hour': 14,
            'hours_to_peak': 0,
            'vs_historical': "—"
        }

    crowd_data = get_crowd_pressure(hour)
    city_load = int(crowd_data['Load'].mean()) if not crowd_data.empty else 0

    if not crowd_data.empty:
        busiest_idx = crowd_data['Pressure'].idxmax()
        busiest_district = crowd_data.loc[busiest_idx, 'District']
    else:
        busiest_district = "—"

    trend_data = get_hourly_pressure_trend()
    if not trend_data.empty:
        peak_idx = trend_data['Pressure'].idxmax()
        peak_hour = int(trend_data.loc[peak_idx, 'Hour'])
    else:
        peak_hour = 14

    hours_to_peak = peak_hour - hour if peak_hour > hour else 0

    if not trend_data.empty:
        daily_avg = trend_data['Pressure'].mean()
        current_pressure = trend_data[trend_data['Hour'] == hour]['Pressure'].values
        if len(current_pressure) > 0 and daily_avg > 0:
            pct_diff = ((current_pressure[0] - daily_avg) / daily_avg) * 100
            if pct_diff > 0:
                vs_historical = f"+{pct_diff:.0f}%"
            else:
                vs_historical = f"{pct_diff:.0f}%"
        else:
            vs_historical = "—"
    else:
        vs_historical = "—"
    
    return {
        'city_load': city_load,
        'busiest_district': busiest_district,
        'peak_hour': peak_hour,
        'hours_to_peak': hours_to_peak,
        'vs_historical': vs_historical
    }


def get_top_locations_in_district(district, hour, n=3):
    """Get n busiest locations in a district."""
    if not ALGO_AVAILABLE or CITY.visits is None or CITY.time_profile is None:
        return []

    district_locs = CITY.locations_by_district.get(district, ())
    traffic_data = []
    for loc in district_locs:
        loc_data = CITY.time_profile[
            (CITY.time_profile['LOCATIE'] == loc) &
            (CITY.time_profile['HOUR'] == hour)
        ]
        if len(loc_data) > 0 and 'traffic_norm' in loc_data.columns:
            traffic = loc_data['traffic_norm'].values[0]
            traffic_data.append({
                'location': loc,
                'traffic': traffic,
                'load_pct': int(traffic * 100)
            })

    if not traffic_data:
        return []

    traffic_df = pd.DataFrame(traffic_data)
    top_n = traffic_df.nlargest(n, 'traffic')
    return [(row['location'], row['load_pct']) for _, row in top_n.iterrows()]


def get_all_locations_in_district(district, hour):
    """Get all locations in a district, sorted by traffic."""
    if not ALGO_AVAILABLE or CITY.visits is None or CITY.time_profile is None:
        return []

    district_locs = CITY.locations_by_district.get(district, ())
    traffic_data = []
    for loc in district_locs:
        loc_data = CITY.time_profile[
            (CITY.time_profile['LOCATIE'] == loc) &
            (CITY.time_profile['HOUR'] == hour)
        ]
        if len(loc_data) > 0 and 'traffic_norm' in loc_data.columns:
            traffic = loc_data['traffic_norm'].values[0]
            traffic_data.append({
                'location': loc,
                'traffic': traffic,
                'load_pct': int(traffic * 100)
            })

    if not traffic_data:
        return []

    traffic_df = pd.DataFrame(traffic_data)
    traffic_df = traffic_df.sort_values('traffic', ascending=False)
    return [(row['location'], row['load_pct']) for _, row in traffic_df.iterrows()]


def get_district_trend(district, hour):
    """Compare current vs previous hour to get trend direction."""
    if not ALGO_AVAILABLE:
        return "→", "Stable"
    
    current = get_crowd_pressure(hour)
    previous = get_crowd_pressure(max(0, hour - 1))
    
    curr_pressure = current[current['District'] == district]['Pressure'].values
    prev_pressure = previous[previous['District'] == district]['Pressure'].values
    
    if len(curr_pressure) == 0 or len(prev_pressure) == 0:
        return "→", "Stable"
    
    diff = curr_pressure[0] - prev_pressure[0]
    if diff > 0.1:
        return "↑", "Rising"
    elif diff < -0.1:
        return "↓", "Declining"
    else:
        return "→", "Stable"


def find_peak_hours(trend_df, threshold=0.9):
    """Find hours where pressure exceeds threshold of max."""
    if trend_df.empty:
        return [14, 15, 16]
    
    max_pressure = trend_df['Pressure'].max()
    cutoff = max_pressure * threshold
    peak_hours = trend_df[trend_df['Pressure'] >= cutoff]['Hour'].tolist()
    return peak_hours if peak_hours else [14]


def get_swap_recommendations(start_loc, hour=14, k=5, travel_mode="walk",
                              hidden_gems_pct=25, avoid_busy_pct=50, mix_variety_pct=50,
                              weather_override=None, method="priced"):
    """Get swap recommendations based on user preferences."""
    if not ALGO_AVAILABLE:
        return pd.DataFrame()
    fitted = _fitted_or_none() if method == "priced" else None
    if method == "priced" and fitted is None:
        method = "legacy"

    # Calculate weights from slider percentages
    w_weather = 0.20
    gems_weight = (hidden_gems_pct / 100) * 0.35
    busy_weight = (avoid_busy_pct / 100) * 0.35
    combined_influence = (hidden_gems_pct + avoid_busy_pct) / 200
    w_rel = 0.40 - (combined_influence * 0.25)
    w_nov = 0.10 + gems_weight
    w_time = 0.10 + busy_weight

    # Normalize weights
    total = w_rel + w_nov + w_time + w_weather
    w_rel = w_rel / total
    w_nov = w_nov / total
    w_time = w_time / total
    w_weather = w_weather / total

    diversity_lambda = 0.9 - (mix_variety_pct / 100) * 0.6

    # In live mode the sidebar stores the current KNMI weather in the session.
    if weather_override is None:
        weather_override = st.session_state.get('live_weather_data') or None

    try:
        result = recommend(
            CITY,
            start_loc=start_loc,
            hour=hour,
            month=config.now_local().month,
            w_rel=w_rel,
            w_nov=w_nov,
            w_time=w_time,
            w_weather=w_weather,
            k=k,
            diversity_lambda=diversity_lambda,
            travel_mode=travel_mode,
            weather_override=weather_override,
            method=method,
            fitted=fitted,
        )
        
        reasons = []
        for _, row in result.iterrows():
            if method == "priced":
                ratio = row.get('load_ratio', 0)
                reason = ("Usually quiet at this hour" if ratio < 0.5 else
                          "Some room left at this hour" if ratio < 0.9 else "Busy: ranked down by its crowding price")
                reasons.append(reason)
                continue
            if row.get('novelty', 0) > 0.7:
                reason = "Hidden gem - rarely visited!"
            elif row.get('time_score', 0) > 0.7:
                reason = "Quiet right now"
            elif row.get('weather_score', 0) > 0.7:
                reason = "Great for current weather"
            else:
                reason = "Great alternative nearby"
            reasons.append(reason)
        
        result['reason'] = reasons
        return result
        
    except Exception:
        logger.exception("Recommendation failed for %s", start_loc)
        return pd.DataFrame()


def get_impact_metrics(adoption_rate):
    """Calculate impact metrics based on adoption rate."""
    max_potential = 25
    avg_reduction = (adoption_rate / 100) * max_potential

    if ALGO_AVAILABLE and CITY.visits is not None:
        total_transactions = CITY.n_visits
        date_range = (CITY.date_max - CITY.date_min).days
        if date_range > 0:
            avg_daily_visitors = total_transactions / date_range
        else:
            avg_daily_visitors = 5000

        tourists_redirected = int(avg_daily_visitors * (adoption_rate / 100) * 0.3)

        district_counts = CITY.district_visits
        if not district_counts.empty:
            top_improved = district_counts.idxmax()
        else:
            top_improved = "Centrum"
    else:
        avg_daily_visitors = 5000
        tourists_redirected = int(5000 * (adoption_rate / 100) * 0.3)
        top_improved = "Centrum"

    return {
        'avg_reduction': avg_reduction,
        'max_potential': max_potential,
        'tourists_redirected': tourists_redirected,
        'top_improved': top_improved,
        'avg_daily_visitors': int(avg_daily_visitors)
    }


def get_district_comparison(hour, adoption_rate):
    """Get before/after comparison by district. Max reduction = 35% of current load."""
    crowd_data = get_crowd_pressure(hour)
    
    results = []
    for _, row in crowd_data.iterrows():
        before = row['Load']
        
        max_reduction = before * 0.35
        actual_reduction = max_reduction * (adoption_rate / 100)
        
        after = max(before - actual_reduction, 0)
        
        if before >= 75:
            status_before = "Over Capacity"
        elif before >= 50:
            status_before = "Busy"
        else:
            status_before = "Normal"
            
        if after >= 75:
            status_after = "Over Capacity"
        elif after >= 50:
            status_after = "Busy"
        else:
            status_after = "Normal"
        
        results.append({
            'District': row['District'],
            'Before': before,
            'After': after,
            'Status_Before': status_before,
            'Status_After': status_after
        })
    
    return pd.DataFrame(results)


def get_enhanced_impact_metrics(hour, adoption_rate):
    """Calculate enhanced impact metrics for Tab 4 Impact Intelligence Center.

    Returns crowd relief focused metrics for city officials.
    """
    base_metrics = get_impact_metrics(adoption_rate)
    comparison = get_district_comparison(hour, adoption_rate)

    # Count districts that improved (crossed a threshold)
    districts_improved = 0
    overcrowded_resolved = 0

    for _, row in comparison.iterrows():
        if row['After'] < row['Before']:
            districts_improved += 1
        # Check if crossed from Over Capacity to something better
        if row['Status_Before'] == "Over Capacity" and row['Status_After'] != "Over Capacity":
            overcrowded_resolved += 1

    # Get quiet locations that would benefit
    quiet_locs = get_quiet_locations(hour, threshold=0.3)
    quiet_spots_boosted = len(quiet_locs)

    return {
        'avg_reduction': base_metrics['avg_reduction'],
        'tourists_redirected': base_metrics['tourists_redirected'],
        'top_improved': base_metrics['top_improved'],
        'districts_improved': districts_improved,
        'total_districts': len(comparison),
        'overcrowded_resolved': overcrowded_resolved,
        'quiet_spots_boosted': quiet_spots_boosted
    }


def get_capacity_status(capacity_pct):
    """Return status label and color for a given capacity percentage."""
    if capacity_pct >= 75:
        return "Over Capacity", "red"
    elif capacity_pct >= 50:
        return "Busy", "orange"
    else:
        return "Comfortable", "green"


# Page config
st.set_page_config(page_title="Amsterdam Tourist Flow", layout="wide", page_icon="🗺️")
_init_city()
if not ALGO_AVAILABLE:
    st.error(f"The visit data could not be loaded. {ALGO_ERROR}")

# --- Sidebar ---
st.sidebar.header("🎛️ Configuration")

# Time Selection
st.sidebar.markdown("### 🕐 Time Selection")

use_current_time = st.sidebar.toggle(
    "Use Current Time",
    value=True,
    key="global_use_current_time"
)

if use_current_time:
    global_hour = config.now_local().hour
    st.sidebar.caption(f"📍 Current time: {global_hour}:00")
else:
    global_hour = st.sidebar.slider(
        "Select hour",
        min_value=0,
        max_value=23,
        value=14,
        format="%d:00",
        key="global_hour_slider"
    )
st.session_state.global_selected_hour = global_hour

st.sidebar.divider()

st.sidebar.subheader("🚶 Visitor Mobility")
transport_mode = st.sidebar.selectbox(
    "Primary Transport Mode",
    options=["walk", "bike", "transit"],
    index=0,
    format_func=lambda x: {"walk": "🚶 Walking (~2km radius)", 
                           "bike": "🚴 Cycling (~5km radius)", 
                           "transit": "🚊 Public Transit (~10km radius)"}[x],
    help="Determines how far swap recommendations can be from the current location"
)

radius_info = {"walk": "2 km", "bike": "5 km", "transit": "10 km"}
st.sidebar.caption(f"📍 Recommendation radius: **{radius_info[transport_mode]}**")

st.sidebar.divider()

# Weather Control
st.sidebar.subheader("🌤️ Weather Control")

use_live_weather = st.sidebar.toggle(
    "📡 Use Live KNMI Data",
    value=True,
    help="Toggle OFF to test specific weather scenarios"
)

if use_live_weather:
    if ALGO_AVAILABLE:
        try:
            with st.spinner("Connecting to KNMI..."):
                weather_data = _live_weather(*config.CITY_CENTER)

            temp = weather_data.get("Temperature_C", 15)
            rain = weather_data.get("Rain_mm", 0)
            wind = weather_data.get("Wind_kmh", 5)
            visibility = weather_data.get("Visibility_m", 10000)
            gust = weather_data.get("Gust_kmh", wind)
            is_sunny = weather_data.get("Is_Sunny", False)
            source = weather_data.get("source", "Unknown")
            station = weather_data.get("KNMI_Station", "Unknown")

            if rain > 0.5:
                status, emoji = "Rainy", "🌧️"
            elif gust > 40:
                status, emoji = "Gusty", "🌬️"
            elif wind > 25:
                status, emoji = "Windy", "💨"
            elif visibility < 1000:
                status, emoji = "Foggy", "🌫️"
            elif is_sunny and temp > 15:
                status, emoji = "Sunny", "☀️"
            elif is_sunny:
                status, emoji = "Clear", "🌤️"
            elif temp < 5:
                status, emoji = "Cold", "❄️"
            else:
                status, emoji = "Cloudy", "☁️"

            st.sidebar.success(f"{emoji} **{status}** (Live)")
            vis_display = f"{visibility/1000:.1f} km" if visibility >= 1000 else f"{visibility:.0f} m"
            
            st.sidebar.markdown(f"""
            | | |
            |---|---|
            | 🌡️ **Temperature** | **{temp:.0f}°C** |
            | 🌧️ **Rain** | **{rain:.1f} mm/h** |
            | 💨 **Wind** | **{wind:.0f} km/h** |
            | 🌬️ **Gusts** | **{gust:.0f} km/h** |
            | 👁️ **Visibility** | **{vis_display}** |
            | ☀️ **Sunshine** | **{"Yes" if is_sunny else "No"}** |
            """)

            if source == tf_weather.SOURCE_FALLBACK:
                st.sidebar.warning("⚠️ Live weather unavailable - showing neutral conditions")
            else:
                st.sidebar.caption(f"📡 Source: KNMI Live (Stn {station})")

            st.session_state.live_weather_data = {
                "Temperature_C": temp,
                "Rain_mm": rain,
                "Wind_kmh": wind,
                "Visibility_m": visibility,
                "Gust_kmh": gust,
                "Is_Sunny": is_sunny,
                "Source": source
            }
            weather_params = None

        except Exception as e:
            st.sidebar.error(f"Weather System Error: {str(e)}")
            weather_params = None
    else:
        st.sidebar.warning("⚠️ Algorithm offline")
        weather_params = None

else:
    st.sidebar.info("🎮 **Scenario Builder**")
    presets = {
        "Custom": None,
        "☀️ Perfect Day": {"temp": 25, "rain": 0.0, "wind": 5, "visibility": 20000, "gust": 8, "sunny": True},
        "🌧️ Rainy Day":  {"temp": 12, "rain": 5.0, "wind": 15, "visibility": 5000, "gust": 25, "sunny": False},
        "🌫️ Foggy":      {"temp": 8, "rain": 0.0, "wind": 3, "visibility": 500, "gust": 5, "sunny": False},
        "💨 Stormy":     {"temp": 10, "rain": 15.0, "wind": 45, "visibility": 3000, "gust": 60, "sunny": False},
        "❄️ Winter":     {"temp": -2, "rain": 0.0, "wind": 10, "visibility": 15000, "gust": 20, "sunny": True},
    }

    slider_defaults = {'man_temp': 15, 'man_rain': 0.0, 'man_wind': 10,
                       'man_vis': 10000, 'man_gust': 15, 'man_sunny': False}
    for state_key, default in slider_defaults.items():
        st.session_state.setdefault(state_key, default)

    def _apply_weather_preset():
        """Copy a preset into the sliders once, when the preset is picked."""
        vals = presets.get(st.session_state.get('weather_preset'))
        if vals:
            st.session_state['man_temp'] = vals['temp']
            st.session_state['man_rain'] = vals['rain']
            st.session_state['man_wind'] = vals['wind']
            st.session_state['man_vis'] = vals['visibility']
            st.session_state['man_gust'] = vals['gust']
            st.session_state['man_sunny'] = vals['sunny']

    selected_scenario = st.sidebar.selectbox(
        "📋 Quick Preset", list(presets.keys()), key='weather_preset', on_change=_apply_weather_preset
    )

    manual_temp = st.sidebar.slider("🌡️ Temp (°C)", -5, 35, key='man_temp')
    manual_rain = st.sidebar.slider("🌧️ Rain (mm/h)", 0.0, 20.0, key='man_rain')
    manual_wind = st.sidebar.slider("💨 Wind (km/h)", 0, 60, key='man_wind')

    with st.sidebar.expander("🔬 Advanced Weather"):
        manual_vis = st.slider("👁️ Visibility (m)", 100, 20000, key='man_vis', step=500)
        manual_gust = st.slider("🌬️ Gusts (km/h)", 0, 80, key='man_gust')
        manual_sunny = st.toggle("☀️ Sunshine", key='man_sunny')

    weather_params = {
        "Temperature_C": manual_temp,
        "Rain_mm": manual_rain,
        "Wind_kmh": manual_wind,
        "Visibility_m": manual_vis,
        "Gust_kmh": manual_gust,
        "Is_Sunny": manual_sunny
    }

st.sidebar.divider()

# Algorithm Parameters
st.sidebar.subheader("⚙️ Algorithm Parameters")
method_label = st.sidebar.radio(
    "Recommendation method",
    options=["Priced (crowding prices)", "Legacy (weighted score)"],
    index=0,
    key="rec_method",
    help="**Priced**: ranks venues by how likely visitors are to go there minus a crowding price "
         "that rises once a venue-hour is forecast to pass 70-90% of its usual busy level. "
         "**Legacy**: the original weighted score; the sliders below only affect this method.",
)
rec_method = "priced" if method_label.startswith("Priced") else "legacy"
st.sidebar.caption("Adjust recommendation weights using percentage sliders")

slider_options = [0, 25, 50, 75, 100]

hidden_gems_pct = st.sidebar.select_slider(
    "🔍 Hidden Gems Preference",
    options=slider_options,
    value=25,
    format_func=lambda x: f"{x}%",
    help="""**How much to prioritize lesser-known locations:**
    
↗️ **Increasing (toward 100%):** Strongly favors off-the-beaten-path venues that few tourists visit. Great for authentic local experiences but may sacrifice convenience.

↙️ **Decreasing (toward 0%):** Recommends popular, well-known attractions. Better for first-time visitors who want iconic experiences."""
)

avoid_busy_pct = st.sidebar.select_slider(
    "⏰ Crowd Avoidance Priority",
    options=slider_options,
    value=50,
    format_func=lambda x: f"{x}%",
    help="""**How much to prioritize quieter time slots:**
    
↗️ **Increasing (toward 100%):** Strongly avoids peak hours and busy locations. May suggest less optimal times but ensures a calmer experience.

↙️ **Decreasing (toward 0%):** Ignores crowd levels when recommending. Good when visitors have fixed schedules and can't be flexible."""
)

mix_variety_pct = st.sidebar.select_slider(
    "🎨 Experience Diversity",
    options=slider_options,
    value=50,
    format_func=lambda x: f"{x}%",
    help="""**How diverse the recommendations should be:**
    
↗️ **Increasing (toward 100%):** Recommends a wide variety of different experience types (museums, parks, markets, etc.). Prevents clustering similar venues.

↙️ **Decreasing (toward 0%):** Focuses on venues similar to the starting location. Good when visitors have a specific interest (e.g., only art museums)."""
)

profile_summary = []
if hidden_gems_pct >= 50:
    profile_summary.append("Discovery-focused")
if avoid_busy_pct >= 50:
    profile_summary.append("Crowd-conscious")
if mix_variety_pct >= 50:
    profile_summary.append("Variety-seeking")
if not profile_summary:
    profile_summary = ["Mainstream preferences"]
st.sidebar.caption(f"Profile: {' • '.join(profile_summary)}")

st.sidebar.divider()

# Impact Modeling
st.sidebar.subheader("📊 Impact Modeling")

adoption_rate = st.sidebar.slider(
    "Tourist Adoption Rate",
    min_value=0,
    max_value=100,
    value=15,
    step=5,
    help="What percentage of tourists will follow recommendations? "
         "Model scenarios from 'What if 10% listen?' to 'What if 50% listen?'"
)
st.sidebar.caption(f"📈 Modeling: **{adoption_rate}%** adoption")

st.sidebar.divider()

st.session_state.preferences = {
    'method': rec_method,
    'transport_mode': transport_mode,
    'weather_override': weather_params,
    'hidden_gems_pct': hidden_gems_pct,
    'avoid_busy_pct': avoid_busy_pct,
    'mix_variety_pct': mix_variety_pct,
    'adoption_rate': adoption_rate
}

st.sidebar.caption("""
**📊 Data Source:**
1.9M City Card transactions (2022-2024)
""")
st.title("🗺️ Amsterdam Crowd Management Dashboard")
st.markdown("### Real-time visitor intelligence for proactive crowd management")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Real-Time Overview",
    "🔄 Redistribution Strategy",
    "🗺️ Crowd Map",
    "📈 Projected Impact"
])

# TAB 1
with tab1:
    st.header("📊 City-Wide Crowd Overview")
    st.caption("Real-time visitor distribution across Amsterdam for operational decision-making")

    selected_hour = st.session_state.get('global_selected_hour', config.now_local().hour)
    control_row = st.columns([1, 2])

    with control_row[0]:
        st.metric("🕐 Viewing", f"{selected_hour}:00")

    with control_row[1]:
        live_weather = st.session_state.get('live_weather_data', {})
        if live_weather:
            weather_emoji, weather_label = get_weather_status(
                live_weather.get('Rain_mm', 0),
                live_weather.get('Wind_kmh', 10),
                live_weather.get('Gust_kmh'),
                live_weather.get('Is_Sunny', False),
                live_weather.get('Visibility_m', 10000)
            )
            temp = live_weather.get('Temperature_C', 15)

            if live_weather.get('Rain_mm', 0) > 0.5:
                weather_impact = "Outdoor venues typically see reduced traffic"
            elif live_weather.get('Is_Sunny', False):
                weather_impact = "Great conditions for outdoor attractions"
            else:
                weather_impact = "Normal visitor patterns expected"
            
            st.info(f"{weather_emoji} **{weather_label}** ({temp:.0f}°C) — {weather_impact}")
        else:
            st.info("☁️ Weather data loading...")
    
    st.divider()
    
    if ALGO_AVAILABLE:
        try:
            metrics = get_city_metrics(selected_hour)
            metric_cols = st.columns(4)
            with metric_cols[0]:
                load_color = "🔴" if metrics['city_load'] > 70 else "🟡" if metrics['city_load'] > 40 else "🟢"
                st.metric(
                    f"{load_color} City Load",
                    f"{metrics['city_load']}%",
                    help="Average visitor load across all districts"
                )
            
            with metric_cols[1]:
                st.metric(
                    "🔥 Busiest District",
                    metrics['busiest_district'],
                    help="District with highest current pressure"
                )
            
            with metric_cols[2]:
                peak_display = f"{metrics['peak_hour']}:00"
                if metrics['hours_to_peak'] > 0:
                    delta_text = f"in {metrics['hours_to_peak']}h"
                elif metrics['hours_to_peak'] == 0 and selected_hour == metrics['peak_hour']:
                    delta_text = "NOW"
                else:
                    delta_text = "passed"
                st.metric(
                    "⏰ Peak Time",
                    peak_display,
                    delta=delta_text,
                    delta_color="inverse" if metrics['hours_to_peak'] > 0 else "off",
                    help="Expected busiest hour of the day"
                )
            
            with metric_cols[3]:
                vs_hist = metrics['vs_historical']
                delta_color = "inverse" if vs_hist.startswith("+") else "normal" if vs_hist.startswith("-") else "off"
                st.metric(
                    "📈 vs Daily Avg",
                    vs_hist,
                    help="How current hour compares to typical daily average"
                )
            
            st.divider()
            st.subheader("📈 Hourly Crowd Pattern")
            
            trend_data = get_hourly_pressure_trend()
            peak_hours = find_peak_hours(trend_data)
            
            if not trend_data.empty:
                # Create the line chart with Plotly
                fig = go.Figure()
                
                # Main trend line
                fig.add_trace(go.Scatter(
                    x=trend_data['Hour'],
                    y=trend_data['Load'],
                    mode='lines+markers',
                    name='Visitor Load',
                    line=dict(color='#1f77b4', width=3),
                    marker=dict(size=6),
                    fill='tozeroy',
                    fillcolor='rgba(31, 119, 180, 0.1)'
                ))
                
                # Highlight current hour with a vertical line
                fig.add_vline(
                    x=selected_hour,
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Now ({selected_hour}:00)",
                    annotation_position="top"
                )
                
                # Mark peak zone
                if peak_hours:
                    min_peak = min(peak_hours)
                    max_peak = max(peak_hours)
                    fig.add_vrect(
                        x0=min_peak - 0.5,
                        x1=max_peak + 0.5,
                        fillcolor="rgba(255, 0, 0, 0.1)",
                        line_width=0,
                        annotation_text="⚠️ Peak Zone",
                        annotation_position="top left"
                    )
                
                fig.update_layout(
                    xaxis_title="Hour of Day",
                    yaxis_title="Visitor Load (%)",
                    xaxis=dict(
                        tickmode='array',
                        tickvals=list(range(0, 24, 2)),
                        ticktext=[f"{h}:00" for h in range(0, 24, 2)]
                    ),
                    yaxis=dict(range=[0, 100]),
                    height=280,
                    margin=dict(l=40, r=40, t=40, b=40),
                    showlegend=False
                )
                
                st.plotly_chart(fig, width="stretch")
                
                # Peak warning caption
                if peak_hours:
                    peak_str = ", ".join([f"{h}:00" for h in sorted(peak_hours)])
                    if selected_hour in peak_hours:
                        st.warning("⚠️ **Peak time right now!** Consider visiting quieter districts.")
                    elif selected_hour < min(peak_hours):
                        st.caption(f"📌 Peak expected at {peak_str}")
            
            st.divider()

            st.subheader("🏙️ District Breakdown")
            
            crowd_data = get_crowd_pressure(selected_hour)
            
            if not crowd_data.empty:
                # Sort by pressure (busiest first)
                crowd_data = crowd_data.sort_values('Pressure', ascending=False)
                
                # Create columns for district cards (3 columns)
                num_districts = len(crowd_data)
                cols_per_row = 3
                
                for row_start in range(0, num_districts, cols_per_row):
                    cols = st.columns(cols_per_row)
                    for col_idx, col in enumerate(cols):
                        district_idx = row_start + col_idx
                        if district_idx < num_districts:
                            row = crowd_data.iloc[district_idx]
                            district = row['District']
                            load = row['Load']
                            status = row['Status']
                            
                            # Get trend and top locations
                            trend_arrow, trend_label = get_district_trend(district, selected_hour)
                            top_locs = get_top_locations_in_district(district, selected_hour, n=3)
                            all_locs = get_all_locations_in_district(district, selected_hour)

                            # Determine status color and emoji
                            if status == 'busy':
                                status_emoji = "🔴"
                                border_style = "border-left: 4px solid #ff4b4b;"
                            elif status == 'moderate':
                                status_emoji = "🟡"
                                border_style = "border-left: 4px solid #ffa726;"
                            else:
                                status_emoji = "🟢"
                                border_style = "border-left: 4px solid #4caf50;"

                            with col:
                                with st.container(border=True):
                                    # Header with status
                                    st.markdown(f"### {status_emoji} {district}")

                                    # Load gauge
                                    st.progress(min(load / 100, 1.0))
                                    st.caption(f"**{load}%** capacity • {trend_arrow} {trend_label}")

                                    # Top 3 locations summary
                                    if top_locs:
                                        st.markdown("**Top 3 locations:**")
                                        for loc_name, loc_load in top_locs:
                                            loc_emoji = "🔴" if loc_load > 70 else "🟡" if loc_load > 40 else "🟢"
                                            st.caption(f"{loc_emoji} {loc_name} ({loc_load}%)")

                                        # Expandable section for all locations
                                        if len(all_locs) > 3:
                                            with st.expander(f"📋 View all {len(all_locs)} locations"):
                                                for loc_name, loc_load in all_locs:
                                                    loc_emoji = "🔴" if loc_load > 70 else "🟡" if loc_load > 40 else "🟢"
                                                    st.caption(f"{loc_emoji} {loc_name} ({loc_load}%)")
                                    else:
                                        st.caption("No location data available")
            else:
                st.warning("No district data available for this hour.")
                
        except Exception as e:
            st.error(f"Unable to load crowd data: {str(e)}")
    else:
        st.warning(f"⚙️ Algorithm service not available. Error: {ALGO_ERROR or 'Unknown'}")

# --- Tab 2: Redistribution Strategy ---
with tab2:
    st.header("🔄 Redistribution Strategy")
    st.caption("How the system reduces crowding by suggesting alternative locations to visitors")
    
    # Header info box with adoption rate
    st.info(f"📊 **Current Adoption Rate: {adoption_rate}%** — "
            f"This means {adoption_rate}% of tourists will see and follow these recommendations.")
    
    if ALGO_AVAILABLE:
        try:
            # Get available locations
            all_locations = get_all_locations()
            
            # Get global time from sidebar
            swap_hour = st.session_state.get('global_selected_hour', config.now_local().hour)

            # Filters row
            filter_col1, filter_col2 = st.columns([1, 2])
            with filter_col1:
                # Select starting location (busy location to swap FROM)
                default_loc = "Rijksmuseum" if "Rijksmuseum" in all_locations else all_locations[0] if all_locations else ""
                start_location = st.selectbox(
                    "📍 Current Location",
                    options=all_locations,
                    index=all_locations.index(default_loc) if default_loc in all_locations else 0,
                    key="start_location"
                ) if all_locations else ""
            with filter_col2:
                st.caption("")
                st.caption(f"🔍 Finding alternatives near {start_location}")
            
            st.divider()
            
            # Get recommendations
            extended_radius = False
            if start_location:
                recommendations = get_swap_recommendations(
                    start_loc=start_location,
                    hour=swap_hour,
                    k=5,
                    travel_mode=transport_mode,
                    hidden_gems_pct=hidden_gems_pct,
                    avoid_busy_pct=avoid_busy_pct,
                    mix_variety_pct=mix_variety_pct,
                    weather_override=st.session_state.preferences.get('weather_override'),
                    method=rec_method,
                )

                # If no recommendations within preferred radius, try with extended radius
                if recommendations.empty and transport_mode != "transit":
                    recommendations = get_swap_recommendations(
                        start_loc=start_location,
                        hour=swap_hour,
                        k=5,
                        travel_mode="transit",  # Use largest radius (10km)
                        hidden_gems_pct=hidden_gems_pct,
                        avoid_busy_pct=avoid_busy_pct,
                        mix_variety_pct=mix_variety_pct,
                        weather_override=st.session_state.preferences.get('weather_override'),
                        method=rec_method,
                    )
                    if not recommendations.empty:
                        extended_radius = True
            else:
                recommendations = pd.DataFrame()
            
            # Two-column layout: Logic + User View
            col_logic, col_phone = st.columns([3, 2])
            
            with col_logic:
                st.subheader("📋 Active Recommendations")

                if not recommendations.empty:
                    # Show warning if using extended radius
                    if extended_radius:
                        radius_info = {"walk": "2 km", "bike": "5 km", "transit": "10 km"}
                        st.warning(f"No alternatives found within your {radius_info[transport_mode]} {transport_mode} radius. "
                                   f"Showing alternatives within extended range (10 km). "
                                   f"Consider changing your mobility profile in the sidebar.")

                    if rec_method == "priced" and 'sampling_prob' in recommendations.columns:
                        st.info("Priced method: these are the venues with the highest score (utility minus crowding "
                                "price). A live system would give each visitor a random draw from the sampling "
                                "probabilities instead, so that not everyone is sent to the same place.")

                    # Store selected recommendation for phone preview
                    if 'selected_swap' not in st.session_state:
                        st.session_state.selected_swap = 0

                    for i, (_, rec) in enumerate(recommendations.iterrows()):
                        with st.container(border=True):
                            cols = st.columns([3, 1, 1])
                            
                            with cols[0]:
                                st.markdown(f"**#{i+1}:** 🔴 *{start_location}* → 🟢 **{rec['LOCATIE']}**")
                                st.caption(f"💡 {rec.get('reason', 'Good alternative')}")
                            
                            with cols[1]:
                                dist = rec.get('dist_km', 0)
                                if pd.notna(dist):
                                    display_mode = "transit" if extended_radius else transport_mode
                                    travel_mins = estimate_travel_time(dist, display_mode)
                                    st.metric("📍 Distance", f"{dist:.1f} km", f"~{travel_mins} min {display_mode}")
                                else:
                                    st.metric("📍 Distance", "—")
                            
                            with cols[2]:
                                time_score = rec.get('time_score', 0.5)
                                crowd_emoji, crowd_label = get_crowd_status(time_score)
                                st.metric("👥 Crowd", f"{crowd_emoji} {crowd_label}")
                            
                            if 'sampling_prob' in rec.index:
                                pcols = st.columns(4)
                                pcols[0].metric("Utility", f"{rec['utility']:.2f}",
                                                help="Log-odds that a visitor here goes to this venue next (choice model, train period).")
                                pcols[1].metric("Crowding price", f"{rec['crowding_price']:.2f}",
                                                help="Rises once the forecast load passes the threshold share of the venue's usual busy level.")
                                pcols[2].metric("Forecast load", f"{rec['load_ratio']:.0%}",
                                                help="Forecast card-holder occupancy at arrival, relative to the venue's usual busy level (not a headcount).")
                                pcols[3].metric("Sampling probability", f"{rec['sampling_prob']:.1%}")

                            with st.expander("📊 Score breakdown", expanded=False):
                                score_cols = st.columns(5)
                                with score_cols[0]:
                                    st.metric("Relevance", f"{rec.get('relevance', 0):.2f}")
                                with score_cols[1]:
                                    st.metric("Novelty", f"{rec.get('novelty', 0):.2f}")
                                with score_cols[2]:
                                    st.metric("Time Score", f"{rec.get('time_score', 0):.2f}")
                                with score_cols[3]:
                                    st.metric("Weather", f"{rec.get('weather_score', 0):.2f}")
                                with score_cols[4]:
                                    st.metric("Score", f"{rec.get('NormalizedScore', 0):.0f}%")
                                
                                # Weather conditions affecting this recommendation
                                weather_info = []
                                if rec.get('Rain_Level') and rec.get('Rain_Level') != "No Rain":
                                    weather_info.append(f"🌧️ {rec.get('Rain_Level')}")
                                if rec.get('Visibility_Level') and rec.get('Visibility_Level') not in ["Clear", "Moderate"]:
                                    weather_info.append(f"👁️ {rec.get('Visibility_Level')}")
                                if rec.get('Gust_Level') and rec.get('Gust_Level') != "Calm":
                                    weather_info.append(f"🌬️ {rec.get('Gust_Level')}")
                                if rec.get('Is_Sunny'):
                                    weather_info.append("☀️ Sunny")
                                
                                if weather_info:
                                    st.caption(f"Weather factors: {' • '.join(weather_info)}")
                    
                    # Summary Metrics Row
                    st.divider()
                    header_col, help_col = st.columns([4, 1])
                    with header_col:
                        st.subheader("📈 Summary Metrics")
                    with help_col:
                        with st.popover("ℹ️ Help"):
                            st.markdown("""
**Active Swaps**
Number of alternative locations currently being recommended. More swaps = more options for tourists.

**Avg Distance**
Average distance from the starting location to all recommended alternatives. Lower = easier to reach.

**Avg Novelty**
How "hidden gem" the alternatives are on average. Higher % = less crowded, more off-the-beaten-path locations.

**Est. Redirected/day**
Estimated number of tourists who will follow these recommendations daily, based on the adoption rate set in the sidebar.
                            """)

                    metric_cols = st.columns(4)
                    with metric_cols[0]:
                        st.metric("Active Swaps", len(recommendations))
                    with metric_cols[1]:
                        avg_dist = recommendations['dist_km'].mean() if 'dist_km' in recommendations else 0
                        st.metric("Avg Distance", f"{avg_dist:.1f} km" if pd.notna(avg_dist) else "—")
                    with metric_cols[2]:
                        avg_novelty = recommendations['novelty'].mean() if 'novelty' in recommendations else 0
                        st.metric("Avg Novelty", f"{avg_novelty:.0%}" if pd.notna(avg_novelty) else "—")
                    with metric_cols[3]:
                        est_redirected = int(adoption_rate * 0.15 * 100)
                        st.metric("Est. Redirected/day", f"~{est_redirected}")
                else:
                    st.warning("No alternatives found for this location, even with extended search radius. "
                               "This location may be isolated or outside the coverage area. "
                               "Try selecting a different starting point.")
            
            with col_phone:
                st.subheader("🧠 Behavioral Nudge Analysis")
                st.caption("Understanding the psychology behind each recommendation")
                
                if not recommendations.empty:
                    top_rec = recommendations.iloc[0]
                    
                    with st.container(border=True):
                        st.markdown("### 📊 Current Context")
                        
                        # Weather Context - now properly accesses live data from session state
                        weather_data = st.session_state.preferences.get('weather_override')
                        if weather_data:
                            # Manual scenario mode
                            temp = weather_data.get('Temperature_C', 15)
                            rain = weather_data.get('Rain_mm', 0)
                            wind = weather_data.get('Wind_kmh', 10)
                            gust = weather_data.get('Gust_kmh', wind)
                            visibility = weather_data.get('Visibility_m', 10000)
                            is_sunny = weather_data.get('Is_Sunny', False)
                        else:
                            # Live mode - get actual KNMI data from session state
                            live_data = st.session_state.get('live_weather_data', {})
                            temp = live_data.get('Temperature_C', 15)
                            rain = live_data.get('Rain_mm', 0)
                            wind = live_data.get('Wind_kmh', 10)
                            gust = live_data.get('Gust_kmh', wind)
                            visibility = live_data.get('Visibility_m', 10000)
                            is_sunny = live_data.get('Is_Sunny', False)
                        
                        # Display current conditions using helper functions
                        ctx_cols = st.columns(3)
                        with ctx_cols[0]:
                            time_emoji = "🌅" if swap_hour < 12 else "☀️" if swap_hour < 17 else "🌆"
                            st.metric(f"{time_emoji} Time", f"{swap_hour}:00")
                        with ctx_cols[1]:
                            weather_emoji, weather_label = get_weather_status(rain, wind, gust, is_sunny, visibility)
                            st.metric(f"{weather_emoji} Weather", weather_label)
                        with ctx_cols[2]:
                            crowd_score = top_rec.get('time_score', 0.5)
                            crowd_emoji, crowd_label = get_crowd_status(crowd_score)
                            st.metric(f"{crowd_emoji} Crowds", crowd_label)
                    
                    with st.container(border=True):
                        st.markdown("### 🎯 Active Behavioral Strategy")
                        
                        # Get scores from recommendation
                        novelty = top_rec.get('novelty', 0)
                        time_score = top_rec.get('time_score', 0.5)
                        weather_score = top_rec.get('weather_score', 0.5)
                        relevance = top_rec.get('relevance', 0.5)
                        
                        # Calculate weights matching get_swap_recommendations logic
                        w_weather = 0.20
                        gems_weight = (hidden_gems_pct / 100) * 0.35
                        busy_weight = (avoid_busy_pct / 100) * 0.35
                        combined_influence = (hidden_gems_pct + avoid_busy_pct) / 200
                        w_rel = 0.40 - (combined_influence * 0.25)
                        w_nov = 0.10 + gems_weight
                        w_time = 0.10 + busy_weight
                        
                        # Normalize
                        total = w_rel + w_nov + w_time + w_weather
                        weights = {
                            'novelty': w_nov / total,
                            'time': w_time / total,
                            'weather': w_weather / total,
                            'relevance': w_rel / total
                        }
                        
                        # Use weighted contributions to find dominant factor
                        scores = {
                            'novelty': novelty,
                            'time': time_score,
                            'weather': weather_score,
                            'relevance': relevance
                        }
                        dominant, contribution = get_dominant_factor(scores, weights)
                        
                        # Nudge explanations based on dominant factor
                        if dominant == 'novelty' or novelty > 0.7:
                            st.info("""
                            **Scarcity & Exclusivity Nudge**
                            
                            *"This hidden gem is rarely visited by tourists!"*
                            
                            **Psychology:** People value things more when they seem rare or exclusive. 
                            By highlighting this location's low visitation rate, we trigger the 
                            **scarcity heuristic** — making tourists feel they're discovering something special.
                            """)
                            nudge_type = "Scarcity"
                            
                        elif dominant == 'time' or time_score > 0.7:
                            st.success("""
                            **⏰ Loss Aversion Nudge**
                            
                            *"Beat the crowds — this spot is quiet RIGHT NOW!"*
                            
                            **Psychology:** Humans feel losses more strongly than equivalent gains 
                            (**loss aversion**). By framing crowds as a "loss" of experience quality, 
                            we motivate tourists to act now before the opportunity disappears.
                            """)
                            nudge_type = "Loss Aversion"
                            
                        elif dominant == 'weather':
                            if rain > 0.5 or wind > 25:
                                st.warning("""
                                **🌧️ Comfort-Seeking Nudge**
                                
                                *"Weather alert! Here's a cozy indoor alternative."*
                                
                                **Psychology:** We leverage **immediate gratification bias** — in bad 
                                weather, tourists prioritize comfort over original plans. The nudge 
                                reframes the alternative as the "smart choice" for the current conditions.
                                """)
                                nudge_type = "Comfort-Seeking"
                            else:
                                st.success("""
                                **☀️ Opportunity Framing Nudge**
                                
                                *"Perfect weather for outdoor exploration!"*
                                
                                **Psychology:** Good weather creates a **positive mood state**, making 
                                tourists more receptive to suggestions. We capitalize on this by 
                                steering them toward outdoor attractions that maximize their experience.
                                """)
                                nudge_type = "Opportunity"
                        else:
                            st.info(f"""
                            **🎨 Similarity & Social Proof Nudge**
                            
                            *"Tourists who loved {start_location} also enjoyed this!"*
                            
                            **Psychology:** The **social proof principle** suggests we follow others' 
                            choices when uncertain. By highlighting that similar tourists made this 
                            choice, we reduce decision anxiety and increase acceptance.
                            """)
                            nudge_type = "Social Proof"
                    
                    with st.container(border=True):
                        st.markdown("### 📲 Sample Visitor Notification")
                        
                        dist_km = top_rec.get('dist_km', 0)
                        dist_text = f"{dist_km:.1f} km" if pd.notna(dist_km) else "nearby"
                        travel_mins = estimate_travel_time(dist_km, transport_mode)
                        
                        # Calculate actual rarity percentage from novelty score
                        rarity_pct = int((1 - novelty) * 100)  # novelty 0.9 = only 10% visit
                        
                        # Dynamic message based on nudge type
                        if nudge_type == "Scarcity":
                            message = f"🔮 **Hidden Gem Alert!** Only {rarity_pct}% of visitors discover **{top_rec['LOCATIE']}** — be one of the few!"
                        elif nudge_type == "Loss Aversion":
                            message = f"⏰ **Timing is everything!** {top_rec['LOCATIE']} is quiet now — in 2 hours, expect crowds."
                        elif nudge_type == "Comfort-Seeking":
                            message = f"🌧️ **Weather-smart choice:** Stay dry at **{top_rec['LOCATIE']}** — just {travel_mins} min away!"
                        elif nudge_type == "Opportunity":
                            message = f"☀️ **Make the most of this weather!** {top_rec['LOCATIE']} is perfect right now."
                        else:
                            message = f"🎨 **You might also love:** {top_rec['LOCATIE']} — similar vibes, fewer crowds!"
                        
                        st.markdown(f"""
                        > {message}
                        > 
                        > 📍 {dist_text} • ⏱️ ~{travel_mins} min {transport_mode}
                        """)
                        
                        # Confidence meter
                        confidence = int(top_rec.get('NormalizedScore', 0))
                        st.progress(_fraction(confidence / 100), f"Recommendation Strength: {confidence}%")
                    
                    with st.expander("🔬 Algorithm Transparency", expanded=False):
                        st.markdown("**How did the system decide this?**")
                        
                        # Score visualization
                        score_data = {
                            'Factor': ['Relevance', 'Novelty', 'Time/Crowds', 'Weather'],
                            'Score': [
                                relevance,
                                novelty,
                                time_score,
                                weather_score
                            ],
                            'Description': [
                                'How well it matches visitor patterns',
                                'How unique/undiscovered it is',
                                'How quiet it is right now',
                                'How suitable for current weather'
                            ]
                        }
                        
                        
                        fig = go.Figure()
                        fig.add_trace(go.Bar(
                            x=score_data['Score'],
                            y=score_data['Factor'],
                            orientation='h',
                            marker_color=['#3498db', '#9b59b6', '#2ecc71', '#f39c12'],
                            text=[f"{s:.0%}" for s in score_data['Score']],
                            textposition='inside'
                        ))
                        fig.update_layout(
                            title=None,
                            xaxis_title="Score",
                            yaxis_title=None,
                            height=200,
                            margin=dict(l=0, r=0, t=10, b=30),
                            xaxis=dict(range=[0, 1])
                        )
                        st.plotly_chart(fig, width="stretch")
                        
                        # Weight explanation
                        st.caption("""
                        **Weight Configuration:**
                        - 🎯 Relevance weight is reduced when "Avoid Peak Times" or "Hidden Gems" are enabled
                        - 🌤️ Weather always maintains 25% base influence (Amsterdam weather is volatile!)
                        - 🔀 Diversity ensures we don't recommend the same type of attraction repeatedly
                        """)
                    
                else:
                    with st.container(border=True):
                        st.info("🎯 Select a location above to see the nudge strategy in action")
                        st.caption("The simulator will explain how behavioral psychology is used to guide tourists toward better experiences.")
                        
        except Exception as e:
            st.error(f"Unable to generate recommendations: {str(e)}")
    else:
        st.warning(f"⚙️ Algorithm service not available. Error: {ALGO_ERROR or 'Unknown'}")

# --- Tab 3: Geographic Distribution ---
with tab3:
    st.header("🗺️ Geographic Crowd Distribution")
    st.caption("Interactive map showing real-time crowd density across Amsterdam")

    # Get global time from sidebar
    map_hour = st.session_state.get('global_selected_hour', config.now_local().hour)

    # Map Controls Row
    control_cols = st.columns([1, 1, 1, 1, 1])
    with control_cols[0]:
        show_busy = st.checkbox("🔴 Show Busy", value=True, key="show_busy")
    with control_cols[1]:
        show_recommended = st.checkbox("🟢 Show Quiet", value=True, key="show_recommended")
    with control_cols[2]:
        show_heatmap = st.checkbox("🔥 Heatmap", value=True, key="show_heatmap")
    with control_cols[3]:
        map_engine = st.radio("🗺️ Engine", ["Folium", "Google (coming soon)"], horizontal=True, key="map_engine")
    with control_cols[4]:
        st.caption(f"📊 {map_hour}:00")
    
    st.divider()
    
    # Map and Legend Layout
    col_map, col_legend = st.columns([3, 1])
    
    with col_legend:
        st.markdown("### 📍 Map Legend")
        st.markdown("""
        **Heatmap Colors:**
        - 🔴 Red = Very crowded
        - 🟠 Orange = Busy  
        - 🟡 Yellow = Moderate
        - 🟢 Green = Quiet
        
        **Markers:**
        - 🔴 Red Pin = Busy (avoid)
        - 🟢 Green Star = Quiet (recommended)
        
        ---
        💡 **Tip:** Click markers for details!
        """)
    
    with col_map:
        if ALGO_AVAILABLE:
            try:
                # Get crowd data for the selected hour
                crowd_data = get_location_crowd_data(map_hour)
                busy_locs = get_busy_locations(map_hour, threshold=0.7)
                quiet_locs = get_quiet_locations(map_hour, threshold=0.3)
                
                if map_engine == "Folium":
                    m = folium.Map(
                        location=[52.3676, 4.9041],  # Amsterdam center
                        zoom_start=13,
                        tiles='cartodbpositron'
                    )
                    
                    # Add heatmap layer if enabled
                    if show_heatmap and not crowd_data.empty:
                        heat_data = crowd_data[['lat', 'lon', 'traffic_level']].values.tolist()
                        HeatMap(
                            heat_data,
                            min_opacity=0.3,
                            max_zoom=15,
                            radius=25,
                            blur=15,
                            gradient={0.2: 'green', 0.4: 'yellow', 0.6: 'orange', 0.8: 'red'}
                        ).add_to(m)
                    
                    # Add busy location markers
                    if show_busy:
                        for _, loc in busy_locs.iterrows():
                            folium.Marker(
                                location=[loc['lat'], loc['lon']],
                                popup=f"<b>{loc['LOCATIE']}</b><br>🔴 Busy ({int(loc['traffic_level']*100)}%)",
                                icon=folium.Icon(color='red', icon='exclamation-sign')
                            ).add_to(m)
                    
                    # Add quiet location markers
                    if show_recommended:
                        for _, loc in quiet_locs.iterrows():
                            folium.Marker(
                                location=[loc['lat'], loc['lon']],
                                popup=f"<b>{loc['LOCATIE']}</b><br>🟢 Quiet ({int(loc['traffic_level']*100)}%)",
                                icon=folium.Icon(color='green', icon='star')
                            ).add_to(m)

                    st_folium(m, width=800, height=500, returned_objects=[])
                
                else:  # Google Maps
                    clean_key = GOOGLE_MAPS_KEY.strip() if GOOGLE_MAPS_KEY else ""

                    if not clean_key:
                        st.warning("⚠️ Google Maps API key not found. Set GOOGLE_MAPS_API_KEY (see README).")
                    elif crowd_data.empty:
                        st.warning("No crowd data available for this hour.")
                    else:
                        heatmap_points = []
                        for _, row in crowd_data.iterrows():
                            # Ensure clean float data for JS
                            if pd.notna(row['lat']) and pd.notna(row['lon']):
                                heatmap_points.append({
                                    'lat': float(row['lat']),
                                    'lng': float(row['lon']),
                                    'weight': float(row.get('traffic_level', 0))
                                })
                        
                        # Prepare Markers
                        busy_markers = []
                        if show_busy:
                            for _, loc in busy_locs.iterrows():
                                busy_markers.append({
                                    'lat': float(loc['lat']),
                                    'lng': float(loc['lon']),
                                    'name': loc['LOCATIE'],
                                    'level': int(loc['traffic_level'] * 100)
                                })
                                
                        quiet_markers = []
                        if show_recommended:
                            for _, loc in quiet_locs.iterrows():
                                quiet_markers.append({
                                    'lat': float(loc['lat']),
                                    'lng': float(loc['lon']),
                                    'name': loc['LOCATIE'],
                                    'level': int(loc['traffic_level'] * 100)
                                })
                        
                        import json
                        heatmap_json = json.dumps(heatmap_points)
                        busy_json = json.dumps(busy_markers)
                        quiet_json = json.dumps(quiet_markers)
                        show_heatmap_js = "true" if show_heatmap else "false"
                        
                        html_code = f"""
                        <!DOCTYPE html>
                        <html>
                        <head>
                            <style>
                                #map {{ height: 500px; width: 100%; border-radius: 12px; }}
                                #loading {{ 
                                    display: flex; justify-content: center; align-items: center; 
                                    height: 500px; background: #f0f2f6; color: #555; font-family: sans-serif; 
                                }}
                            </style>
                        </head>
                        <body>
                            <div id="loading">⏳ Loading Google Maps...</div>
                            <div id="map" style="display:none;"></div>
                            
                            <script>
                                // DEBUG: Check if data arrived correctly
                                console.log("Initializing Map with {len(heatmap_points)} heatmap points.");
                                
                                const heatmapData = {heatmap_json};
                                const busyMarkers = {busy_json};
                                const quietMarkers = {quiet_json};
                                const showHeatmap = {show_heatmap_js};
                                
                                function initMap() {{
                                    console.log("Map API Loaded. Rendering...");
                                    document.getElementById('loading').style.display = 'none';
                                    document.getElementById('map').style.display = 'block';
                                    
                                    try {{
                                        const map = new google.maps.Map(document.getElementById('map'), {{
                                            zoom: 13,
                                            center: {{ lat: 52.3676, lng: 4.9041 }},
                                            mapTypeId: 'roadmap',
                                            styles: [
                                                {{ "featureType": "poi", "stylers": [{{ "visibility": "off" }}] }},
                                                {{ "featureType": "transit", "stylers": [{{ "visibility": "simplified" }}] }}
                                            ]
                                        }});
                                        
                                        // HEATMAP LAYER
                                        if (showHeatmap && heatmapData.length > 0) {{
                                            const weightedData = heatmapData.map(p => ({{
                                                location: new google.maps.LatLng(p.lat, p.lng),
                                                weight: p.weight
                                            }}));
                                            
                                            const heatmap = new google.maps.visualization.HeatmapLayer({{
                                                data: weightedData,
                                                radius: 30,
                                                opacity: 0.6,
                                                gradient: [
                                                    'rgba(0, 255, 255, 0)',
                                                    'rgba(0, 255, 255, 1)',
                                                    'rgba(0, 191, 255, 1)',
                                                    'rgba(0, 0, 127, 1)',
                                                    'rgba(255, 0, 0, 1)'
                                                ]
                                            }});
                                            heatmap.setMap(map);
                                        }}
                                        
                                        // BUSY MARKERS
                                        busyMarkers.forEach(m => {{
                                            const marker = new google.maps.Marker({{
                                                position: {{ lat: m.lat, lng: m.lng }},
                                                map: map,
                                                icon: {{
                                                    path: google.maps.SymbolPath.CIRCLE,
                                                    scale: 8,
                                                    fillColor: '#FF4B4B',
                                                    fillOpacity: 0.9,
                                                    strokeWeight: 2,
                                                    strokeColor: '#FFF'
                                                }},
                                                title: m.name
                                            }});
                                            
                                            const infoWindow = new google.maps.InfoWindow({{
                                                content: `<div style="padding:5px"><b>${{m.name}}</b><br>🔴 Busy (${{m.level}}%)</div>`
                                            }});
                                            marker.addListener('click', () => infoWindow.open(map, marker));
                                        }});

                                        // QUIET MARKERS
                                        quietMarkers.forEach(m => {{
                                            const marker = new google.maps.Marker({{
                                                position: {{ lat: m.lat, lng: m.lng }},
                                                map: map,
                                                icon: {{
                                                    path: google.maps.SymbolPath.BACKWARD_CLOSED_ARROW,
                                                    scale: 5,
                                                    fillColor: '#00C853',
                                                    fillOpacity: 0.9,
                                                    strokeWeight: 2,
                                                    strokeColor: '#FFF'
                                                }},
                                                title: m.name
                                            }});
                                            
                                            const infoWindow = new google.maps.InfoWindow({{
                                                content: `<div style="padding:5px"><b>${{m.name}}</b><br>🟢 Recommended (${{m.level}}%)</div>`
                                            }});
                                            marker.addListener('click', () => infoWindow.open(map, marker));
                                        }});
                                        
                                    }} catch (e) {{
                                        console.error("Map Render Error:", e);
                                        document.getElementById('map').innerHTML = "JS Error: " + e.message;
                                    }}
                                }}
                                
                                function mapError() {{
                                    document.getElementById('loading').innerHTML = "⚠️ API Failed to Load. Check Key/Quotas.";
                                }}
                            </script>
                            
                            <script async defer
                                src="https://maps.googleapis.com/maps/api/js?key={clean_key}&libraries=visualization&callback=initMap"
                                onerror="mapError()">
                            </script>
                        </body>
                        </html>
                        """
                        st.components.v1.html(html_code, height=520)
                
                # Quick Stats Bar (shared by both engines)
                st.divider()
                st.subheader("📊 Key Statistics")
                
                busy_count = len(busy_locs)
                quiet_count = len(quiet_locs)
                
                stats_cols = st.columns(4)
                with stats_cols[0]:
                    st.metric("🔴 Busy Now", busy_count)
                with stats_cols[1]:
                    st.metric("🟢 Quiet Spots", quiet_count)
                with stats_cols[2]:
                    avg_crowd = crowd_data['traffic_level'].mean() if not crowd_data.empty else 0
                    st.metric("📊 Avg Crowd", f"{int(avg_crowd*100)}%")
                with stats_cols[3]:
                    st.metric("🔄 Data Hour", f"{map_hour}:00")
                
            except Exception as e:
                st.error(f"Unable to load map data: {str(e)}")
        else:
            # Fallback empty map
            m = folium.Map(location=[52.3676, 4.9041], zoom_start=13, tiles='cartodbpositron')
            st_folium(m, width=800, height=500, returned_objects=[])
            st.warning("⚙️ Algorithm service not available.")
    
    # Location Details Panel
    st.divider()
    st.subheader("📍 Location Details")
    
    if ALGO_AVAILABLE:
        try:
            all_locations = get_all_locations()
            selected_loc = st.selectbox("Select a location", all_locations, key="detail_location") if all_locations else None
            
            if selected_loc:
                crowd_data = get_location_crowd_data(map_hour)
                loc_data = crowd_data[crowd_data['LOCATIE'] == selected_loc]
                
                with st.container(border=True):
                    detail_cols = st.columns([2, 1, 1])

                    with detail_cols[0]:
                        st.markdown(f"### {selected_loc}")

                    with detail_cols[1]:
                        if not loc_data.empty:
                            traffic = loc_data.iloc[0]['traffic_level']
                            if traffic > 0.7:
                                st.metric("Crowd Level", "🔴 Busy")
                            elif traffic > 0.4:
                                st.metric("Crowd Level", "🟡 Moderate")
                            else:
                                st.metric("Crowd Level", "🟢 Quiet")
                        else:
                            st.metric("Crowd Level", "—")

                    with detail_cols[2]:
                        # Find best time (lowest traffic)
                        best_time = "Morning" if map_hour > 14 else "Afternoon"
                        st.metric("Best Time", best_time)

        except Exception as e:
            st.error(f"Unable to load location details: {str(e)}")

def create_before_after_chart(comparison_data):
    """Create grouped bar chart comparing before/after by district."""
    fig = go.Figure()

    # Before bars (red)
    fig.add_trace(go.Bar(
        name='Without Recommendations',
        x=comparison_data['District'],
        y=comparison_data['Before'],
        marker_color='rgba(231, 76, 60, 0.7)',
        text=[f"{v:.0f}%" for v in comparison_data['Before']],
        textposition='outside'
    ))

    # After bars (green)
    fig.add_trace(go.Bar(
        name='With Recommendations',
        x=comparison_data['District'],
        y=comparison_data['After'],
        marker_color='rgba(46, 204, 113, 0.7)',
        text=[f"{v:.0f}%" for v in comparison_data['After']],
        textposition='outside'
    ))

    # Threshold line at 75%
    fig.add_hline(y=75, line_dash="dash", line_color="red",
                  annotation_text="Overcrowded Threshold (75%)")

    fig.update_layout(
        barmode='group',
        title="District Capacity: Before vs After",
        xaxis_title="District",
        yaxis_title="Capacity (%)",
        yaxis=dict(range=[0, 110]),
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=20, r=20, t=60, b=20)
    )

    return fig


def create_hourly_impact_chart(adoption_rate):
    """Create line chart showing impact potential across hours."""
    hours = list(range(8, 22))
    impact_data = []

    for hour in hours:
        comparison = get_district_comparison(hour, adoption_rate)
        avg_reduction = (comparison['Before'] - comparison['After']).mean()
        impact_data.append({
            'Hour': hour,
            'Avg_Reduction': avg_reduction,
            'Label': f"{hour}:00"
        })

    df = pd.DataFrame(impact_data)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df['Hour'],
        y=df['Avg_Reduction'],
        mode='lines+markers',
        fill='tozeroy',
        fillcolor='rgba(46, 204, 113, 0.2)',
        line=dict(color='#2ecc71', width=3),
        marker=dict(size=8),
        name='Avg Reduction'
    ))

    # Highlight peak impact hour
    if not df.empty:
        peak_idx = df['Avg_Reduction'].idxmax()
        peak_hour = df.loc[peak_idx, 'Hour']
        peak_value = df.loc[peak_idx, 'Avg_Reduction']

        fig.add_vline(x=peak_hour, line_dash="dash", line_color="green",
                      annotation_text=f"Peak: {peak_hour}:00 ({peak_value:.1f}%)")

    fig.update_layout(
        title="Impact Potential Throughout the Day",
        xaxis_title="Hour",
        yaxis_title="Avg. Reduction (%)",
        height=300,
        xaxis=dict(tickmode='array', tickvals=hours, ticktext=[f"{h}:00" for h in hours]),
        margin=dict(l=20, r=20, t=40, b=20)
    )

    return fig


# --- Tab 4: Impact Analysis ---
with tab4:
    st.header("📈 Projected Impact Analysis")
    st.caption("Measure the projected effect of visitor redistribution on Amsterdam's neighborhoods")
    st.warning("Illustrative estimates — not yet backed by simulation. "
               "The figures on this tab come from fixed formulas, not from measured results.")

    # Info box with adoption context
    st.info(f"""
    **Current Model: {adoption_rate}% Adoption Rate**
    This shows projected impact if {adoption_rate}% of tourists follow recommendations.
    Assumed maximum reduction at 100% adoption: ~25% (an assumption, not a measured result).
    """)

    if ALGO_AVAILABLE:
        try:
            # Get global time from sidebar
            impact_hour = st.session_state.get('global_selected_hour', config.now_local().hour)

            # Filters row
            filter_cols = st.columns([2, 2, 2])
            with filter_cols[0]:
                st.caption(f"📊 Analyzing hour: {impact_hour}:00")
            with filter_cols[1]:
                all_districts = get_district_comparison(impact_hour, adoption_rate)['District'].tolist()
                focus_districts = st.multiselect(
                    "Focus on districts",
                    options=all_districts,
                    default=[],
                    placeholder="All districts",
                    key="impact_districts"
                )
            with filter_cols[2]:
                view_mode = st.radio(
                    "View",
                    options=["Overview", "Detailed"],
                    horizontal=True,
                    key="impact_view"
                )

            st.divider()

            # Get enhanced impact metrics
            enhanced_impact = get_enhanced_impact_metrics(impact_hour, adoption_rate)
            comparison = get_district_comparison(impact_hour, adoption_rate)

            # Filter comparison if specific districts selected
            if focus_districts:
                comparison = comparison[comparison['District'].isin(focus_districts)]

            st.subheader("📊 Crowd Relief Metrics")
            kpi_cols = st.columns(4)

            with kpi_cols[0]:
                st.metric(
                    "Avg Pressure Reduction",
                    f"{enhanced_impact['avg_reduction']:.1f}%",
                    delta=f"↓ {enhanced_impact['avg_reduction']:.1f}%",
                    help="Average reduction in crowd pressure across all districts"
                )
            with kpi_cols[1]:
                st.metric(
                    "Districts Improved",
                    f"{enhanced_impact['districts_improved']}/{enhanced_impact['total_districts']}",
                    delta="crossing thresholds",
                    help="Number of districts that see meaningful crowd reduction"
                )
            with kpi_cols[2]:
                st.metric(
                    "Hotspots Resolved",
                    f"{enhanced_impact['overcrowded_resolved']}",
                    delta="from red to yellow/green",
                    help="Overcrowded districts (>75%) that drop below critical threshold"
                )
            with kpi_cols[3]:
                st.metric(
                    "Tourists Redirected",
                    f"~{enhanced_impact['tourists_redirected']:,}/day",
                    delta="to quieter areas",
                    help="Estimated daily visitors following recommendations"
                )

            st.divider()

            st.subheader("🔄 Redistribution Impact")

            # Get busy and quiet locations
            busy_locs = get_busy_locations(impact_hour, threshold=0.6)
            quiet_locs = get_quiet_locations(impact_hour, threshold=0.4)

            # Before/After cards for busy locations
            st.markdown("**Busiest Locations - Projected Relief**")

            if not busy_locs.empty:
                for _, loc in busy_locs.head(4).iterrows():
                    before_pct = int(loc['traffic_level'] * 100)
                    reduction = int(before_pct * (adoption_rate / 100) * 0.35)
                    after_pct = max(0, before_pct - reduction)
                    redirected = int(30 * (adoption_rate / 100) * (before_pct / 100))

                    before_status, before_color = get_capacity_status(before_pct)
                    after_status, after_color = get_capacity_status(after_pct)

                    with st.container(border=True):
                        loc_name = loc['LOCATIE'][:35] + "..." if len(loc['LOCATIE']) > 35 else loc['LOCATIE']
                        st.markdown(f"**{loc_name}**")

                        col1, col2, col3 = st.columns([2, 1, 2])

                        with col1:
                            st.caption("BEFORE")
                            st.progress(_fraction(before_pct / 100))
                            st.markdown(f":{before_color}[{before_pct}% - {before_status}]")

                        with col2:
                            st.markdown("<div style='text-align: center; padding-top: 20px; font-size: 24px;'>→</div>", unsafe_allow_html=True)

                        with col3:
                            st.caption("AFTER")
                            st.progress(_fraction(after_pct / 100))
                            st.markdown(f":{after_color}[{after_pct}% - {after_status}]")

                        # Summary metrics
                        st.caption(f"↓ {reduction}% capacity reduction  •  ~{redirected} visitors redirected")
            else:
                st.info("No overcrowded locations at this hour.")

            # Recommended alternatives section
            st.markdown("**Recommended Alternatives**")

            if not quiet_locs.empty:
                alt_cols = st.columns(4)
                for i, (_, loc) in enumerate(quiet_locs.head(4).iterrows()):
                    with alt_cols[i]:
                        with st.container(border=True):
                            loc_name = loc['LOCATIE'][:20] + "..." if len(loc['LOCATIE']) > 20 else loc['LOCATIE']
                            capacity_pct = int(loc['traffic_level'] * 100)
                            est_gain = int(30 * (adoption_rate / 100))
                            _, color = get_capacity_status(capacity_pct)

                            st.markdown(f"**{loc_name}**")
                            st.progress(_fraction(capacity_pct / 100))
                            st.markdown(f":{color}[{capacity_pct}% capacity]")
                            st.caption(f"+~{est_gain} visitors expected")
            else:
                st.info("No quiet alternatives found at this hour.")

            st.divider()

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.subheader("🏙️ District Comparison")
                before_after_fig = create_before_after_chart(comparison)
                st.plotly_chart(before_after_fig, width="stretch")

            with chart_col2:
                st.subheader("🕐 Impact by Hour")
                hourly_fig = create_hourly_impact_chart(adoption_rate)
                st.plotly_chart(hourly_fig, width="stretch")

            if view_mode == "Detailed":
                st.divider()
                st.subheader("📋 District Details")

                for _, row in comparison.iterrows():
                    status_change = f"{row['Status_Before']} → {row['Status_After']}"
                    improvement = row['Before'] - row['After']

                    # Determine icon based on improvement
                    if row['Status_Before'] == "Over Capacity" and row['Status_After'] != "Over Capacity":
                        icon = "✅"
                    elif improvement > 5:
                        icon = "📉"
                    else:
                        icon = "➖"

                    with st.expander(f"{icon} {row['District']} — {status_change}"):
                        detail_cols = st.columns([2, 1, 1])

                        with detail_cols[0]:
                            st.markdown(f"**Capacity:** {row['Before']:.0f}% → {row['After']:.0f}%")
                            st.progress(_fraction(improvement / 35), text=f"↓ {improvement:.1f}% reduction")

                        with detail_cols[1]:
                            before_color = "🔴" if row['Before'] >= 75 else "🟡" if row['Before'] >= 50 else "🟢"
                            st.markdown(f"**Before:** {before_color} {row['Status_Before']}")

                        with detail_cols[2]:
                            after_color = "🔴" if row['After'] >= 75 else "🟡" if row['After'] >= 50 else "🟢"
                            st.markdown(f"**After:** {after_color} {row['Status_After']}")

            st.divider()

            st.subheader("📝 Executive Summary")

            # Calculate peak hour
            peak_data = []
            for h in range(8, 22):
                comp = get_district_comparison(h, adoption_rate)
                avg_red = (comp['Before'] - comp['After']).mean()
                peak_data.append({'hour': h, 'reduction': avg_red})
            peak_hour = max(peak_data, key=lambda x: x['reduction'])['hour']

            summary_cols = st.columns(3)

            with summary_cols[0]:
                with st.container(border=True):
                    st.markdown("**Key Outcome**")
                    if enhanced_impact['overcrowded_resolved'] > 0:
                        st.success(f"{enhanced_impact['overcrowded_resolved']} district(s) drop below critical threshold")
                    elif enhanced_impact['districts_improved'] > 0:
                        st.info(f"{enhanced_impact['districts_improved']} district(s) see reduced pressure")
                    else:
                        st.warning("Increase adoption rate for visible impact")

            with summary_cols[1]:
                with st.container(border=True):
                    st.markdown("**Peak Impact Hour**")
                    st.metric("Best time for interventions", f"{peak_hour}:00")
                    st.caption("When recommendations have maximum effect")

            with summary_cols[2]:
                with st.container(border=True):
                    st.markdown("**Coverage**")
                    st.metric("Tourists reached", f"~{enhanced_impact['tourists_redirected']:,}/day")
                    st.caption(f"At {adoption_rate}% adoption rate")

            # Adoption rate guidance
            if adoption_rate == 0:
                st.warning("Set adoption rate > 0 to see projected impact.")
            elif adoption_rate < 30:
                st.info(f"Current adoption: {adoption_rate}%. Higher adoption = greater crowd relief.")

        except Exception as e:
            st.error(f"Unable to calculate impact: {str(e)}")
    else:
        st.warning(f"Algorithm service not available. Error: {ALGO_ERROR or 'Unknown'}")

st.divider()
st.markdown("""
<div style='text-align: center; color: #888;'>
    <small><b>Amsterdam & Partners Tourism Management</b> | VU Analytics & Optimization | Dashboard Lead: Soufyan</small>
</div>
""", unsafe_allow_html=True)