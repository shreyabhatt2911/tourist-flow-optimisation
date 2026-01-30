#!/usr/bin/env python3
"""Quick test to see KNMI variable definitions"""

import algorithm_service as algo

print("Fetching weather data...")
weather = algo.get_live_weather_knmi("Rijksmuseum")

print("\nWeather data received:")
for key, value in weather.items():
    print(f"  {key}: {value}")
