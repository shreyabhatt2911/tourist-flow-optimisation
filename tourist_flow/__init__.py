"""Crowd-aware recommendations for Amsterdam City Card visitors.

Importing the package does no heavy work. Typical use::

    from tourist_flow.data import load_visits, build_city_data
    from tourist_flow.recommend import recommend

    city = build_city_data(load_visits())
    recommend(city, "Rijksmuseum", hour=14, month=7)
"""

__version__ = "0.2.0"
