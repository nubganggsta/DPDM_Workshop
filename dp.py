"""dp.py - data loader and helpers for the data-preparation workshop.

    import dp
    street = dp.load('street')            # also 'outcomes' and 'stop-and-search'
    area   = dp.load_area_counts()
    table  = dp.load_table('district_month_summary')

This file loads data and offers two geographic helpers. It contains no answers and no checker.
"""
import glob
import os
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")

# ---------------------------------------------------------------- constants
TYPES = [
    "Anti-social behaviour", "Bicycle theft", "Burglary", "Criminal damage and arson", "Drugs",
    "Other crime", "Other theft", "Possession of weapons", "Public order", "Robbery",
    "Shoplifting", "Theft from the person", "Vehicle crime", "Violence and sexual offences",
]
FORCES = ["Cambridgeshire Constabulary", "Surrey Police"]
MONTHS = ["2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09"]
# The publisher snaps every crime to a street or to one of these kinds of public place.
PLACES = [
    "Parking Area", "Supermarket", "Shopping Area", "Petrol Station", "Sports/Recreation Area",
    "Park/Open Space", "Hospital", "Theatre/Concert Hall", "Further/Higher Educational Building",
    "Police Station", "Prison", "Nightclub", "Bus/Coach Station", "Pedestrian Subway",
    "Conference/Exhibition Centre", "Airport/Airfield", "Ferry Terminal", "Theme/Adventure Park",
    "Race Track", "Motorway Service Area",
]
UK_BOX = {"lat_min": 49.8, "lat_max": 60.9, "lon_min": -8.7, "lon_max": 1.8}

_KIND_ALIASES = {"stop_search": "stop-and-search", "stop-search": "stop-and-search", "crime": "street"}


# ------------------------------------------------------------------ loading
def load(kind):
    """Stack the 12 monthly files of one kind exactly as they are on disk.

    kind is 'street', 'outcomes' or 'stop-and-search'. Nothing is cleaned. Two columns are added
    so that every row can be traced back: source_file and row_in_file (0 = first data row).
    """
    kind = _KIND_ALIASES.get(kind, kind)
    files = sorted(glob.glob(os.path.join(DATA, "police", "*", f"*-{kind}.csv")))
    if not files:
        raise FileNotFoundError(f"No '{kind}' files under {os.path.join(DATA, 'police')}")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["source_file"] = os.path.basename(f)
        d["row_in_file"] = np.arange(len(d))
        frames.append(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return pd.concat(frames, ignore_index=True)


def load_area_counts():
    """Crime counts for every area (LSOA) and month: one column per crime type."""
    return pd.read_csv(os.path.join(DATA, "area_counts.csv"))


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two points given in degrees (works on columns)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371000.0 * 2 * np.arcsin(np.sqrt(a))


# ------------------------------------------------- British National Grid
# Police source systems store locations as eastings and northings in metres on the British
# National Grid (OSGB36). These two functions convert between that grid and latitude/longitude
# in degrees (WGS84), using the Ordnance Survey formulas. Accuracy is a few metres.
_AIRY = (6377563.396, 6356256.909)        # ellipsoid of the national grid
_GRS80 = (6378137.0, 6356752.3141)        # ellipsoid of WGS84
_F0, _LAT0, _LON0, _N0, _E0 = 0.9996012717, np.radians(49.0), np.radians(-2.0), -100000.0, 400000.0


def _helmert(x, y, z, to_osgb):
    sign = 1.0 if to_osgb else -1.0
    tx, ty, tz = sign * -446.448, sign * 125.157, sign * -542.060
    s = sign * 20.4894e-6
    rx, ry, rz = (sign * np.radians(v / 3600.0) for v in (-0.1502, -0.2470, -0.8421))
    return (tx + (1 + s) * x - rz * y + ry * z,
            ty + rz * x + (1 + s) * y - rx * z,
            tz - ry * x + rx * y + (1 + s) * z)


def _to_cartesian(lat, lon, ellipsoid):
    a, b = ellipsoid
    e2 = 1 - (b * b) / (a * a)
    nu = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return nu * np.cos(lat) * np.cos(lon), nu * np.cos(lat) * np.sin(lon), (1 - e2) * nu * np.sin(lat)


def _from_cartesian(x, y, z, ellipsoid):
    a, b = ellipsoid
    e2 = 1 - (b * b) / (a * a)
    p = np.sqrt(x * x + y * y)
    lat = np.arctan2(z, p * (1 - e2))
    for _ in range(8):
        nu = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + e2 * nu * np.sin(lat), p)
    return lat, np.arctan2(y, x)


def _meridional_arc(lat):
    a, b = _AIRY
    n = (a - b) / (a + b)
    d, t = lat - _LAT0, lat + _LAT0
    return b * _F0 * ((1 + n + 1.25 * n ** 2 + 1.25 * n ** 3) * d
                      - (3 * n + 3 * n ** 2 + 2.625 * n ** 3) * np.sin(d) * np.cos(t)
                      + (1.875 * n ** 2 + 1.875 * n ** 3) * np.sin(2 * d) * np.cos(2 * t)
                      - (35.0 / 24.0) * n ** 3 * np.sin(3 * d) * np.cos(3 * t))


def latlon_to_bng(lat, lon):
    """Latitude/longitude in degrees (WGS84) -> easting, northing in metres (British National Grid)."""
    lat, lon = np.radians(np.asarray(lat, dtype=float)), np.radians(np.asarray(lon, dtype=float))
    lat, lon = _from_cartesian(*_helmert(*_to_cartesian(lat, lon, _GRS80), to_osgb=True), _AIRY)
    a, b = _AIRY
    e2 = 1 - (b * b) / (a * a)
    sin, cos, tan = np.sin(lat), np.cos(lat), np.tan(lat)
    nu = a * _F0 / np.sqrt(1 - e2 * sin ** 2)
    rho = a * _F0 * (1 - e2) * (1 - e2 * sin ** 2) ** -1.5
    eta2 = nu / rho - 1
    d = lon - _LON0
    north = (_meridional_arc(lat) + _N0 + nu / 2 * sin * cos * d ** 2
             + nu / 24 * sin * cos ** 3 * (5 - tan ** 2 + 9 * eta2) * d ** 4
             + nu / 720 * sin * cos ** 5 * (61 - 58 * tan ** 2 + tan ** 4) * d ** 6)
    east = (_E0 + nu * cos * d + nu / 6 * cos ** 3 * (nu / rho - tan ** 2) * d ** 3
            + nu / 120 * cos ** 5 * (5 - 18 * tan ** 2 + tan ** 4 + 14 * eta2 - 58 * tan ** 2 * eta2) * d ** 5)
    return east, north


def bng_to_latlon(easting, northing):
    """Easting, northing in metres (British National Grid) -> latitude, longitude in degrees (WGS84)."""
    east, north = np.asarray(easting, dtype=float), np.asarray(northing, dtype=float)
    a, b = _AIRY
    e2 = 1 - (b * b) / (a * a)
    lat = _LAT0 + (north - _N0) / (a * _F0)
    for _ in range(12):
        lat = lat + (north - _N0 - _meridional_arc(lat)) / (a * _F0)
    sin, cos, tan = np.sin(lat), np.cos(lat), np.tan(lat)
    nu = a * _F0 / np.sqrt(1 - e2 * sin ** 2)
    rho = a * _F0 * (1 - e2) * (1 - e2 * sin ** 2) ** -1.5
    eta2 = nu / rho - 1
    d = east - _E0
    lat_o = (lat - tan / (2 * rho * nu) * d ** 2
             + tan / (24 * rho * nu ** 3) * (5 + 3 * tan ** 2 + eta2 - 9 * tan ** 2 * eta2) * d ** 4
             - tan / (720 * rho * nu ** 5) * (61 + 90 * tan ** 2 + 45 * tan ** 4) * d ** 6)
    lon_o = (_LON0 + d / (cos * nu) - d ** 3 / (cos * 6 * nu ** 3) * (nu / rho + 2 * tan ** 2)
             + d ** 5 / (cos * 120 * nu ** 5) * (5 + 28 * tan ** 2 + 24 * tan ** 4)
             - d ** 7 / (cos * 5040 * nu ** 7) * (61 + 662 * tan ** 2 + 1320 * tan ** 4 + 720 * tan ** 6))
    lat_w, lon_w = _from_cartesian(*_helmert(*_to_cartesian(lat_o, lon_o, _AIRY), to_osgb=False), _GRS80)
    return np.degrees(lat_w), np.degrees(lon_w)


def load_table(name):
    """Load one of the extra tables in the data folder, for example 'daily_searches_export'."""
    return pd.read_csv(os.path.join(DATA, name if name.endswith(".csv") else name + ".csv"))
