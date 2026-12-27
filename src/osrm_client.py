"""
OSRM Matrix Client for Marrakech Delivery Network
===================================================

Fetches the real 35x35 road-distance and travel-time matrix from the
public OSRM Table API for 5 warehouses + 30 stores in Marrakech.

Falls back to Haversine * 1.35 detour factor when the API is unavailable.

Usage::

    from src.osrm_client import load_matrix, get_distance, get_duration

    matrix = load_matrix()          # cached after first fetch
    km     = get_distance("W1", "C05")
    mins   = get_duration("W1", "C05")
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_WAREHOUSES_CSV = _PROJECT_ROOT / "data" / "warehouses.csv"
_STORES_CSV = _PROJECT_ROOT / "data" / "stores_30.csv"
_CACHE_FILE = _PROJECT_ROOT / "data" / "osrm_matrix.json"

# ---------------------------------------------------------------------------
# OSRM public demo endpoint
# ---------------------------------------------------------------------------
_OSRM_TABLE_URL = (
    "http://router.project-osrm.org/table/v1/driving/"
    "{coordinates}?annotations=distance,duration"
)

# ---------------------------------------------------------------------------
# Fallback parameters
# ---------------------------------------------------------------------------
_EARTH_RADIUS_KM = 6_371.0
_DETOUR_FACTOR = 1.35
_AVG_SPEED_VAN_KMH = 28.0
_AVG_SPEED_TRIPORTEUR_KMH = 24.0
_DEFAULT_AVG_SPEED_KMH = _AVG_SPEED_VAN_KMH  # used for duration fallback


# ===================================================================== #
#  Coordinate helpers                                                    #
# ===================================================================== #

def _load_coordinates() -> Tuple[List[str], List[Tuple[float, float]]]:
    """Load warehouse and store coordinates from CSV files.

    Returns
    -------
    labels : list[str]
        35 labels — ``["W1", ..., "W5", "C01", ..., "C30"]``.
    coords : list[tuple[float, float]]
        Corresponding ``(latitude, longitude)`` pairs.
    """
    if not _WAREHOUSES_CSV.is_file():
        raise FileNotFoundError(f"Warehouses CSV not found: {_WAREHOUSES_CSV}")
    if not _STORES_CSV.is_file():
        raise FileNotFoundError(f"Stores CSV not found: {_STORES_CSV}")

    wh = pd.read_csv(_WAREHOUSES_CSV)
    st = pd.read_csv(_STORES_CSV)

    labels: List[str] = []
    coords: List[Tuple[float, float]] = []

    for _, row in wh.iterrows():
        labels.append(row["Warehouse_ID"])
        coords.append((float(row["Latitude"]), float(row["Longitude"])))

    for _, row in st.iterrows():
        labels.append(row["Store_ID"])
        coords.append((float(row["Latitude"]), float(row["Longitude"])))

    return labels, coords


# ===================================================================== #
#  Haversine fallback                                                    #
# ===================================================================== #

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in km between two points."""
    lat1, lon1, lat2, lon2 = (math.radians(v) for v in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def _build_haversine_matrix(
    coords: List[Tuple[float, float]],
    detour: float = _DETOUR_FACTOR,
    avg_speed_kmh: float = _DEFAULT_AVG_SPEED_KMH,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Build distance (km) and duration (min) matrices using Haversine.

    Parameters
    ----------
    coords : list of (lat, lon) tuples
    detour : multiplicative detour factor applied to straight-line distance
    avg_speed_kmh : average road speed used to derive travel time

    Returns
    -------
    dist_km : 2-D list  — road-approximated distances in km
    dur_min : 2-D list  — estimated travel times in minutes
    """
    n = len(coords)
    dist_km: List[List[float]] = [[0.0] * n for _ in range(n)]
    dur_min: List[List[float]] = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            d = _haversine_km(coords[i][0], coords[i][1],
                              coords[j][0], coords[j][1]) * detour
            t = (d / avg_speed_kmh) * 60.0  # minutes
            dist_km[i][j] = round(d, 4)
            dist_km[j][i] = round(d, 4)
            dur_min[i][j] = round(t, 4)
            dur_min[j][i] = round(t, 4)

    return dist_km, dur_min


# ===================================================================== #
#  OSRM API                                                              #
# ===================================================================== #

def _fetch_osrm_matrix(
    coords: List[Tuple[float, float]],
) -> Tuple[List[List[float]], List[List[float]]]:
    """Query the OSRM Table API and return distance/duration matrices.

    Parameters
    ----------
    coords : list of (lat, lon) tuples

    Returns
    -------
    dist_km : 2-D list — distances in km (converted from metres)
    dur_min : 2-D list — durations in minutes (converted from seconds)

    Raises
    ------
    RuntimeError
        If the OSRM API returns a non-200 status or an error code.
    """
    # OSRM expects "lon,lat" pairs separated by semicolons.
    coord_str = ";".join(f"{lon},{lat}" for lat, lon in coords)
    url = _OSRM_TABLE_URL.format(coordinates=coord_str)

    response = requests.get(url, timeout=120)

    if response.status_code != 200:
        raise RuntimeError(
            f"OSRM API returned HTTP {response.status_code}: {response.text[:300]}"
        )

    data = response.json()
    if data.get("code") != "Ok":
        raise RuntimeError(
            f"OSRM API error: {data.get('code')} — {data.get('message', 'unknown')}"
        )

    raw_distances = data["distances"]   # metres
    raw_durations = data["durations"]   # seconds

    n = len(coords)
    dist_km = [
        [round((raw_distances[i][j] or 0.0) / 1000.0, 4) for j in range(n)]
        for i in range(n)
    ]
    dur_min = [
        [round((raw_durations[i][j] or 0.0) / 60.0, 4) for j in range(n)]
        for i in range(n)
    ]

    return dist_km, dur_min


# ===================================================================== #
#  Public API                                                            #
# ===================================================================== #

def fetch_matrix(force_refresh: bool = False) -> Dict:
    """Fetch or compute the 35x35 distance/duration matrix.

    1. If a cached JSON exists and *force_refresh* is ``False``, load it.
    2. Otherwise, try the OSRM API.
    3. On API failure, fall back to Haversine * 1.35.

    The result is always cached to ``data/osrm_matrix.json``.

    Returns
    -------
    dict with keys ``labels``, ``distance_km``, ``duration_min``, ``source``.
    """
    if not force_refresh and _CACHE_FILE.is_file():
        return _load_cache()

    labels, coords = _load_coordinates()

    try:
        print("[osrm_client] Querying OSRM Table API for 35 coordinates …")
        dist_km, dur_min = _fetch_osrm_matrix(coords)
        source = "osrm"
        print("[osrm_client] OSRM matrix received successfully.")
    except (RuntimeError, requests.RequestException, KeyError, ValueError) as exc:
        print(f"[osrm_client] OSRM API failed ({exc}). Using Haversine fallback.")
        dist_km, dur_min = _build_haversine_matrix(coords)
        source = "haversine_fallback"

    matrix = {
        "labels": labels,
        "distance_km": dist_km,
        "duration_min": dur_min,
        "source": source,
    }

    _save_cache(matrix)
    return matrix


def load_matrix() -> Dict:
    """Load the matrix from cache if available, otherwise fetch fresh.

    This is the recommended entry point for downstream modules.
    """
    return fetch_matrix(force_refresh=False)


def get_distance(label_i: str, label_j: str, matrix: Optional[Dict] = None) -> float:
    """Return road distance in km between two locations by label.

    Parameters
    ----------
    label_i, label_j : str
        Location labels, e.g. ``"W1"``, ``"C05"``.
    matrix : dict, optional
        Pre-loaded matrix dict. Loaded automatically if not provided.
    """
    if matrix is None:
        matrix = load_matrix()
    i, j = _resolve_indices(label_i, label_j, matrix["labels"])
    return matrix["distance_km"][i][j]


def get_duration(label_i: str, label_j: str, matrix: Optional[Dict] = None) -> float:
    """Return travel time in minutes between two locations by label.

    Parameters
    ----------
    label_i, label_j : str
        Location labels, e.g. ``"W1"``, ``"C05"``.
    matrix : dict, optional
        Pre-loaded matrix dict. Loaded automatically if not provided.
    """
    if matrix is None:
        matrix = load_matrix()
    i, j = _resolve_indices(label_i, label_j, matrix["labels"])
    return matrix["duration_min"][i][j]


# ===================================================================== #
#  Internal helpers                                                      #
# ===================================================================== #

def _resolve_indices(
    label_i: str, label_j: str, labels: List[str]
) -> Tuple[int, int]:
    """Convert label strings to integer indices."""
    try:
        i = labels.index(label_i)
    except ValueError:
        raise KeyError(f"Label '{label_i}' not found. Available: {labels}")
    try:
        j = labels.index(label_j)
    except ValueError:
        raise KeyError(f"Label '{label_j}' not found. Available: {labels}")
    return i, j


def _save_cache(matrix: Dict) -> None:
    """Write the matrix dict to the JSON cache file."""
    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_CACHE_FILE, "w", encoding="utf-8") as fh:
        json.dump(matrix, fh, indent=2)
    print(f"[osrm_client] Matrix cached → {_CACHE_FILE}")


def _load_cache() -> Dict:
    """Read the matrix dict from the JSON cache file."""
    with open(_CACHE_FILE, "r", encoding="utf-8") as fh:
        matrix = json.load(fh)
    print(f"[osrm_client] Loaded cached matrix from {_CACHE_FILE}")
    return matrix


# ===================================================================== #
#  CLI entry-point                                                       #
# ===================================================================== #

if __name__ == "__main__":
    matrix = fetch_matrix(force_refresh=True)

    n = len(matrix["labels"])
    print(f"\nMatrix size : {n} x {n}")
    print(f"Source      : {matrix['source']}")
    print(f"Labels      : {matrix['labels'][:7]} … {matrix['labels'][-3:]}")

    # --- Sample distances / durations --------------------------------- #
    pairs = [
        ("W1", "C01"),
        ("W1", "C15"),
        ("W2", "C12"),
        ("W3", "C22"),
        ("W4", "C17"),
        ("W5", "C30"),
        ("C01", "C05"),
        ("C07", "C28"),
    ]

    print("\n{:<8s} {:<8s} {:>10s} {:>10s}".format(
        "From", "To", "Dist (km)", "Time (min)"))
    print("-" * 40)
    for a, b in pairs:
        d = get_distance(a, b, matrix)
        t = get_duration(a, b, matrix)
        print(f"{a:<8s} {b:<8s} {d:>10.2f} {t:>10.2f}")

    # --- Quick statistics --------------------------------------------- #
    dist_arr = np.array(matrix["distance_km"])
    # Mask the diagonal for stats
    np.fill_diagonal(dist_arr, np.nan)
    print(f"\nDistance stats (off-diagonal, km):")
    print(f"  min  = {np.nanmin(dist_arr):.2f}")
    print(f"  max  = {np.nanmax(dist_arr):.2f}")
    print(f"  mean = {np.nanmean(dist_arr):.2f}")
