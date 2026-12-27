"""
Monte Carlo Simulation & Volume Break-Even Analysis
====================================================

Adds stochastic analysis on top of the deterministic CLRP-TW-HF optimizer.

  Part A — Monte Carlo:  Generate random store sets / demands across Marrakech
            districts, solve the 3h model many times, and report how often
            each warehouse is opened (robustness).

  Part B — Volume sweep:  Sweep daily order volume and compute the
            contribution margin of the 24h baseline vs the 3h model at each
            volume, revealing the break-even order count where 3h overtakes 24h.

Random scenarios are generated in the SAME geographic area as the real
warehouses/stores (Marrakech bounding box), with demand volumes drawn from
realistic distributions.
"""

from __future__ import annotations

from dataclasses import asdict, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.optimizer import (
    Params,
    Solution,
    Route,
    FleetSpec,
    _build_solution,
)

# ===================================================================== #
#  Marrakech districts — geographic generation regions                   #
# ===================================================================== #

# (lat_min, lat_max, lon_min, lon_max, weight)
# Approximation of each Marrakech district's bounding box + relative density.
DISTRICT_REGIONS = {
    "Medina":    (31.6150, 31.6350, -7.9950, -7.9750, 1.15),
    "Gueliz":    (31.6300, 31.6500, -8.0200, -8.0050, 1.00),
    "Massira":   (31.6180, 31.6380, -8.0650, -8.0450, 0.95),
    "Targa":     (31.6430, 31.6560, -8.0570, -8.0430, 0.70),
    "Daoudiate": (31.6450, 31.6650, -8.0180, -7.9870, 0.85),
    "SYBA":      (31.6020, 31.6160, -7.9840, -7.9680, 0.75),
    "M'hamid":   (31.5870, 31.6070, -8.0540, -8.0320, 0.55),
    "Hivernage": (31.6180, 31.6280, -8.0200, -8.0100, 0.60),
}

DISTRICT_NAMES = list(DISTRICT_REGIONS.keys())
DISTRICT_WEIGHTS = np.array([DISTRICT_REGIONS[d][4] for d in DISTRICT_NAMES])
DISTRICT_WEIGHTS = DISTRICT_WEIGHTS / DISTRICT_WEIGHTS.sum()

# ===================================================================== #
#  Haversine (independent of cached matrix)                              #
# ===================================================================== #

_EARTH_RADIUS_KM = 6371.0
_DETOUR = 1.35


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _build_geo_matrix(coords: List[Tuple[float, float]],
                      avg_speed_kmh: float = 28.0):
    """Distance (km, detour-adjusted) and duration (min) matrices."""
    n = len(coords)
    dist = np.zeros((n, n))
    dur = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = _haversine_km(coords[i][0], coords[i][1],
                              coords[j][0], coords[j][1]) * _DETOUR
            t = d / avg_speed_kmh * 60.0
            dist[i][j] = dist[j][i] = d
            dur[i][j] = dur[j][i] = t
    return dist, dur


# ===================================================================== #
#  Synthetic scenario generator                                          #
# ===================================================================== #

def generate_random_scenario(
    wh_df: pd.DataFrame,
    n_stores: int,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Generate `n_stores` random stores across Marrakech districts.

    Each store gets:
      - random position inside a district bounding box
      - daily demand (kg) drawn from a log-normal-like distribution
      - daily revenue correlated with demand
      - narrow-alley flag (Medina & SYBA more likely)

    Returns a store DataFrame and a geometry matrix dict.
    """
    districts = rng.choice(DISTRICT_NAMES, size=n_stores, p=DISTRICT_WEIGHTS)

    labels = list(wh_df["Warehouse_ID"])
    coords = [(float(r["Latitude"]), float(r["Longitude"]))
              for _, r in wh_df.iterrows()]

    rows = []
    for i, dist_name in enumerate(districts, 1):
        lat_min, lat_max, lon_min, lon_max, _ = DISTRICT_REGIONS[dist_name]
        lat = rng.uniform(lat_min, lat_max)
        lon = rng.uniform(lon_min, lon_max)

        # demand: base 120kg + gamma noise (right-skewed, realistic)
        demand_kg = float(np.clip(120 + rng.gamma(shape=4.0, scale=28.0), 60, 320))
        # revenue ~ 8.8 MAD per kg on average, with noise
        revenue = round(demand_kg * rng.uniform(7.8, 9.4), 0)

        # narrow alley probability depends on district
        alley_p = 0.0
        if dist_name == "Medina":
            alley_p = 0.85
        elif dist_name == "SYBA":
            alley_p = 0.30
        elif dist_name == "M'hamid":
            alley_p = 0.15
        else:
            alley_p = 0.05
        is_alley = bool(rng.random() < alley_p)

        sid = f"R{i:03d}"
        rows.append({
            "Store_ID": sid,
            "District": dist_name,
            "Store_Name": f"Store {sid} ({dist_name})",
            "Latitude": lat,
            "Longitude": lon,
            "Daily_Demand_kg": demand_kg,
            "Daily_Revenue_MAD": revenue,
            "COGS_MAD": round(revenue * 0.92, 2),
            "Gross_Margin_MAD": round(revenue * 0.08, 2),
            "Service_Time_min": 10.0,
            "Medina_Narrow_Alley": is_alley,
        })

        coords.append((lat, lon))

    st_df = pd.DataFrame(rows)

    # Build geometry matrix over [warehouses + generated stores]
    dist, dur = _build_geo_matrix(coords)
    matrix = {
        "labels": labels + list(st_df["Store_ID"]),
        "distance_km": dist.tolist(),
        "duration_min": dur.tolist(),
        "source": "haversine_generated",
    }
    return st_df, matrix


# ===================================================================== #
#  Generic solver over an arbitrary store set + matrix                   #
# ===================================================================== #

def _solve_custom(
    wh_df: pd.DataFrame,
    st_df: pd.DataFrame,
    matrix: Dict,
    params: Params,
) -> Solution:
    """
    Two-stage facility-location + greedy routing, identical in spirit to
    optimizer._solve_milp but operating on arbitrary warehouse/store inputs
    and a provided matrix (no hard dependency on data/*.csv).
    """
    from pulp import (
        LpProblem, LpMinimize, LpVariable, LpBinary, lpSum, value, PULP_CBC_CMD,
    )

    labels = matrix["labels"]
    dist_mat = np.array(matrix["distance_km"])
    dur_mat = np.array(matrix["duration_min"])

    wh_ids = list(wh_df["Warehouse_ID"])
    st_ids = list(st_df["Store_ID"])
    idx = {lb: i for i, lb in enumerate(labels)}

    alley = {r["Store_ID"]: bool(r["Medina_Narrow_Alley"])
             for _, r in st_df.iterrows()}
    demand = {r["Store_ID"]: float(r["Daily_Demand_kg"])
              for _, r in st_df.iterrows()}
    revenue = {r["Store_ID"]: float(r["Daily_Revenue_MAD"])
               for _, r in st_df.iterrows()}
    wh_daily = {r["Warehouse_ID"]: float(r["Daily_Fixed_Cost_MAD"])
                for _, r in wh_df.iterrows()}

    # ---- Stage 1: Facility location MILP -----------------------------
    prob = LpProblem("MC_FacilityLocation", LpMinimize)
    y = {w: LpVariable(f"y_{w}", cat=LpBinary) for w in wh_ids}
    z = {(s, w): LpVariable(f"z_{s}_{w}", cat=LpBinary)
         for s in st_ids for w in wh_ids}

    if params.baseline_only_w1:
        prob += y["W1"] == 1
        for w in wh_ids:
            if w != "W1":
                prob += y[w] == 0

    for s in st_ids:
        prob += lpSum(z[s, w] for w in wh_ids) == 1
    for s in st_ids:
        for w in wh_ids:
            prob += z[s, w] <= y[w]

    transport = []
    for s in st_ids:
        for w in wh_ids:
            si, wi = idx[s], idx[w]
            d = dist_mat[wi][si]
            if alley.get(s, False):
                c = 2 * d * params.triporteur.variable_cost_per_km
            else:
                c = min(2 * d * params.van.variable_cost_per_km,
                        2 * d * params.triporteur.variable_cost_per_km)
            transport.append(c * z[s, w])

    wh_cost = lpSum(wh_daily[w] * y[w] for w in wh_ids)
    total_transport = lpSum(transport)

    total_gm = sum(revenue[s] * params.gross_margin_pct for s in st_ids)
    if not params.disable_time_window:
        prob += (wh_cost + total_transport <= params.alpha * total_gm)

    prob += wh_cost + total_transport
    prob.solve(PULP_CBC_CMD(msg=0, timeLimit=30))

    open_whs = [w for w in wh_ids if value(y[w]) > 0.5]
    if not open_whs:  # safety
        open_whs = ["W1"]

    store_to_wh = {}
    for s in st_ids:
        best_w, best_v = open_whs[0], -1
        for w in open_whs:
            v = value(z[s, w])
            if v is not None and v > best_v:
                best_v, best_w = v, w
        store_to_wh[s] = best_w

    # ---- Stage 2: greedy routing per warehouse -----------------------
    assignments = {w: [] for w in open_whs}
    for s, w in store_to_wh.items():
        assignments[w].append(s)

    fleet_types = [params.van, params.triporteur]
    all_routes: List[Route] = []

    for w_id in open_whs:
        stores_left = list(assignments[w_id])
        wi = idx[w_id]

        while stores_left:
            built = False
            for fleet in fleet_types:
                reachable = [s for s in stores_left
                             if not (alley.get(s, False) and not fleet.narrow_alley_access)]
                if not reachable:
                    continue

                stops, load, dist_, time_ = [], 0.0, 0.0, 0.0
                current = wi
                remaining = list(reachable)

                while remaining:
                    best_s = min(remaining, key=lambda s: dist_mat[current][idx[s]])
                    si = idx[best_s]
                    dkg = demand[best_s]
                    if load + dkg > fleet.capacity_kg:
                        remaining.remove(best_s)
                        continue
                    tt = dur_mat[current][si] * params.traffic_factor
                    ret = dur_mat[si][wi] * params.traffic_factor
                    new_t = time_ + tt + params.service_time
                    if not params.disable_time_window:
                        if new_t + ret > params.T_max:
                            remaining.remove(best_s)
                            continue
                    stops.append(best_s)
                    load += dkg
                    dist_ += dist_mat[current][si]
                    time_ = new_t
                    current = si
                    remaining.remove(best_s)

                if stops:
                    last = idx[stops[-1]]
                    dist_ += dist_mat[last][wi]
                    time_ += dur_mat[last][wi] * params.traffic_factor
                    all_routes.append(Route(
                        warehouse=w_id, vehicle_type=fleet.name, stops=stops,
                        distance_km=round(dist_, 2), duration_min=round(time_, 2),
                        load_kg=round(load, 2),
                        variable_cost=round(dist_ * fleet.variable_cost_per_km, 2),
                    ))
                    for s in stops:
                        stores_left.remove(s)
                    built = True
                    break

            if not built:
                s = stores_left.pop(0)
                si = idx[s]
                d_t = dist_mat[wi][si]
                d_b = dist_mat[si][wi]
                t = (dur_mat[wi][si] + dur_mat[si][wi]) * params.traffic_factor + params.service_time
                all_routes.append(Route(
                    warehouse=w_id, vehicle_type="Triporteur", stops=[s],
                    distance_km=round(d_t + d_b, 2), duration_min=round(t, 2),
                    load_kg=round(demand[s], 2),
                    variable_cost=round((d_t + d_b) * params.triporteur.variable_cost_per_km, 2),
                ))

    return _build_solution(wh_df, st_df, params, open_whs, all_routes)


# ===================================================================== #
#  Part A — Monte Carlo robustness study                                 #
# ===================================================================== #

def run_monte_carlo(
    n_runs: int = 100,
    n_stores: int = 30,
    seed: int = 42,
    base_params: Optional[Params] = None,
) -> Dict[str, Any]:
    """
    Run `n_runs` random scenarios through the 3h optimizer.

    Returns
    -------
    dict with:
        ``runs`` — list of per-run dicts (open warehouses, KPI snapshot)
        ``open_frequency`` — {warehouse: fraction of runs it was opened}
        ``contribution_stats`` — mean/std/min/max of contribution margin
        ``warehouse_combo_counts`` — frequency of each open-set combination
        ``n_runs``, ``n_stores``
    """
    if base_params is None:
        base_params = Params()

    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    wh_df = pd.read_csv(root / "data" / "warehouses.csv")

    rng = np.random.default_rng(seed)

    runs: List[Dict] = []
    open_counts = {w: 0 for w in wh_df["Warehouse_ID"]}
    combo_counts: Dict[str, int] = {}
    contributions: List[float] = []
    logistics: List[float] = []
    on_time: List[float] = []

    for k in range(n_runs):
        st_df, matrix = generate_random_scenario(wh_df, n_stores, rng)

        params = Params(
            baseline_only_w1=False,
            disable_time_window=False,
            traffic_factor=base_params.traffic_factor,
            gross_margin_pct=base_params.gross_margin_pct,
            alpha=base_params.alpha,
            T_max=base_params.T_max,
            van=base_params.van,
            triporteur=base_params.triporteur,
        )
        sol = _solve_custom(wh_df, st_df, matrix, params)

        for w in sol.open_warehouses:
            open_counts[w] += 1
        combo = ",".join(sorted(sol.open_warehouses))
        combo_counts[combo] = combo_counts.get(combo, 0) + 1
        contributions.append(sol.contribution_margin)
        logistics.append(sol.total_logistics_cost)
        on_time.append(sol.on_time_pct)

        runs.append({
            "run": k + 1,
            "open_warehouses": sol.open_warehouses,
            "n_open": len(sol.open_warehouses),
            "contribution_margin": sol.contribution_margin,
            "total_logistics": sol.total_logistics_cost,
            "on_time_pct": sol.on_time_pct,
            "stores_served": sol.stores_served,
            "total_revenue": sol.total_revenue,
        })

    contrib_arr = np.array(contributions)
    open_freq = {w: (open_counts[w] / n_runs * 100.0) for w in open_counts}

    return {
        "runs": runs,
        "open_frequency": open_freq,
        "open_counts": open_counts,
        "warehouse_combo_counts": combo_counts,
        "contribution_stats": {
            "mean": float(np.mean(contrib_arr)),
            "std": float(np.std(contrib_arr)),
            "min": float(np.min(contrib_arr)),
            "max": float(np.max(contrib_arr)),
            "median": float(np.median(contrib_arr)),
        },
        "logistics_stats": {
            "mean": float(np.mean(logistics)),
            "min": float(np.min(logistics)),
            "max": float(np.max(logistics)),
        },
        "on_time_stats": {
            "mean": float(np.mean(on_time)),
            "min": float(np.min(on_time)),
            "max": float(np.max(on_time)),
        },
        "n_runs": n_runs,
        "n_stores": n_stores,
    }


# ===================================================================== #
#  Part B — Volume break-even sweep                                      #
# ===================================================================== #

def run_volume_sweep(
    volumes: Optional[List[int]] = None,
    n_scenarios_per_volume: int = 5,
    seed: int = 7,
    base_params: Optional[Params] = None,
) -> Dict[str, Any]:
    """
    For each order volume (# stores served that day), average over several
    random geographic scenarios and compute:
        - 24h baseline contribution margin
        - 3h optimized contribution margin
    Then locate the break-even volume where 3h overtakes 24h.

    Returns dict with per-volume arrays and the interpolated break-even point.
    """
    if base_params is None:
        base_params = Params()

    if volumes is None:
        volumes = list(range(5, 105, 5))  # 5,10,...,100

    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    wh_df = pd.read_csv(root / "data" / "warehouses.csv")

    rng = np.random.default_rng(seed)

    base_cm: List[float] = []
    opt_cm: List[float] = []

    for vol in volumes:
        bases, opts = [], []
        for _ in range(n_scenarios_per_volume):
            st_df, matrix = generate_random_scenario(wh_df, vol, rng)

            p_base = Params(
                baseline_only_w1=True, disable_time_window=True,
                traffic_factor=base_params.traffic_factor,
                gross_margin_pct=base_params.gross_margin_pct,
                alpha=base_params.alpha, T_max=base_params.T_max,
                van=base_params.van, triporteur=base_params.triporteur,
            )
            sb = _solve_custom(wh_df, st_df, matrix, p_base)

            p_opt = Params(
                baseline_only_w1=False, disable_time_window=False,
                traffic_factor=base_params.traffic_factor,
                gross_margin_pct=base_params.gross_margin_pct,
                alpha=base_params.alpha, T_max=base_params.T_max,
                van=base_params.van, triporteur=base_params.triporteur,
            )
            so = _solve_custom(wh_df, st_df, matrix, p_opt)

            bases.append(sb.contribution_margin)
            opts.append(so.contribution_margin)

        base_cm.append(float(np.mean(bases)))
        opt_cm.append(float(np.mean(opts)))

    # Locate break-even: first volume where opt >= base (interpolated)
    breakeven = None
    for i in range(1, len(volumes)):
        if base_cm[i - 1] >= opt_cm[i - 1] and base_cm[i] < opt_cm[i]:
            v0, v1 = volumes[i - 1], volumes[i]
            d0 = base_cm[i - 1] - opt_cm[i - 1]
            d1 = base_cm[i] - opt_cm[i]
            if d0 != d1:
                breakeven = v0 + (v1 - v0) * d0 / (d0 - d1)
            else:
                breakeven = v0
            break

    return {
        "volumes": volumes,
        "baseline_cm": base_cm,
        "optimised_cm": opt_cm,
        "breakeven_volume": breakeven,
        "winner_by_volume": [
            ("3h" if o > b else "24h") for b, o in zip(base_cm, opt_cm)
        ],
    }


# ===================================================================== #
#  Interactive scenario builder helpers                                  #
# ===================================================================== #

def district_from_coords(lat: float, lon: float) -> str:
    """Guess which Marrakech district a (lat, lon) point falls in.

    Returns the district whose bounding box contains the point (first match),
    otherwise the nearest district centre.
    """
    for name, (lat_min, lat_max, lon_min, lon_max, _w) in DISTRICT_REGIONS.items():
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return name

    # Fallback: nearest bounding-box centre
    best, best_d = DISTRICT_NAMES[0], float("inf")
    for name, (lat_min, lat_max, lon_min, lon_max, _w) in DISTRICT_REGIONS.items():
        clat = (lat_min + lat_max) / 2.0
        clon = (lon_min + lon_max) / 2.0
        d = (lat - clat) ** 2 + (lon - clon) ** 2
        if d < best_d:
            best_d, best = d, name
    return best


def build_stores_from_points(
    points: List[Dict[str, Any]],
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Turn a list of user-pinned points into a store DataFrame.

    Each point dict may contain:
        ``lat``, ``lon`` (required)
        ``demand_kg``, ``revenue_mad`` (optional — random if absent)
        ``is_alley`` (optional — auto-guessed by district if absent)

    Returns a DataFrame matching the store-schema used by the optimizer.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    rows = []
    for i, p in enumerate(points, 1):
        lat, lon = float(p["lat"]), float(p["lon"])
        district = p.get("district") or district_from_coords(lat, lon)

        if p.get("demand_kg") is not None:
            demand_kg = float(p["demand_kg"])
        else:
            demand_kg = float(np.clip(120 + rng.gamma(shape=4.0, scale=28.0), 60, 320))

        if p.get("revenue_mad") is not None:
            revenue = float(p["revenue_mad"])
        else:
            revenue = round(demand_kg * rng.uniform(7.8, 9.4), 0)

        if p.get("is_alley") is not None:
            is_alley = bool(p["is_alley"])
        else:
            is_alley = district in ("Medina", "SYBA")

        sid = f"P{i:03d}"
        rows.append({
            "Store_ID": sid,
            "District": district,
            "Store_Name": f"Pinned {sid} ({district})",
            "Latitude": lat,
            "Longitude": lon,
            "Daily_Demand_kg": demand_kg,
            "Daily_Revenue_MAD": revenue,
            "COGS_MAD": round(revenue * 0.92, 2),
            "Gross_Margin_MAD": round(revenue * 0.08, 2),
            "Service_Time_min": 10.0,
            "Medina_Narrow_Alley": is_alley,
        })
    return pd.DataFrame(rows)


def solve_pair_for_stores(
    st_df: pd.DataFrame,
    base_params: Optional[Params] = None,
) -> Dict[str, Any]:
    """Solve BOTH the 24h baseline and 3h optimised model on a custom store set.

    Returns dict with ``baseline`` (Solution), ``optimised`` (Solution),
    ``delta`` (opt - base contribution), ``winner`` ("3h"/"24h"),
    and ``matrix`` (the geometry matrix used).
    """
    if base_params is None:
        base_params = Params()

    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    wh_df = pd.read_csv(root / "data" / "warehouses.csv")

    # Build geometry matrix: [warehouses + custom stores]
    labels = list(wh_df["Warehouse_ID"])
    coords = [(float(r["Latitude"]), float(r["Longitude"])) for _, r in wh_df.iterrows()]
    coords += [(float(r["Latitude"]), float(r["Longitude"])) for _, r in st_df.iterrows()]
    dist, dur = _build_geo_matrix(coords)
    matrix = {
        "labels": labels + list(st_df["Store_ID"]),
        "distance_km": dist.tolist(),
        "duration_min": dur.tolist(),
        "source": "haversine_custom",
    }

    p_base = Params(
        baseline_only_w1=True, disable_time_window=True,
        traffic_factor=base_params.traffic_factor,
        gross_margin_pct=base_params.gross_margin_pct,
        alpha=base_params.alpha, T_max=base_params.T_max,
        van=base_params.van, triporteur=base_params.triporteur,
    )
    sol_base = _solve_custom(wh_df, st_df, matrix, p_base)

    p_opt = Params(
        baseline_only_w1=False, disable_time_window=False,
        traffic_factor=base_params.traffic_factor,
        gross_margin_pct=base_params.gross_margin_pct,
        alpha=base_params.alpha, T_max=base_params.T_max,
        van=base_params.van, triporteur=base_params.triporteur,
    )
    sol_opt = _solve_custom(wh_df, st_df, matrix, p_opt)

    delta = sol_opt.contribution_margin - sol_base.contribution_margin
    return {
        "baseline": sol_base,
        "optimised": sol_opt,
        "delta": round(delta, 2),
        "winner": "3h" if delta >= 0 else "24h",
        "matrix": matrix,
        "wh_df": wh_df,
    }


# ===================================================================== #
#  CLI test                                                              #
# ===================================================================== #

if __name__ == "__main__":
    print("Monte Carlo (20 runs, 30 stores) ...")
    mc = run_monte_carlo(n_runs=20, n_stores=30)
    print("  Open frequency (%):", {k: f"{v:.0f}%" for k, v in mc["open_frequency"].items()})
    print("  Contribution mean:", f"{mc['contribution_stats']['mean']:.0f} MAD")
    print("  Combos:", mc["warehouse_combo_counts"])

    print("\nVolume sweep ...")
    vs = run_volume_sweep()
    print("  Break-even volume:", vs["breakeven_volume"])
    print("  Sample:", list(zip(vs["volumes"][:5], vs["baseline_cm"][:5], vs["optimised_cm"][:5])))
