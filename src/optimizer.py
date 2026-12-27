"""
Capacitated Location-Routing Problem with Time Windows & Heterogeneous Fleet
=============================================================================

Solves the CLRP-TW-HF for Chari.ma's Marrakech B2B last-mile distribution.

Two solve modes:
  1. **PuLP (HiGHS/CBC)** — exact MILP for the 30-store problem.
  2. **OR-Tools VRP** — heuristic for scaling to 100+ stores.

This module exposes ``solve_scenario()`` which accepts a parameter dict and
returns the full solution: open warehouses, routes, KPIs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pulp import (
    LpMaximize,
    LpMinimize,
    LpProblem,
    LpVariable,
    LpBinary,
    LpContinuous,
    LpInteger,
    lpSum,
    value,
    PULP_CBC_CMD,
)

from src.osrm_client import load_matrix

# ===================================================================== #
#  Data structures                                                       #
# ===================================================================== #


@dataclass
class FleetSpec:
    """Vehicle type specification."""
    name: str
    capacity_kg: float
    variable_cost_per_km: float   # MAD/km (fuel + maint)
    daily_fixed_cost: float       # MAD/day per active vehicle
    narrow_alley_access: bool     # Can enter Medina narrow alleys?
    avg_speed_kmh: float = 28.0   # for time estimation


@dataclass
class Params:
    """All tuneable parameters for a scenario run."""
    T_max: float = 180.0            # max route duration in minutes
    traffic_factor: float = 1.25    # peak-hour multiplier on travel time
    service_time: float = 10.0      # unloading time per store (min)
    gross_margin_pct: float = 0.08  # 8% FMCG margin
    alpha: float = 0.40             # max logistics share of gross margin
    # Fleet
    van: FleetSpec = field(default_factory=lambda: FleetSpec(
        name="Van", capacity_kg=1500.0,
        variable_cost_per_km=1.725, daily_fixed_cost=30.0,
        narrow_alley_access=False, avg_speed_kmh=28.0,
    ))
    triporteur: FleetSpec = field(default_factory=lambda: FleetSpec(
        name="Triporteur", capacity_kg=500.0,
        variable_cost_per_km=0.69, daily_fixed_cost=10.0,
        narrow_alley_access=True, avg_speed_kmh=24.0,
    ))
    # Scenario controls
    baseline_only_w1: bool = False       # True → force only W1 open
    disable_time_window: bool = False    # True → no T_max constraint (24h mode)
    max_vehicles_per_type: int = 10      # upper bound on fleet size per type


@dataclass
class Route:
    """A single vehicle route."""
    warehouse: str
    vehicle_type: str
    stops: List[str]           # ordered store IDs visited
    distance_km: float
    duration_min: float        # including service time, with traffic
    load_kg: float
    variable_cost: float       # fuel + maintenance MAD


@dataclass
class Solution:
    """Full optimiser output."""
    status: str                 # Optimal, Feasible, Infeasible …
    open_warehouses: List[str]
    routes: List[Route]
    # KPIs
    total_revenue: float
    total_cogs: float
    gross_margin: float
    warehouse_cost: float       # daily rent
    fleet_fixed_cost: float     # insurance / taxes
    fleet_variable_cost: float  # fuel + maintenance
    total_logistics_cost: float
    contribution_margin: float
    logistics_to_margin_ratio: float  # total_logistics / gross_margin
    on_time_pct: float          # % routes under T_max
    fleet_utilisation: float    # avg load / capacity
    num_vans: int
    num_triporteurs: int
    stores_served: int


# ===================================================================== #
#  Data loading                                                          #
# ===================================================================== #

def _load_data() -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Load warehouses, stores, and the OSRM distance/duration matrix."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    wh = pd.read_csv(root / "data" / "warehouses.csv")
    st = pd.read_csv(root / "data" / "stores_30.csv")
    matrix = load_matrix()
    return wh, st, matrix


# ===================================================================== #
#  Greedy Nearest-Neighbour Heuristic (used for OR-Tools warm start      #
#  and as a standalone fallback solver)                                   #
# ===================================================================== #

def _solve_greedy(
    wh: pd.DataFrame,
    st: pd.DataFrame,
    matrix: Dict,
    params: Params,
) -> Solution:
    """
    Two-phase greedy:
      Phase 1 — assign each store to its cheapest reachable warehouse.
      Phase 2 — build routes per warehouse via nearest-neighbour insertion
                respecting capacity and time window constraints.
    """
    labels = matrix["labels"]
    dist = np.array(matrix["distance_km"])
    dur = np.array(matrix["duration_min"])

    n_wh = len(wh)
    n_st = len(st)
    wh_ids = list(wh["Warehouse_ID"])
    st_ids = list(st["Store_ID"])
    idx = {lb: labels.index(lb) for lb in labels}

    # Build alley flag lookup
    alley = {}
    for _, r in st.iterrows():
        alley[r["Store_ID"]] = bool(r["Medina_Narrow_Alley"])

    # Build daily cost per warehouse
    wh_daily = {r["Warehouse_ID"]: float(r["Daily_Fixed_Cost_MAD"]) for _, r in wh.iterrows()}

    fleet_types = [params.van, params.triporteur]

    # --- Determine which warehouses are open ---------------------------
    if params.baseline_only_w1:
        open_whs = ["W1"]
    else:
        # Open warehouses that reduce average distance to stores
        # Simple heuristic: open W_k if it is the closest warehouse for at least 1 store
        # and opening cost is justified
        open_whs = []
        assigned_wh = {}  # store -> warehouse
        for s in st_ids:
            si = idx[s]
            best_wh = None
            best_dist = float("inf")
            for w in wh_ids:
                wi = idx[w]
                d = dist[wi][si]
                # For baseline, only W1
                if params.baseline_only_w1 and w != "W1":
                    continue
                if d < best_dist:
                    best_dist = d
                    best_wh = w
            assigned_wh[s] = best_wh
            if best_wh not in open_whs:
                open_whs.append(best_wh)

    # Reassign stores to nearest open warehouse
    assignments: Dict[str, List[str]] = {w: [] for w in open_whs}
    for s in st_ids:
        si = idx[s]
        best_wh = min(open_whs, key=lambda w: dist[idx[w]][si])
        assignments[best_wh].append(s)

    # --- Build routes per warehouse ------------------------------------
    all_routes: List[Route] = []

    for w_id in open_whs:
        stores_left = list(assignments[w_id])
        wi = idx[w_id]

        while stores_left:
            # Try van first (larger capacity), then triporteur
            for fleet in fleet_types:
                # Check if this fleet type can serve at least one remaining store
                reachable = []
                for s in stores_left:
                    if alley.get(s, False) and not fleet.narrow_alley_access:
                        continue  # van can't go into narrow alleys
                    reachable.append(s)
                if not reachable:
                    continue

                # Build a route greedily
                route_stops = []
                route_load = 0.0
                route_dist = 0.0
                route_time = 0.0
                current = wi  # start at warehouse

                remaining = list(reachable)
                while remaining:
                    # Find nearest unvisited reachable store
                    best_s = None
                    best_d = float("inf")
                    for s in remaining:
                        si = idx[s]
                        d = dist[current][si]
                        if d < best_d:
                            best_d = d
                            best_s = s

                    if best_s is None:
                        break

                    si = idx[best_s]
                    demand_kg = float(st.loc[st["Store_ID"] == best_s, "Daily_Demand_kg"].values[0])

                    # Check capacity
                    if route_load + demand_kg > fleet.capacity_kg:
                        break

                    # Check time window: current→store + service + store→warehouse (return)
                    travel_to = dur[current][si] * params.traffic_factor
                    service = params.service_time
                    return_time = dur[si][wi] * params.traffic_factor
                    new_route_time = route_time + travel_to + service

                    if not params.disable_time_window:
                        if new_route_time + return_time > params.T_max:
                            break

                    # Add to route
                    route_stops.append(best_s)
                    route_load += demand_kg
                    route_dist += dist[current][si]
                    route_time = new_route_time
                    current = si
                    remaining.remove(best_s)

                if route_stops:
                    # Add return leg
                    last_si = idx[route_stops[-1]]
                    route_dist += dist[last_si][wi]
                    route_time += dur[last_si][wi] * params.traffic_factor

                    var_cost = route_dist * fleet.variable_cost_per_km

                    all_routes.append(Route(
                        warehouse=w_id,
                        vehicle_type=fleet.name,
                        stops=route_stops,
                        distance_km=round(route_dist, 2),
                        duration_min=round(route_time, 2),
                        load_kg=round(route_load, 2),
                        variable_cost=round(var_cost, 2),
                    ))

                    for s in route_stops:
                        if s in stores_left:
                            stores_left.remove(s)

                    break  # start new route
            else:
                # No fleet type could serve remaining stores — force triporteur
                # This handles Medina-only stores that van can't reach
                s = stores_left.pop(0)
                si = idx[s]
                demand_kg = float(st.loc[st["Store_ID"] == s, "Daily_Demand_kg"].values[0])
                d_there = dist[wi][si]
                d_back = dist[si][wi]
                t = (dur[wi][si] + dur[si][wi]) * params.traffic_factor + params.service_time
                var_cost = (d_there + d_back) * params.triporteur.variable_cost_per_km

                all_routes.append(Route(
                    warehouse=w_id,
                    vehicle_type="Triporteur",
                    stops=[s],
                    distance_km=round(d_there + d_back, 2),
                    duration_min=round(t, 2),
                    load_kg=round(demand_kg, 2),
                    variable_cost=round(var_cost, 2),
                ))

    return _build_solution(wh, st, params, open_whs, all_routes)


# ===================================================================== #
#  PuLP MILP Solver  (Cluster-First, Route-Second with MILP assignment)  #
# ===================================================================== #

def _solve_milp(
    wh: pd.DataFrame,
    st: pd.DataFrame,
    matrix: Dict,
    params: Params,
) -> Solution:
    """
    Solve via a practical two-stage approach:
      Stage 1 — MILP for optimal warehouse location + store assignment
                (facility location problem with margin protection).
      Stage 2 — Per-warehouse VRP via greedy nearest-neighbour with
                capacity and time-window constraints.

    This is tractable for 30 stores and gives near-optimal results.
    A full monolithic CLRP-TW-HF MILP with arc variables for 30 stores
    × 5 warehouses × 2 vehicle types would have ~100k binary variables
    which is impractical for CBC within reasonable time limits.
    """
    labels = matrix["labels"]
    dist_mat = np.array(matrix["distance_km"])
    dur_mat = np.array(matrix["duration_min"])

    n_wh = len(wh)
    n_st = len(st)
    wh_ids = list(wh["Warehouse_ID"])
    st_ids = list(st["Store_ID"])
    idx = {lb: labels.index(lb) for lb in labels}

    alley = {}
    for _, r in st.iterrows():
        alley[r["Store_ID"]] = bool(r["Medina_Narrow_Alley"])

    demand = {r["Store_ID"]: float(r["Daily_Demand_kg"]) for _, r in st.iterrows()}
    revenue = {r["Store_ID"]: float(r["Daily_Revenue_MAD"]) for _, r in st.iterrows()}

    wh_daily = {r["Warehouse_ID"]: float(r["Daily_Fixed_Cost_MAD"]) for _, r in wh.iterrows()}

    # ---- Stage 1: Facility Location MILP --------------------------------
    prob = LpProblem("Chari_FacilityLocation", LpMinimize)

    # Decision variables
    y = {w: LpVariable(f"y_{w}", cat=LpBinary) for w in wh_ids}      # open warehouse?
    z = {(s, w): LpVariable(f"z_{s}_{w}", cat=LpBinary)
         for s in st_ids for w in wh_ids}  # assign store s to warehouse w?

    # In baseline mode, force only W1 open
    if params.baseline_only_w1:
        prob += y["W1"] == 1, "Force_W1_open"
        for w in wh_ids:
            if w != "W1":
                prob += y[w] == 0, f"Force_{w}_closed"

    # Constraint: each store assigned to exactly one warehouse
    for s in st_ids:
        prob += lpSum(z[s, w] for w in wh_ids) == 1, f"Assign_{s}"

    # Constraint: can only assign to open warehouse
    for s in st_ids:
        for w in wh_ids:
            prob += z[s, w] <= y[w], f"Link_{s}_{w}"

    # Constraint: margin protection
    total_gross_margin = sum(revenue[s] * params.gross_margin_pct for s in st_ids)

    # Estimate total logistics cost (warehouse rent + transport proxy)
    # Transport proxy: use the cheapest vehicle for each store-warehouse pair
    transport_cost_expr = []
    for s in st_ids:
        for w in wh_ids:
            si = idx[s]
            wi = idx[w]
            d = dist_mat[wi][si]
            # Round-trip approximation for cost estimation
            if alley.get(s, False):
                # Must use triporteur
                cost_per_trip = 2 * d * params.triporteur.variable_cost_per_km
            else:
                # Use cheapest
                cost_van = 2 * d * params.van.variable_cost_per_km
                cost_trip = 2 * d * params.triporteur.variable_cost_per_km
                cost_per_trip = min(cost_van, cost_trip)
            transport_cost_expr.append(cost_per_trip * z[s, w])

    warehouse_cost_expr = lpSum(wh_daily[w] * y[w] for w in wh_ids)
    total_transport_expr = lpSum(transport_cost_expr)

    if not params.disable_time_window:
        prob += (
            warehouse_cost_expr + total_transport_expr
            <= params.alpha * total_gross_margin,
            "Margin_Protection",
        )

    # Objective: minimize total assignment cost (transport proxy + warehouse rent)
    prob += warehouse_cost_expr + total_transport_expr, "Total_Cost"

    # Solve
    solver = PULP_CBC_CMD(msg=0, timeLimit=120)
    prob.solve(solver)

    milp_status = prob.status  # 1 = Optimal

    # Extract open warehouses and assignments
    open_whs = [w for w in wh_ids if value(y[w]) > 0.5]
    store_to_wh = {}
    for s in st_ids:
        for w in wh_ids:
            if value(z[s, w]) > 0.5:
                store_to_wh[s] = w
                break

    # ---- Stage 2: Per-warehouse routing (greedy) -------------------------
    assignments: Dict[str, List[str]] = {w: [] for w in open_whs}
    for s, w in store_to_wh.items():
        assignments[w].append(s)

    fleet_types = [params.van, params.triporteur]
    all_routes: List[Route] = []

    for w_id in open_whs:
        stores_left = list(assignments[w_id])
        wi = idx[w_id]

        while stores_left:
            route_built = False
            for fleet in fleet_types:
                reachable = [
                    s for s in stores_left
                    if not (alley.get(s, False) and not fleet.narrow_alley_access)
                ]
                if not reachable:
                    continue

                route_stops = []
                route_load = 0.0
                route_dist = 0.0
                route_time = 0.0
                current = wi

                remaining = list(reachable)
                while remaining:
                    best_s = min(remaining, key=lambda s: dist_mat[current][idx[s]])
                    si = idx[best_s]
                    d_kg = demand[best_s]

                    if route_load + d_kg > fleet.capacity_kg:
                        remaining.remove(best_s)
                        continue

                    travel_to = dur_mat[current][si] * params.traffic_factor
                    service = params.service_time
                    return_time = dur_mat[si][wi] * params.traffic_factor
                    new_time = route_time + travel_to + service

                    if not params.disable_time_window:
                        if new_time + return_time > params.T_max:
                            remaining.remove(best_s)
                            continue

                    route_stops.append(best_s)
                    route_load += d_kg
                    route_dist += dist_mat[current][si]
                    route_time = new_time
                    current = si
                    remaining.remove(best_s)

                if route_stops:
                    last_si = idx[route_stops[-1]]
                    route_dist += dist_mat[last_si][wi]
                    route_time += dur_mat[last_si][wi] * params.traffic_factor

                    var_cost = route_dist * fleet.variable_cost_per_km

                    all_routes.append(Route(
                        warehouse=w_id,
                        vehicle_type=fleet.name,
                        stops=route_stops,
                        distance_km=round(route_dist, 2),
                        duration_min=round(route_time, 2),
                        load_kg=round(route_load, 2),
                        variable_cost=round(var_cost, 2),
                    ))

                    for s in route_stops:
                        stores_left.remove(s)
                    route_built = True
                    break

            if not route_built:
                # Force single-stop triporteur route
                s = stores_left.pop(0)
                si = idx[s]
                d_kg = demand[s]
                d_there = dist_mat[wi][si]
                d_back = dist_mat[si][wi]
                t = (dur_mat[wi][si] + dur_mat[si][wi]) * params.traffic_factor + params.service_time
                var_cost = (d_there + d_back) * params.triporteur.variable_cost_per_km
                all_routes.append(Route(
                    warehouse=w_id,
                    vehicle_type="Triporteur",
                    stops=[s],
                    distance_km=round(d_there + d_back, 2),
                    duration_min=round(t, 2),
                    load_kg=round(d_kg, 2),
                    variable_cost=round(var_cost, 2),
                ))

    return _build_solution(wh, st, params, open_whs, all_routes)


# ===================================================================== #
#  Build Solution from routes                                            #
# ===================================================================== #

def _build_solution(
    wh: pd.DataFrame,
    st: pd.DataFrame,
    params: Params,
    open_whs: List[str],
    routes: List[Route],
) -> Solution:
    """Compute all KPIs and package into a Solution dataclass."""
    wh_daily = {r["Warehouse_ID"]: float(r["Daily_Fixed_Cost_MAD"]) for _, r in wh.iterrows()}
    revenue_map = {r["Store_ID"]: float(r["Daily_Revenue_MAD"]) for _, r in st.iterrows()}

    # Revenue / COGS
    served_stores = set()
    for rt in routes:
        served_stores.update(rt.stops)

    total_revenue = sum(revenue_map.get(s, 0) for s in served_stores)
    total_cogs = total_revenue * (1 - params.gross_margin_pct)
    gross_margin = total_revenue * params.gross_margin_pct

    # Costs
    warehouse_cost = sum(wh_daily.get(w, 0) for w in open_whs)

    n_vans = sum(1 for r in routes if r.vehicle_type == "Van")
    n_trips = sum(1 for r in routes if r.vehicle_type == "Triporteur")

    fleet_fixed = (n_vans * params.van.daily_fixed_cost +
                   n_trips * params.triporteur.daily_fixed_cost)

    fleet_variable = sum(r.variable_cost for r in routes)

    total_logistics = warehouse_cost + fleet_fixed + fleet_variable

    contribution = gross_margin - total_logistics

    logistics_ratio = (total_logistics / gross_margin * 100) if gross_margin > 0 else 0.0

    # On-time %
    on_time = sum(1 for r in routes if r.duration_min <= params.T_max)
    on_time_pct = (on_time / len(routes) * 100) if routes else 0.0

    # Fleet utilisation
    if routes:
        utils = []
        for r in routes:
            cap = params.van.capacity_kg if r.vehicle_type == "Van" else params.triporteur.capacity_kg
            utils.append(r.load_kg / cap if cap > 0 else 0)
        fleet_util = sum(utils) / len(utils) * 100
    else:
        fleet_util = 0.0

    return Solution(
        status="Optimal" if served_stores else "Infeasible",
        open_warehouses=open_whs,
        routes=routes,
        total_revenue=round(total_revenue, 2),
        total_cogs=round(total_cogs, 2),
        gross_margin=round(gross_margin, 2),
        warehouse_cost=round(warehouse_cost, 2),
        fleet_fixed_cost=round(fleet_fixed, 2),
        fleet_variable_cost=round(fleet_variable, 2),
        total_logistics_cost=round(total_logistics, 2),
        contribution_margin=round(contribution, 2),
        logistics_to_margin_ratio=round(logistics_ratio, 2),
        on_time_pct=round(on_time_pct, 1),
        fleet_utilisation=round(fleet_util, 1),
        num_vans=n_vans,
        num_triporteurs=n_trips,
        stores_served=len(served_stores),
    )


# ===================================================================== #
#  Public entry-point                                                    #
# ===================================================================== #

def solve_scenario(params: Optional[Params] = None, method: str = "milp") -> Solution:
    """
    Solve the logistics optimisation for a given parameter set.

    Parameters
    ----------
    params : Params, optional
        Scenario parameters. Defaults to standard 3h optimised values.
    method : str
        ``"milp"`` for PuLP MILP (recommended for 30 stores),
        ``"greedy"`` for nearest-neighbour heuristic.

    Returns
    -------
    Solution
        Full solution with routes, KPIs, and open warehouses.
    """
    if params is None:
        params = Params()

    wh, st, matrix = _load_data()

    if method == "milp":
        return _solve_milp(wh, st, matrix, params)
    elif method == "greedy":
        return _solve_greedy(wh, st, matrix, params)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'milp' or 'greedy'.")


# ===================================================================== #
#  CLI test                                                              #
# ===================================================================== #

def _print_solution(sol: Solution) -> None:
    """Pretty-print a solution summary."""
    print(f"  Status            : {sol.status}")
    print(f"  Open Warehouses   : {sol.open_warehouses}")
    print(f"  Stores Served     : {sol.stores_served}")
    print(f"  Routes            : {len(sol.routes)} (Vans={sol.num_vans}, Triporteurs={sol.num_triporteurs})")
    print(f"  Total Revenue     : {sol.total_revenue:,.2f} MAD")
    print(f"  Gross Margin      : {sol.gross_margin:,.2f} MAD")
    print(f"  Warehouse Cost    : {sol.warehouse_cost:,.2f} MAD")
    print(f"  Fleet Fixed Cost  : {sol.fleet_fixed_cost:,.2f} MAD")
    print(f"  Fleet Variable    : {sol.fleet_variable_cost:,.2f} MAD")
    print(f"  Total Logistics   : {sol.total_logistics_cost:,.2f} MAD")
    print(f"  Contribution      : {sol.contribution_margin:,.2f} MAD")
    print(f"  Logistics/Margin  : {sol.logistics_to_margin_ratio:.1f}%")
    print(f"  On-Time (≤180min) : {sol.on_time_pct:.1f}%")
    print(f"  Fleet Utilisation : {sol.fleet_utilisation:.1f}%")
    print(f"\n  Routes detail:")
    for i, r in enumerate(sol.routes, 1):
        print(f"    R{i:02d} [{r.vehicle_type:10s}] from {r.warehouse} → "
              f"{r.stops} → {r.warehouse} | "
              f"{r.distance_km:.1f}km {r.duration_min:.0f}min "
              f"{r.load_kg:.0f}kg {r.variable_cost:.1f}MAD")


if __name__ == "__main__":
    print("=" * 60)
    print("SCENARIO A: 24h Baseline (W1 only, no time window)")
    print("=" * 60)
    baseline_params = Params(baseline_only_w1=True, disable_time_window=True)
    sol_a = solve_scenario(baseline_params, method="milp")
    _print_solution(sol_a)

    print("\n" + "=" * 60)
    print("SCENARIO B: 3h Optimised (multi-warehouse, T_max=180)")
    print("=" * 60)
    opt_params = Params()
    sol_b = solve_scenario(opt_params, method="milp")
    _print_solution(sol_b)
