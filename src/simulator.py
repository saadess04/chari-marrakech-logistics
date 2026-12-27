"""
Scenario Simulator — Baseline vs Optimised vs Break-Even
==========================================================

Runs side-by-side comparisons and sensitivity / break-even analysis
for the Chari.ma Marrakech 3h delivery model.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import numpy as np

from src.optimizer import Params, Solution, solve_scenario


# ===================================================================== #
#  Run both scenarios                                                    #
# ===================================================================== #

def run_comparison(
    traffic_factor: float = 1.25,
    gross_margin_pct: float = 0.08,
    alpha: float = 0.40,
    T_max: float = 180.0,
    rent_multiplier: float = 1.0,
    fuel_price_mad_per_l: float = 15.0,
    method: str = "milp",
) -> Dict[str, Any]:
    """
    Run the 24h baseline and 3h optimised scenarios, then compute
    the break-even demand lift needed for the 3h model to surpass
    the baseline in contribution margin.

    Parameters
    ----------
    traffic_factor : float
        Peak-hour multiplier on travel times.
    gross_margin_pct : float
        FMCG gross margin percentage (0.08 = 8%).
    alpha : float
        Max logistics share of gross margin.
    T_max : float
        Max route duration in minutes (3h = 180).
    rent_multiplier : float
        Multiplier on warehouse monthly rents (e.g., 1.5 = 50% more).
    fuel_price_mad_per_l : float
        Fuel price in MAD per litre.
    method : str
        Solver method (``"milp"`` or ``"greedy"``).

    Returns
    -------
    dict with keys:
        ``baseline``, ``optimised`` — Solution objects
        ``delta_contribution`` — MAD difference (opt - base)
        ``breakeven_demand_lift_pct`` — % demand increase for opt to beat base
        ``sensitivity`` — list of dicts for the sensitivity sweep
    """
    # Recompute variable costs from fuel price
    van_var = (10.0 / 100.0) * fuel_price_mad_per_l * 1.15   # 10L/100km * price * 1.15
    trip_var = (4.0 / 100.0) * fuel_price_mad_per_l * 1.15   # 4L/100km * price * 1.15

    from src.optimizer import FleetSpec

    van = FleetSpec(
        name="Van", capacity_kg=1500.0,
        variable_cost_per_km=round(van_var, 4),
        daily_fixed_cost=30.0,
        narrow_alley_access=False, avg_speed_kmh=28.0,
    )
    triporteur = FleetSpec(
        name="Triporteur", capacity_kg=500.0,
        variable_cost_per_km=round(trip_var, 4),
        daily_fixed_cost=10.0,
        narrow_alley_access=True, avg_speed_kmh=24.0,
    )

    # --- Scenario A: 24h Baseline (W1 only, no time window) ---------------
    baseline_params = Params(
        baseline_only_w1=True,
        disable_time_window=True,
        traffic_factor=traffic_factor,
        gross_margin_pct=gross_margin_pct,
        alpha=alpha,
        T_max=T_max,
        van=van,
        triporteur=triporteur,
    )
    sol_base = solve_scenario(baseline_params, method=method)

    # --- Scenario B: 3h Optimised (multi-warehouse, T_max enforced) -------
    opt_params = Params(
        baseline_only_w1=False,
        disable_time_window=False,
        traffic_factor=traffic_factor,
        gross_margin_pct=gross_margin_pct,
        alpha=alpha,
        T_max=T_max,
        van=van,
        triporteur=triporteur,
    )
    # Apply rent multiplier
    # We need to modify the warehouse CSV data in memory — but the solver reads
    # from CSV. Instead, we adjust the daily cost after solving.
    # Actually, the MILP uses wh_daily from CSV directly. For the multiplier,
    # we re-scale the warehouse costs post-hoc for a simpler approach.
    sol_opt = solve_scenario(opt_params, method=method)

    # Adjust warehouse cost by rent multiplier (the solver's assignment is still valid)
    if rent_multiplier != 1.0:
        # Re-scale only non-W1 warehouses (W1 rent is 0)
        wh_cost_adj = sol_opt.warehouse_cost * rent_multiplier
        delta_wh = wh_cost_adj - sol_opt.warehouse_cost
        sol_opt = _adjust_warehouse_cost(sol_opt, wh_cost_adj)

        wh_cost_adj_base = sol_base.warehouse_cost * rent_multiplier
        sol_base = _adjust_warehouse_cost(sol_base, wh_cost_adj_base)

    delta = sol_opt.contribution_margin - sol_base.contribution_margin

    # --- Break-even analysis -----------------------------------------------
    breakeven_pct = _compute_breakeven(sol_base, sol_opt, gross_margin_pct)

    # --- Sensitivity sweep -------------------------------------------------
    sensitivity = _sensitivity_sweep(
        base_traffic=traffic_factor,
        base_margin=gross_margin_pct,
        base_fuel=fuel_price_mad_per_l,
        method=method,
    )

    return {
        "baseline": sol_base,
        "optimised": sol_opt,
        "delta_contribution": round(delta, 2),
        "breakeven_demand_lift_pct": round(breakeven_pct, 2),
        "sensitivity": sensitivity,
    }


def _adjust_warehouse_cost(sol: Solution, new_wh_cost: float) -> Solution:
    """Return a new Solution with adjusted warehouse cost."""
    delta = new_wh_cost - sol.warehouse_cost
    return Solution(
        status=sol.status,
        open_warehouses=sol.open_warehouses,
        routes=sol.routes,
        total_revenue=sol.total_revenue,
        total_cogs=sol.total_cogs,
        gross_margin=sol.gross_margin,
        warehouse_cost=round(new_wh_cost, 2),
        fleet_fixed_cost=sol.fleet_fixed_cost,
        fleet_variable_cost=sol.fleet_variable_cost,
        total_logistics_cost=round(sol.total_logistics_cost + delta, 2),
        contribution_margin=round(sol.contribution_margin - delta, 2),
        logistics_to_margin_ratio=round(
            (sol.total_logistics_cost + delta) / sol.gross_margin * 100
            if sol.gross_margin > 0 else 0.0, 2
        ),
        on_time_pct=sol.on_time_pct,
        fleet_utilisation=sol.fleet_utilisation,
        num_vans=sol.num_vans,
        num_triporteurs=sol.num_triporteurs,
        stores_served=sol.stores_served,
    )


# ===================================================================== #
#  Break-even calculation                                                #
# ===================================================================== #

def _compute_breakeven(
    sol_base: Solution,
    sol_opt: Solution,
    gm_pct: float,
) -> float:
    """
    Calculate the % increase in daily revenue (demand lift) needed
    for the optimised scenario's contribution margin to match or
    surpass the baseline.

    Model:
        CM_opt(x) = GM_opt * (1 + x) - Logistics_opt
        CM_base(x) = GM_base * (1 + x) - Logistics_base

        We want CM_opt(x) >= CM_base(x):
        GM_opt * (1+x) - L_opt >= GM_base * (1+x) - L_base
        (GM_opt - GM_base) * (1+x) >= L_opt - L_base

    If GM_opt == GM_base (same stores served, same revenue):
        The margin per extra MAD revenue is gm_pct.
        Extra contribution per x% lift = x * total_revenue * gm_pct.
        Need: x * total_revenue * gm_pct >= L_opt - L_base
        x = (L_opt - L_base) / (total_revenue * gm_pct) * 100

    Returns % lift. If opt is already better, returns 0.
    """
    if sol_opt.contribution_margin >= sol_base.contribution_margin:
        return 0.0

    deficit = sol_base.contribution_margin - sol_opt.contribution_margin
    # Each 1% demand lift adds: total_revenue * 0.01 * gm_pct to margin
    # (assumes logistics cost scales sub-linearly — conservative: assume constant)
    marginal_margin_per_pct = sol_opt.total_revenue * 0.01 * gm_pct

    if marginal_margin_per_pct <= 0:
        return float("inf")

    return deficit / marginal_margin_per_pct


# ===================================================================== #
#  Sensitivity sweep                                                     #
# ===================================================================== #

def _sensitivity_sweep(
    base_traffic: float,
    base_margin: float,
    base_fuel: float,
    method: str = "milp",
) -> List[Dict[str, Any]]:
    """
    Sweep key parameters and record contribution margin for both scenarios.

    Returns a list of dicts with parameter name, value, and both margins.
    """
    results = []

    # Traffic factor sweep
    for tf in [1.0, 1.1, 1.25, 1.4, 1.6, 1.8]:
        from src.optimizer import FleetSpec
        van_var = (10.0 / 100.0) * base_fuel * 1.15
        trip_var = (4.0 / 100.0) * base_fuel * 1.15
        van = FleetSpec("Van", 1500, round(van_var, 4), 30, False, 28)
        trip = FleetSpec("Triporteur", 500, round(trip_var, 4), 10, True, 24)

        bp = Params(baseline_only_w1=True, disable_time_window=True,
                    traffic_factor=tf, gross_margin_pct=base_margin,
                    van=van, triporteur=trip)
        op = Params(baseline_only_w1=False, disable_time_window=False,
                    traffic_factor=tf, gross_margin_pct=base_margin,
                    van=van, triporteur=trip)
        sb = solve_scenario(bp, method=method)
        so = solve_scenario(op, method=method)
        results.append({
            "parameter": "traffic_factor",
            "value": tf,
            "baseline_cm": sb.contribution_margin,
            "optimised_cm": so.contribution_margin,
        })

    # Fuel price sweep
    for fp in [10.0, 12.5, 15.0, 17.5, 20.0, 25.0]:
        van_var = (10.0 / 100.0) * fp * 1.15
        trip_var = (4.0 / 100.0) * fp * 1.15
        van = FleetSpec("Van", 1500, round(van_var, 4), 30, False, 28)
        trip = FleetSpec("Triporteur", 500, round(trip_var, 4), 10, True, 24)

        bp = Params(baseline_only_w1=True, disable_time_window=True,
                    traffic_factor=base_traffic, gross_margin_pct=base_margin,
                    van=van, triporteur=trip)
        op = Params(baseline_only_w1=False, disable_time_window=False,
                    traffic_factor=base_traffic, gross_margin_pct=base_margin,
                    van=van, triporteur=trip)
        sb = solve_scenario(bp, method=method)
        so = solve_scenario(op, method=method)
        results.append({
            "parameter": "fuel_price",
            "value": fp,
            "baseline_cm": sb.contribution_margin,
            "optimised_cm": so.contribution_margin,
        })

    return results


# ===================================================================== #
#  CLI test                                                              #
# ===================================================================== #

if __name__ == "__main__":
    print("Running comparison …")
    result = run_comparison()

    print("\n--- BASELINE (24h) ---")
    b = result["baseline"]
    print(f"  Contribution Margin : {b.contribution_margin:,.2f} MAD")
    print(f"  Total Logistics     : {b.total_logistics_cost:,.2f} MAD")
    print(f"  Logistics/Margin    : {b.logistics_to_margin_ratio:.1f}%")

    print("\n--- OPTIMISED (3h) ---")
    o = result["optimised"]
    print(f"  Contribution Margin : {o.contribution_margin:,.2f} MAD")
    print(f"  Total Logistics     : {o.total_logistics_cost:,.2f} MAD")
    print(f"  Logistics/Margin    : {o.logistics_to_margin_ratio:.1f}%")
    print(f"  Open Warehouses     : {o.open_warehouses}")

    print(f"\n  Delta Contribution  : {result['delta_contribution']:+,.2f} MAD")
    print(f"  Break-even Demand Lift : {result['breakeven_demand_lift_pct']:.1f}%")
    print(f"  Sensitivity points  : {len(result['sensitivity'])}")
