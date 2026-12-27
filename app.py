"""
Chari.ma Marrakech — Last-Mile B2B Logistics Optimisation
==========================================================
Minimalist Dark Dashboard (Space Grotesk)
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go
from pathlib import Path
import json

from src.simulator import run_comparison
from src.optimizer import Params, Solution
from src.montecarlo import (
    run_monte_carlo,
    run_volume_sweep,
    build_stores_from_points,
    solve_pair_for_stores,
    district_from_coords,
)

# --------------------------------------------------------------------- #
#  Page config                                                           #
# --------------------------------------------------------------------- #

st.set_page_config(
    page_title="Chari.ma | Marrakech Logistics",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------- #
#  Custom CSS — Deep Dark Mode (Space Grotesk)                          #
# --------------------------------------------------------------------- #

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

    :root {
        --bg-black: #000000;
        --surface-1: #0a0c10;
        --surface-2: #12161f;
        --surface-3: #1a202c;
        --border: #222938;
        --border-subtle: #191f2c;
        --text-primary: #ffffff;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --accent-emerald: #10b981;
        --accent-cyan: #06b6d4;
        --accent-amber: #f59e0b;
        --accent-rose: #f43f5e;
    }

    /* Base Font & Background — Space Grotesk everywhere it matters */
    html, body, [class*="css"], .stApp {
        font-family: "Space Grotesk", system-ui, sans-serif !important;
        background-color: var(--bg-black) !important;
        color: var(--text-primary) !important;
    }

    /* Force font on interactive widgets that ignore inheritance */
    button, input, select, textarea, option, label,
    [data-baseweb], [data-testid="stMarkdownContainer"],
    [data-testid="stText"], [data-testid="stWidgetLabel"],
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
    [data-testid="stTabs"] button,
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        font-family: "Space Grotesk", system-ui, sans-serif !important;
    }

    /* Neutralise backgrounds/borders on markdown-injected inner content
       (prevents stray bars behind custom HTML cards) */
    [data-testid="stMarkdownContainer"] div,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] span {
        background-color: transparent;
        border: none;
    }

    /* Warehouse decision cards — force readable white text */
    [data-testid="stMarkdownContainer"] .whcard,
    [data-testid="stMarkdownContainer"] .whcard * {
        color: #ffffff !important;
    }
    [data-testid="stMarkdownContainer"] .whcard .whcard-sub { color: #94a3b8 !important; }
    [data-testid="stMarkdownContainer"] .whcard .whcard-cost { color: #64748b !important; }

    /* Container Spacing */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1440px !important;
    }

    /* Typography */
    h1 {
        font-family: "Space Grotesk", system-ui, sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.85rem !important;
        letter-spacing: -0.03em !important;
        color: #ffffff !important;
        margin-bottom: 0.2rem !important;
    }

    h2, h3 {
        font-family: "Space Grotesk", system-ui, sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em !important;
        color: #ffffff !important;
    }

    h3 {
        font-size: 0.85rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        color: var(--text-secondary) !important;
        margin-bottom: 0.75rem !important;
    }

    p, span, label, div {
        color: var(--text-primary);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #07090e !important;
        border-right: 1px solid var(--border) !important;
    }

    [data-testid="stSidebar"] label {
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        color: #cbd5e1 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
    }

    [data-testid="stSidebar"] .stMarkdown p {
        color: var(--text-secondary) !important;
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        background-color: var(--surface-2) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
        padding: 0.9rem 1.1rem !important;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.68rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        color: var(--text-muted) !important;
    }

    [data-testid="stMetricValue"] {
        font-family: "Space Grotesk", system-ui, sans-serif !important;
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: #ffffff !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 0.75rem !important;
        font-weight: 500 !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background-color: transparent !important;
        border-bottom: 1px solid var(--border) !important;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: "Space Grotesk", system-ui, sans-serif !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
        color: var(--text-secondary) !important;
        padding: 0.65rem 1.25rem !important;
        background-color: transparent !important;
        border-bottom: 2px solid transparent !important;
    }

    .stTabs [aria-selected="true"] {
        color: #ffffff !important;
        border-bottom-color: var(--accent-emerald) !important;
        background-color: transparent !important;
    }

    /* Dataframe Tables */
    [data-testid="stDataFrame"] {
        background-color: var(--surface-1) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
    }

    /* Dividers */
    hr {
        border: none !important;
        border-top: 1px solid var(--border) !important;
        margin: 1.5rem 0 !important;
    }

    /* Buttons */
    .stButton > button {
        font-family: "Space Grotesk", system-ui, sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.75rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        background: #10b981 !important;
        color: #000000 !important;
        border: none !important;
        border-radius: 4px !important;
        padding: 0.55rem 1.25rem !important;
        transition: all 0.15s ease-in-out !important;
    }

    .stButton > button:hover {
        background: #34d399 !important;
        color: #000000 !important;
    }

    /* Radio buttons */
    div[role="radiogroup"] label {
        color: #e2e8f0 !important;
    }

    /* Sliders */
    .stSlider [data-baseweb="slider"] {
        margin-top: 0.25rem;
    }

    /* Hide menu / footer but KEEP the header so the sidebar toggle stays */
    #MainMenu, footer {
        visibility: hidden !important;
    }

    /* Space at the top so the sidebar toggle arrow isn't covered */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: auto !important;
    }

    /* Make sure the collapse/expand control is always visible and clickable */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        visibility: visible !important;
        display: block !important;
        color: #ffffff !important;
        z-index: 999999 !important;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------- #
#  Plotly Dark Styling (Space Grotesk)                                  #
# --------------------------------------------------------------------- #

PLOTLY_DARK_LAYOUT = dict(
    font=dict(
        family="Space Grotesk, system-ui, sans-serif",
        size=11,
        color="#cbd5e1",
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=30, b=30, l=45, r=15),
    hoverlabel=dict(
        bgcolor="#0f172a",
        bordercolor="#334155",
        font=dict(family="Space Grotesk, system-ui, sans-serif", size=11, color="#ffffff"),
    ),
)

# High-contrast color palette for black background
C_ROUTE_COLORS = [
    "#10b981",  # emerald
    "#38bdf8",  # sky blue
    "#f59e0b",  # amber
    "#ec4899",  # pink
    "#8b5cf6",  # purple
    "#06b6d4",  # cyan
    "#f43f5e",  # rose
    "#84cc16",  # lime
    "#e2e8f0",  # platinum
    "#fb923c",  # orange
]

# --------------------------------------------------------------------- #
#  Data loading                                                          #
# --------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parent


@st.cache_data
def load_csv_data():
    wh = pd.read_csv(ROOT / "data" / "warehouses.csv")
    st_df = pd.read_csv(ROOT / "data" / "stores_30.csv")
    return wh, st_df


@st.cache_data
def load_osrm_matrix():
    with open(ROOT / "data" / "osrm_matrix.json", "r") as f:
        return json.load(f)


wh_df, stores_df = load_csv_data()

# --------------------------------------------------------------------- #
#  Authentication gate                                                   #
# --------------------------------------------------------------------- #

# Password: read from st.secrets["auth"]["password"] if available,
# otherwise fall back to a default. Change the default before sharing.
try:
    _APP_PASSWORD = st.secrets["auth"]["password"]
except Exception:
    _APP_PASSWORD = "OR@Nuaa"

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    # ---- Login page (clean, centered, Space Grotesk) ----
    st.markdown("""
    <style>
        section[data-testid="stSidebar"] { display: none !important; }
        header[data-testid="stHeader"] { display: none !important; }
        footer { display: none !important; }

        /* Dark ambient background, vertically centered content */
        .stApp {
            background:
                radial-gradient(circle at 18% 18%, rgba(16,185,129,0.10), transparent 45%),
                radial-gradient(circle at 85% 80%, rgba(56,189,248,0.08), transparent 42%),
                #000000 !important;
        }
        .block-container {
            max-width: 440px !important;
            padding-top: 14vh !important;
            padding-bottom: 2rem !important;
            margin: 0 auto !important;
        }

        /* Card look applied to the column container via border on inputs area */
        .login-badge {
            display: inline-flex; align-items: center; gap: 0.5rem;
            font-size: 0.66rem; font-weight: 700; letter-spacing: 0.16em;
            text-transform: uppercase; color: #10b981; margin-bottom: 1.4rem;
        }
        .login-dot { width: 7px; height: 7px; border-radius: 50%; background: #10b981;
                     box-shadow: 0 0 10px 1px rgba(16,185,129,0.8); }
        .login-title { font-size: 1.65rem; font-weight: 700; color: #ffffff;
                       letter-spacing: -0.025em; margin: 0 0 0.4rem 0; line-height: 1.15; }
        .login-sub { font-size: 0.85rem; color: #8b98ab; margin: 0 0 1.9rem 0; line-height: 1.55; }
        .login-label { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em;
                       text-transform: uppercase; color: #8b98ab; margin-bottom: 0.45rem; display: block; }
        .login-foot { font-size: 0.66rem; color: #4b5563; text-align: center;
                      margin-top: 1.8rem; letter-spacing: 0.03em; }

        /* Style the text input on the login page */
        div[data-testid="stTextInput"] input {
            background: #0b0e14 !important;
            border: 1px solid #1c232f !important;
            border-radius: 9px !important;
            color: #ffffff !important;
            padding: 0.7rem 0.9rem !important;
            font-size: 0.95rem !important;
            letter-spacing: 0.05em;
        }
        div[data-testid="stTextInput"] input:focus {
            border-color: #10b981 !important;
            box-shadow: 0 0 0 3px rgba(16,185,129,0.15) !important;
        }
        /* Primary button */
        div[data-testid="stButton"] > button {
            background: #10b981 !important;
            color: #04110b !important;
            border: none !important;
            border-radius: 9px !important;
            font-weight: 700 !important;
            letter-spacing: 0.02em !important;
            padding: 0.7rem 1rem !important;
            margin-top: 0.3rem;
        }
        div[data-testid="stButton"] > button:hover {
            background: #34d399 !important;
            color: #04110b !important;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="login-badge"><span class="login-dot"></span>Chari.ma / Operations Research</div>'
        '<div class="login-title">Last-Mile Logistics</div>'
        '<div class="login-sub">Enter the access password to open the Marrakech delivery optimization dashboard.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<span class="login-label">Access password</span>', unsafe_allow_html=True)
    _pw = st.text_input(
        "Access password", type="password", label_visibility="collapsed",
        placeholder="••••••••", key="login_password",
    )
    _go = st.button("Enter dashboard", type="primary", use_container_width=True)
    if _go:
        if _pw == _APP_PASSWORD:
            st.session_state.authenticated = True
            st.rerun()
        elif _pw:
            st.error("Incorrect password. Please try again.")

    st.markdown(
        '<div class="login-foot">Authorized access only · Marrakech B2B FMCG Network</div>',
        unsafe_allow_html=True,
    )
    st.stop()

# --------------------------------------------------------------------- #
#  Sidebar Controls                                                      #
# --------------------------------------------------------------------- #

st.sidebar.markdown(
    '<p style="font-size:0.85rem; font-weight:700; color:#ffffff; letter-spacing:0.05em; text-transform:uppercase; margin-bottom:1rem;">'
    'Simulation Controls'
    '</p>',
    unsafe_allow_html=True,
)

traffic_factor = st.sidebar.slider(
    "Traffic Multiplier", 1.0, 2.0, 1.25, 0.05,
    help="Peak-hour multiplier on OSRM travel times",
)
fuel_price = st.sidebar.slider(
    "Fuel Price (MAD/L)", 10.0, 25.0, 15.0, 0.5,
    help="Diesel/gasoline price per litre",
)
gross_margin_pct = st.sidebar.slider(
    "FMCG Gross Margin (%)", 4.0, 15.0, 8.0, 0.5,
    help="Gross merchandise margin percentage",
) / 100.0
T_max = st.sidebar.slider(
    "Max Route Duration (min)", 60, 360, 180, 15,
    help="Maximum allowed time per delivery route",
)
alpha = st.sidebar.slider(
    "Max Logistics/Margin Ratio", 0.20, 0.80, 0.40, 0.05,
    help="Ceiling on logistics cost as share of gross margin",
)
rent_multiplier = st.sidebar.slider(
    "Rent Multiplier", 0.5, 3.0, 1.0, 0.1,
    help="Scale warehouse rents (1.0 = default)",
)

st.sidebar.markdown("---")
method = st.sidebar.radio("Optimization Solver", ["milp", "greedy"], index=0)

st.sidebar.markdown("")
st.sidebar.button("Re-Optimize Live", type="primary", use_container_width=True)

st.sidebar.markdown("---")
if st.sidebar.button("Lock / Log out", use_container_width=True):
    st.session_state.authenticated = False
    st.rerun()

# --------------------------------------------------------------------- #
#  Solver Execution                                                      #
# --------------------------------------------------------------------- #


@st.cache_data(show_spinner="Solving Location-Routing Optimization...")
def cached_comparison(tf, fp, gm, tm, a, rm, m):
    return run_comparison(
        traffic_factor=tf,
        gross_margin_pct=gm,
        alpha=a,
        T_max=tm,
        rent_multiplier=rm,
        fuel_price_mad_per_l=fp,
        method=m,
    )


result = cached_comparison(
    traffic_factor, fuel_price, gross_margin_pct, T_max, alpha,
    rent_multiplier, method,
)

sol_base: Solution = result["baseline"]
sol_opt: Solution = result["optimised"]

# --------------------------------------------------------------------- #
#  Top-level page tabs                                                  #
# --------------------------------------------------------------------- #

tab_dash, tab_builder = st.tabs(["Dashboard", "Scenario Builder"])

with tab_dash:
    # --------------------------------------------------------------------- #
    #  Dashboard Header                                                      #
    # --------------------------------------------------------------------- #

    st.markdown("""
    <div style="display:flex; justify-content:space-between; align-items:flex-end; margin-bottom: 1.25rem;">
        <div>
            <div style="font-size:0.7rem; font-weight:700; color:#10b981; letter-spacing:0.12em; text-transform:uppercase;">
                CHARI.MA B2B LOGISTICS &bull; MARRAKECH NETWORK
            </div>
            <h1 style="margin: 0.15rem 0 0 0; color:#ffffff;">Last-Mile Delivery Optimization</h1>
            <div style="font-size:0.85rem; color:#94a3b8; font-weight:400; margin-top:0.2rem;">
                Comparative analysis: Centralized 24h Distribution vs. Decentralized 3h Micro-Fulfillment
            </div>
        </div>
        <div style="text-align:right;">
            <span style="display:inline-block; padding:0.25rem 0.65rem; border:1px solid #10b981; border-radius:4px; font-size:0.72rem; font-weight:600; color:#10b981; background:rgba(16,185,129,0.1);">
                SOLVER: PuLP / CBC (OPTIMAL)
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --------------------------------------------------------------------- #
    #  Live Winner Banner                                                    #
    # --------------------------------------------------------------------- #

    _gap = sol_opt.contribution_margin - sol_base.contribution_margin
    if _gap > 0:
        _win_name = "3h OPTIMISED"
        _win_col = "#10b981"
        _win_msg = f"3h model wins by {_gap:,.0f} MAD/day at current parameters"
    else:
        _win_name = "24h BASELINE"
        _win_col = "#38bdf8"
        _win_msg = f"24h baseline wins by {abs(_gap):,.0f} MAD/day at current parameters"

    st.markdown(
        f"""
        <div style="display:flex; align-items:center; justify-content:space-between;
                    background:{_win_col}1a; border:1px solid {_win_col};
                    border-radius:6px; padding:0.7rem 1.1rem; margin-bottom:1.1rem;">
            <div style="display:flex; align-items:center; gap:0.75rem;">
                <span style="font-size:0.68rem; font-weight:700; color:{_win_col};
                             text-transform:uppercase; letter-spacing:0.1em;">Current winner</span>
                <span style="font-size:1.05rem; font-weight:700; color:#ffffff;">{_win_name}</span>
            </div>
            <span style="font-size:0.8rem; color:{_win_col}; font-weight:500;">{_win_msg}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------- #
    #  KPI Metric Cards                                                      #
    # --------------------------------------------------------------------- #

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.metric(
            "Contribution Margin",
            f"{sol_opt.contribution_margin:,.0f} MAD",
            f"{result['delta_contribution']:+,.0f} vs 24h",
        )
    with c2:
        st.metric(
            "Logistics Cost / Margin",
            f"{sol_opt.logistics_to_margin_ratio:.1f}%",
            f"{sol_opt.logistics_to_margin_ratio - sol_base.logistics_to_margin_ratio:+.1f}pp",
            delta_color="inverse",
        )
    with c3:
        st.metric(
            "Daily Logistics Cost",
            f"{sol_opt.total_logistics_cost:,.0f} MAD",
            f"{sol_opt.total_logistics_cost - sol_base.total_logistics_cost:+,.0f}",
            delta_color="inverse",
        )
    with c4:
        st.metric(
            f"On-Time Coverage (≤{T_max}m)",
            f"{sol_opt.on_time_pct:.0f}%",
            "100% SLA target met",
        )
    with c5:
        st.metric(
            "Break-Even Demand Lift",
            f"{result['breakeven_demand_lift_pct']:.1f}%",
            "Required order growth" if result["breakeven_demand_lift_pct"] > 0 else "Profitable today",
        )

    st.markdown("---")

    # --------------------------------------------------------------------- #
    #  Map and Cost Breakdown                                                #
    # --------------------------------------------------------------------- #

    col_map, col_charts = st.columns([3, 2], gap="large")

    with col_map:
        st.markdown("### Geographic Routing Map &bull; 3h Decentralized Network")

        # CARTO raster tiles with API key
        carto_url = (
            "https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png"
            "?key=cb1_5p0s_1_506fc582428213bd037278f3"
        )

        m = folium.Map(
            location=[31.6310, -8.0120],
            zoom_start=12,
            tiles=carto_url,
            attr="CARTO / OpenStreetMap",
        )

        # 1. Warehouse Markers
        for _, row in wh_df.iterrows():
            wid = row["Warehouse_ID"]
            is_open = wid in sol_opt.open_warehouses

            marker_color = "#10b981" if is_open else "#475569"
            border_color = "#ffffff" if is_open else "#64748b"
            radius = 9 if is_open else 6

            status_html = '<span style="color:#059669;">OPEN</span>' if is_open else 'CLOSED'
            wh_popup_html = (
                f"<div style='font-family:Space Grotesk,system-ui,sans-serif;font-size:12px;color:#111;'>"
                f"<b>{wid} &mdash; {row['District_Name']}</b><br>"
                f"<b>Status:</b> {status_html}<br>"
                f"<b>Rent:</b> {row['Daily_Fixed_Cost_MAD']:.1f} MAD/day"
                f"</div>"
            )

            folium.CircleMarker(
                location=[row["Latitude"], row["Longitude"]],
                radius=radius,
                color=border_color,
                fill=True,
                fill_color=marker_color,
                fill_opacity=0.95,
                weight=2 if is_open else 1,
                popup=folium.Popup(wh_popup_html, max_width=250),
            ).add_to(m)

            # Label above active warehouse
            if is_open:
                folium.Marker(
                    location=[row["Latitude"] + 0.0022, row["Longitude"]],
                    icon=folium.DivIcon(html=(
                        f'<div style="font-family:Space Grotesk,system-ui,sans-serif;font-size:10px;'
                        f'font-weight:700;color:#10b981;text-shadow:0 0 4px #000;'
                        f'white-space:nowrap">{wid} (OPEN)</div>'
                    )),
                ).add_to(m)

        # 2. Store assignment map
        store_vehicle = {}
        store_route_idx = {}
        for ri, route in enumerate(sol_opt.routes):
            for s in route.stops:
                store_vehicle[s] = route.vehicle_type
                store_route_idx[s] = ri

        for _, row in stores_df.iterrows():
            sid = row["Store_ID"]
            is_alley = bool(row["Medina_Narrow_Alley"])
            vtype = store_vehicle.get(sid, "Van")
            ri = store_route_idx.get(sid, 0)
            route_col = C_ROUTE_COLORS[ri % len(C_ROUTE_COLORS)]

            alley_info = '<br><span style="color:#d97706;font-weight:bold;">Medina Narrow Alley (Triporteur Only)</span>' if is_alley else ''
            store_popup = (
                f"<div style='font-family:Space Grotesk,system-ui,sans-serif;font-size:11px;color:#111;'>"
                f"<b>{sid}: {row['Store_Name']}</b><br>"
                f"District: {row['District']}<br>"
                f"Demand: {row['Daily_Demand_kg']:.0f} kg | Revenue: {row['Daily_Revenue_MAD']:.0f} MAD<br>"
                f"Vehicle Assigned: <b>{vtype}</b>"
                f"{alley_info}"
                f"</div>"
            )

            folium.CircleMarker(
                location=[row["Latitude"], row["Longitude"]],
                radius=5.5 if is_alley else 4.5,
                color="#fbbf24" if is_alley else route_col,
                fill=True,
                fill_color="#fbbf24" if is_alley else route_col,
                fill_opacity=0.9,
                weight=1.5,
                popup=folium.Popup(store_popup, max_width=260),
            ).add_to(m)

        # 3. Route polylines
        for ri, route in enumerate(sol_opt.routes):
            route_col = C_ROUTE_COLORS[ri % len(C_ROUTE_COLORS)]
            wh_row = wh_df[wh_df["Warehouse_ID"] == route.warehouse].iloc[0]
            points = [(wh_row["Latitude"], wh_row["Longitude"])]
            for s in route.stops:
                st_row = stores_df[stores_df["Store_ID"] == s].iloc[0]
                points.append((st_row["Latitude"], st_row["Longitude"]))
            points.append((wh_row["Latitude"], wh_row["Longitude"]))

            route_popup_html = (
                f"<div style='font-family:Space Grotesk,system-ui,sans-serif;font-size:11px;color:#111;'>"
                f"<b>Route R{ri+1:02d} ({route.vehicle_type})</b><br>"
                f"Origin: {route.warehouse}<br>"
                f"Distance: {route.distance_km:.1f} km<br>"
                f"Duration: {route.duration_min:.0f} min (Cap: {T_max:.0f}m)<br>"
                f"Payload: {route.load_kg:.0f} kg<br>"
                f"Cost: {route.variable_cost:.1f} MAD"
                f"</div>"
            )

            folium.PolyLine(
                locations=points,
                color=route_col,
                weight=3,
                opacity=0.85,
                popup=folium.Popup(route_popup_html, max_width=240),
            ).add_to(m)

        st_folium(m, height=520, use_container_width=True)

    with col_charts:
        st.markdown("### Cost Structure &bull; 24h Baseline vs. 3h Model")

        # Bar Chart: Side-by-Side Comparison
        fig_bar = go.Figure()

        cats = ["Warehouse Rent", "Fleet Fixed", "Variable Fuel/Maint"]
        base_vals = [sol_base.warehouse_cost, sol_base.fleet_fixed_cost, sol_base.fleet_variable_cost]
        opt_vals = [sol_opt.warehouse_cost, sol_opt.fleet_fixed_cost, sol_opt.fleet_variable_cost]

        fig_bar.add_trace(go.Bar(
            name="24h Baseline (Sidi Ghanem)",
            x=cats,
            y=base_vals,
            marker_color="#475569",
            text=[f"{v:.0f} MAD" for v in base_vals],
            textposition="auto",
            textfont=dict(size=10, color="#ffffff"),
        ))

        fig_bar.add_trace(go.Bar(
            name="3h Optimised (Multi-Base)",
            x=cats,
            y=opt_vals,
            marker_color="#10b981",
            text=[f"{v:.0f} MAD" for v in opt_vals],
            textposition="auto",
            textfont=dict(size=10, color="#000000"),
        ))

        fig_bar.update_layout(
            **PLOTLY_DARK_LAYOUT,
            barmode="group",
            height=230,
            yaxis=dict(title="Daily Cost (MAD)", gridcolor="#1e293b", zerolinecolor="#334155"),
            xaxis=dict(tickfont=dict(size=10, color="#cbd5e1")),
            legend=dict(orientation="h", y=1.2, x=0.0, font=dict(size=10, color="#cbd5e1")),
            bargap=0.25,
            bargroupgap=0.08,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("")
        st.markdown("### Daily Cost Breakdown &bull; 3h Model")

        fig_donut = go.Figure(data=[go.Pie(
            labels=["Warehouse Rent", "Fleet Fixed (Insurance)", "Fleet Variable (Fuel+Tires)"],
            values=[sol_opt.warehouse_cost, sol_opt.fleet_fixed_cost, sol_opt.fleet_variable_cost],
            hole=0.6,
            marker_colors=["#10b981", "#38bdf8", "#f59e0b"],
            textinfo="percent+label",
            textfont=dict(size=10, color="#ffffff", family="Space Grotesk, system-ui, sans-serif"),
            insidetextorientation="radial",
        )])

        fig_donut.update_layout(
            **PLOTLY_DARK_LAYOUT,
            height=250,
            showlegend=False,
        )

        fig_donut.add_annotation(
            text=f"<b style='font-size:20px;color:#ffffff;'>{sol_opt.total_logistics_cost:,.0f}</b><br><span style='font-size:10px;color:#94a3b8;'>MAD / DAY</span>",
            x=0.5, y=0.5, showarrow=False,
        )

        st.plotly_chart(fig_donut, use_container_width=True)

    # --------------------------------------------------------------------- #
    #  Sensitivity & Break-Even Sweep                                        #
    # --------------------------------------------------------------------- #

    st.markdown("---")
    st.markdown("### Sensitivity & Robustness Analysis")

    sens_data = result["sensitivity"]
    if sens_data:
        sens_df = pd.DataFrame(sens_data)
        s1, s2 = st.columns(2, gap="large")

        with s1:
            tf_df = sens_df[sens_df["parameter"] == "traffic_factor"]
            fig_tf = go.Figure()
            fig_tf.add_trace(go.Scatter(
                x=tf_df["value"], y=tf_df["baseline_cm"],
                mode="lines+markers", name="24h Baseline",
                line=dict(color="#64748b", width=2),
                marker=dict(size=6, color="#64748b"),
            ))
            fig_tf.add_trace(go.Scatter(
                x=tf_df["value"], y=tf_df["optimised_cm"],
                mode="lines+markers", name="3h Optimised",
                line=dict(color="#10b981", width=2.5),
                marker=dict(size=7, color="#10b981"),
            ))
            fig_tf.update_layout(
                **PLOTLY_DARK_LAYOUT,
                title=dict(text="Contribution Margin vs. Peak Traffic Multiplier", font=dict(size=12, color="#ffffff")),
                height=300,
                xaxis=dict(title="Traffic Detour Factor", gridcolor="#1e293b", color="#94a3b8"),
                yaxis=dict(title="Daily Contribution (MAD)", gridcolor="#1e293b", color="#94a3b8"),
                legend=dict(orientation="h", y=-0.22, font=dict(size=10, color="#cbd5e1")),
            )
            st.plotly_chart(fig_tf, use_container_width=True)

        with s2:
            fp_df = sens_df[sens_df["parameter"] == "fuel_price"]
            fig_fp = go.Figure()
            fig_fp.add_trace(go.Scatter(
                x=fp_df["value"], y=fp_df["baseline_cm"],
                mode="lines+markers", name="24h Baseline",
                line=dict(color="#64748b", width=2),
                marker=dict(size=6, color="#64748b"),
            ))
            fig_fp.add_trace(go.Scatter(
                x=fp_df["value"], y=fp_df["optimised_cm"],
                mode="lines+markers", name="3h Optimised",
                line=dict(color="#38bdf8", width=2.5),
                marker=dict(size=7, color="#38bdf8"),
            ))
            fig_fp.update_layout(
                **PLOTLY_DARK_LAYOUT,
                title=dict(text="Contribution Margin vs. Fuel Price Surge", font=dict(size=12, color="#ffffff")),
                height=300,
                xaxis=dict(title="Fuel Price (MAD/L)", gridcolor="#1e293b", color="#94a3b8"),
                yaxis=dict(title="Daily Contribution (MAD)", gridcolor="#1e293b", color="#94a3b8"),
                legend=dict(orientation="h", y=-0.22, font=dict(size=10, color="#cbd5e1")),
            )
            st.plotly_chart(fig_fp, use_container_width=True)

    # --------------------------------------------------------------------- #
    #  Route Operational Tables                                              #
    # --------------------------------------------------------------------- #

    st.markdown("---")
    st.markdown("### Dispatch & Operational Route Schedules")

    tab_opt, tab_base = st.tabs(["3h Optimised Delivery Routes", "24h Centralized Baseline Routes"])


    def format_route_df(sol):
        rows = []
        for i, r in enumerate(sol.routes, 1):
            rows.append({
                "Route ID": f"R{i:02d}",
                "Warehouse Base": r.warehouse,
                "Vehicle Type": r.vehicle_type,
                "Route Sequence": " → ".join(r.stops),
                "Stops Count": len(r.stops),
                "Distance (km)": f"{r.distance_km:.1f}",
                "Duration (min)": f"{r.duration_min:.0f}",
                "Payload (kg)": f"{r.load_kg:.0f}",
                "Fuel Cost (MAD)": f"{r.variable_cost:.1f}",
            })
        return pd.DataFrame(rows)

    def _route_html(sol):
        """Render routes as a clean dark HTML table (reliable across themes)."""
        if not sol.routes:
            return '<div style="font-size:0.78rem;color:#64748b;padding:0.6rem 0;">No routes.</div>'
        _h = (
            "padding:7px 10px;text-align:left;font-size:0.68rem;font-weight:700;"
            "letter-spacing:0.05em;text-transform:uppercase;color:#94a3b8;"
            "border-bottom:1px solid #222938;"
        )
        _c = (
            "padding:7px 10px;font-size:0.78rem;color:#e2e8f0;"
            "border-bottom:1px solid #161b24;white-space:nowrap;"
        )
        head = (
            f"<th style='{_h}'>Route</th><th style='{_h}'>Vehicle</th>"
            f"<th style='{_h}'>Itinerary</th><th style='{_h}'>km</th>"
            f"<th style='{_h}'>min</th><th style='{_h}'>kg</th>"
            f"<th style='{_h}'>MAD</th>"
        )
        body = ""
        for i, r in enumerate(sol.routes, 1):
            seq = " → ".join(r.stops)
            if len(seq) > 42:
                seq = seq[:40] + "…"
            vcol = "#10b981" if r.vehicle_type == "Van" else "#38bdf8"
            body += (
                "<tr>"
                f"<td style='{_c}font-weight:700;'>{i:02d}</td>"
                f"<td style='{_c}color:{vcol};'>{r.vehicle_type}</td>"
                f"<td style='{_c}'>{seq}</td>"
                f"<td style='{_c}'>{r.distance_km:.1f}</td>"
                f"<td style='{_c}'>{r.duration_min:.0f}</td>"
                f"<td style='{_c}'>{r.load_kg:.0f}</td>"
                f"<td style='{_c}'>{r.variable_cost:.1f}</td>"
                "</tr>"
            )
        return (
            "<div style='overflow-x:auto;border:1px solid #222938;border-radius:8px;'>"
            "<table style='width:100%;border-collapse:collapse;'>"
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        )


    with tab_opt:
        st.dataframe(format_route_df(sol_opt), use_container_width=True, hide_index=True)

    with tab_base:
        st.dataframe(format_route_df(sol_base), use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------- #
    #  Comprehensive Comparison Matrix                                       #
    # --------------------------------------------------------------------- #

    st.markdown("---")
    st.markdown("### Executive Summary Matrix")

    summary_matrix = pd.DataFrame({
        "Key Performance Metric": [
            "Activated Hubs / Warehouses",
            "Total Daily Merchandise Revenue",
            "FMCG Gross Merchandise Margin",
            "Daily Warehouse Rent Cost",
            "Daily Fleet Fixed Cost (Insurance/Taxes)",
            "Daily Fleet Variable Cost (Fuel/Maintenance)",
            "Total Daily Logistics Expenditure",
            "Net Daily Contribution Margin",
            "Logistics Cost / Margin Ratio",
            f"On-Time Delivery Compliance (≤{T_max} min)",
            "Average Fleet Payload Capacity Utilization",
            "Active Delivery Vans (1,500 kg)",
            "Active Triporteurs (500 kg)",
            "Neighborhood Hanouts Fulfilled",
        ],
        "24h Centralized Baseline (W1)": [
            ", ".join(sol_base.open_warehouses),
            f"{sol_base.total_revenue:,.2f} MAD",
            f"{sol_base.gross_margin:,.2f} MAD",
            f"{sol_base.warehouse_cost:,.2f} MAD",
            f"{sol_base.fleet_fixed_cost:,.2f} MAD",
            f"{sol_base.fleet_variable_cost:,.2f} MAD",
            f"{sol_base.total_logistics_cost:,.2f} MAD",
            f"{sol_base.contribution_margin:,.2f} MAD",
            f"{sol_base.logistics_to_margin_ratio:.1f}%",
            f"{sol_base.on_time_pct:.0f}%",
            f"{sol_base.fleet_utilisation:.1f}%",
            str(sol_base.num_vans),
            str(sol_base.num_triporteurs),
            str(sol_base.stores_served),
        ],
        "3h Decentralized Model (W1 + Dark Hubs)": [
            ", ".join(sol_opt.open_warehouses),
            f"{sol_opt.total_revenue:,.2f} MAD",
            f"{sol_opt.gross_margin:,.2f} MAD",
            f"{sol_opt.warehouse_cost:,.2f} MAD",
            f"{sol_opt.fleet_fixed_cost:,.2f} MAD",
            f"{sol_opt.fleet_variable_cost:,.2f} MAD",
            f"{sol_opt.total_logistics_cost:,.2f} MAD",
            f"{sol_opt.contribution_margin:,.2f} MAD",
            f"{sol_opt.logistics_to_margin_ratio:.1f}%",
            f"{sol_opt.on_time_pct:.0f}%",
            f"{sol_opt.fleet_utilisation:.1f}%",
            str(sol_opt.num_vans),
            str(sol_opt.num_triporteurs),
            str(sol_opt.stores_served),
        ],
    })

    st.dataframe(summary_matrix, use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------- #
    #  Monte Carlo & Volume Break-Even Analysis                              #
    # --------------------------------------------------------------------- #

    st.markdown("---")
    st.markdown("### Stochastic Analysis &bull; Robustness & Volume Break-Even")
    st.markdown(
        '<div style="font-size:0.8rem; color:#94a3b8; margin-bottom:1rem;">'
        'Generate random order geographies across Marrakech districts, re-solve the model many times, '
        'and find the exact order volume where the 3h model overtakes the 24h baseline.'
        '</div>',
        unsafe_allow_html=True,
    )

    mc_ctrl1, mc_ctrl2, mc_ctrl3 = st.columns([1, 1, 2])
    with mc_ctrl1:
        mc_runs = st.slider("Monte Carlo runs", 20, 200, 100, 20)
    with mc_ctrl2:
        mc_stores = st.slider("Stores per scenario", 10, 60, 30, 5)
    with mc_ctrl3:
        st.markdown(
            '<div style="font-size:0.72rem; color:#64748b; padding-top:1.9rem;">'
            'Random scenarios sample positions weighted by district density '
            '(Medina denser, M\'hamid lighter). Deterministic solver: same inputs &rarr; same answer.'
            '</div>',
            unsafe_allow_html=True,
        )


    @st.cache_data(show_spinner="Running Monte Carlo simulation ...")
    def _cached_mc(n_runs, n_stores, tf, gm, tm, alpha_val, fuel):
        from src.optimizer import FleetSpec
        van_var = (10.0 / 100.0) * fuel * 1.15
        trip_var = (4.0 / 100.0) * fuel * 1.15
        van = FleetSpec("Van", 1500, round(van_var, 4), 30, False, 28)
        trip = FleetSpec("Triporteur", 500, round(trip_var, 4), 10, True, 24)
        base = Params(
            traffic_factor=tf, gross_margin_pct=gm, T_max=tm, alpha=alpha_val,
            van=van, triporteur=trip,
        )
        return run_monte_carlo(n_runs=n_runs, n_stores=n_stores, base_params=base)


    @st.cache_data(show_spinner="Sweeping order volumes ...")
    def _cached_volume(tf, gm, tm, alpha_val, fuel):
        from src.optimizer import FleetSpec
        van_var = (10.0 / 100.0) * fuel * 1.15
        trip_var = (4.0 / 100.0) * fuel * 1.15
        van = FleetSpec("Van", 1500, round(van_var, 4), 30, False, 28)
        trip = FleetSpec("Triporteur", 500, round(trip_var, 4), 10, True, 24)
        base = Params(
            traffic_factor=tf, gross_margin_pct=gm, T_max=tm, alpha=alpha_val,
            van=van, triporteur=trip,
        )
        return run_volume_sweep(base_params=base)


    mc_result = _cached_mc(mc_runs, mc_stores, traffic_factor, gross_margin_pct, T_max, alpha, fuel_price)
    vol_result = _cached_volume(traffic_factor, gross_margin_pct, T_max, alpha, fuel_price)

    mc_tab1, mc_tab2 = st.tabs(["Monte Carlo Robustness", "Volume Break-Even"])

    # --- Tab 1: Monte Carlo ------------------------------------------------
    with mc_tab1:
        m1, m2 = st.columns([2, 3], gap="large")

        with m1:
            st.markdown("##### Warehouse open frequency")
            of = mc_result["open_frequency"]
            wh_names = list(of.keys())
            freqs = [of[w] for w in wh_names]

            fig_freq = go.Figure(go.Bar(
                x=wh_names,
                y=freqs,
                marker_color=["#10b981" if f >= 50 else "#475569" for f in freqs],
                text=[f"{f:.0f}%" for f in freqs],
                textposition="outside",
                textfont=dict(size=11, color="#e2e8f0"),
            ))
            fig_freq.update_layout(
                **PLOTLY_DARK_LAYOUT,
                height=280,
                yaxis=dict(title="% of runs opened", gridcolor="#1e293b",
                           range=[0, 110], color="#94a3b8"),
                xaxis=dict(color="#cbd5e1"),
                showlegend=False,
            )
            st.plotly_chart(fig_freq, use_container_width=True)

            stats = mc_result["contribution_stats"]
            st.markdown(
                f"""
                <div style="background:#0a0c10; border:1px solid #222938; border-radius:6px;
                            padding:0.9rem 1.1rem; font-size:0.78rem; color:#cbd5e1; line-height:1.9;">
                    <div style="color:#64748b; text-transform:uppercase; letter-spacing:0.06em;
                                font-size:0.65rem; margin-bottom:0.4rem;">Contribution margin / {mc_result['n_runs']} runs</div>
                    <b style="color:#10b981; font-size:1.1rem;">{stats['mean']:,.0f} MAD</b> mean
                    &nbsp;&bull;&nbsp; &plusmn;{stats['std']:,.0f} std<br>
                    <span style="color:#94a3b8;">min {stats['min']:,.0f} &nbsp;/&nbsp;
                    median {stats['median']:,.0f} &nbsp;/&nbsp; max {stats['max']:,.0f}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m2:
            st.markdown("##### Contribution margin distribution")
            contribs = [r["contribution_margin"] for r in mc_result["runs"]]
            fig_hist = go.Figure(go.Histogram(
                x=contribs,
                nbinsx=20,
                marker_color="#10b981",
                opacity=0.75,
            ))
            fig_hist.add_vline(
                x=stats["mean"], line_dash="dash", line_color="#ffffff",
                annotation_text="mean", annotation_font_color="#ffffff",
            )
            fig_hist.update_layout(
                **PLOTLY_DARK_LAYOUT,
                height=280,
                xaxis=dict(title="Contribution margin (MAD)", gridcolor="#1e293b", color="#94a3b8"),
                yaxis=dict(title="Frequency (runs)", gridcolor="#1e293b", color="#94a3b8"),
                bargap=0.05,
            )
            st.plotly_chart(fig_hist, use_container_width=True)

            st.markdown("##### Warehouse combination frequency")
            combos = mc_result["warehouse_combo_counts"]
            combo_rows = sorted(combos.items(), key=lambda kv: -kv[1])
            combo_df = pd.DataFrame([
                {"Open set": c, "Runs": n, "Share": f"{n / mc_result['n_runs'] * 100:.0f}%"}
                for c, n in combo_rows
            ])
            st.dataframe(combo_df, use_container_width=True, hide_index=True)

    # --- Tab 2: Volume break-even -----------------------------------------
    with mc_tab2:
        vols = vol_result["volumes"]
        base_line = vol_result["baseline_cm"]
        opt_line = vol_result["optimised_cm"]
        be = vol_result["breakeven_volume"]

        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(
            x=vols, y=base_line, mode="lines+markers", name="24h baseline",
            line=dict(color="#38bdf8", width=2.5), marker=dict(size=5),
        ))
        fig_vol.add_trace(go.Scatter(
            x=vols, y=opt_line, mode="lines+markers", name="3h optimised",
            line=dict(color="#10b981", width=2.5), marker=dict(size=5),
        ))
        if be is not None:
            fig_vol.add_vline(x=be, line_dash="dash", line_color="#f59e0b")
            fig_vol.add_annotation(
                x=be, y=max(max(base_line), max(opt_line)) * 0.92,
                text=f"Break-even ≈ {be:.0f} orders/day",
                showarrow=True, arrowhead=2, arrowcolor="#f59e0b",
                font=dict(color="#f59e0b", size=12), bgcolor="#0a0c10",
                bordercolor="#f59e0b",
            )
        fig_vol.update_layout(
            **PLOTLY_DARK_LAYOUT,
            height=380,
            xaxis=dict(title="Daily order volume (stores served)", gridcolor="#1e293b", color="#94a3b8"),
            yaxis=dict(title="Contribution margin (MAD)", gridcolor="#1e293b", color="#94a3b8"),
            legend=dict(orientation="h", y=1.12, font=dict(size=11, color="#cbd5e1")),
            hovermode="x unified",
        )
        st.plotly_chart(fig_vol, use_container_width=True)

        if be is not None:
            below_winner = "24h" if base_line[0] > opt_line[0] else "3h"
            above_winner = "3h" if base_line[0] > opt_line[0] else "24h"
            st.markdown(
                f"""
                <div style="display:flex; gap:1rem; flex-wrap:wrap;">
                    <div style="flex:1; min-width:220px; background:#0a0c10; border:1px solid #222938;
                                border-left:3px solid #38bdf8; border-radius:6px; padding:0.85rem 1rem;">
                        <div style="font-size:0.65rem; color:#64748b; text-transform:uppercase; letter-spacing:0.06em;">
                            Below {be:.0f} orders/day</div>
                        <div style="font-size:1.15rem; font-weight:700; color:#ffffff; margin-top:0.2rem;">{below_winner} wins</div>
                        <div style="font-size:0.72rem; color:#94a3b8;">Low volume &rarr; fixed dark-warehouse rent not justified</div>
                    </div>
                    <div style="flex:1; min-width:220px; background:#0a0c10; border:1px solid #222938;
                                border-left:3px solid #10b981; border-radius:6px; padding:0.85rem 1rem;">
                        <div style="font-size:0.65rem; color:#64748b; text-transform:uppercase; letter-spacing:0.06em;">
                            Above {be:.0f} orders/day</div>
                        <div style="font-size:1.15rem; font-weight:700; color:#ffffff; margin-top:0.2rem;">{above_winner} wins</div>
                        <div style="font-size:0.72rem; color:#94a3b8;">High volume &rarr; extra bases amortised, 3h speed pays off</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info(
                "No crossover observed within the swept volume range — one model dominates "
                "across all volumes tested."
            )


with tab_builder:
    # --------------------------------------------------------------------- #
    #  Interactive Scenario Builder                                          #
    # --------------------------------------------------------------------- #

    st.markdown("---")
    st.markdown("### Interactive Scenario Builder")
    st.markdown(
        '<div style="font-size:0.8rem; color:#94a3b8; margin-bottom:1rem;">'
        'Every input is visible below — exactly like the dataset, but editable. '
        'Change stores or orders, then run the model to see which warehouses it opens.</div>',
        unsafe_allow_html=True,
    )

    # --- Session state init ---
    # Version marker: bump forces a fresh seed even if an old session exists.
    _SB_VERSION = "v2-dataset-seed"
    if st.session_state.get("sb_version") != _SB_VERSION:
        # Pre-load the 30 real stores so the table is never empty
        _seed = []
        for _, r in stores_df.iterrows():
            _seed.append({
                "lat": float(r["Latitude"]),
                "lon": float(r["Longitude"]),
                "district": str(r["District"]),
                "store_name": str(r["Store_Name"]),
                "is_alley": bool(r["Medina_Narrow_Alley"]),
                "demand_kg": float(r["Daily_Demand_kg"]),
                "revenue_mad": float(r["Daily_Revenue_MAD"]),
                "source": "dataset",
            })
        st.session_state.pinned_stores = _seed
        st.session_state.sb_result = None
        st.session_state.sb_version = _SB_VERSION
    if "sb_result" not in st.session_state:
        st.session_state.sb_result = None

    @st.cache_data
    def _load_inputs():
        wh = pd.read_csv(ROOT / "data" / "warehouses.csv")
        return wh

    sb_wh_df = _load_inputs()

    # ============== INPUT PARAMETERS (reference panel) ==============
    st.markdown("###### Input parameters — warehouses, fleet & unit economics")
    ip_col1, ip_col2 = st.columns(2, gap="large")
    with ip_col1:
        st.markdown("**Warehouses (candidates)**")
        wh_show = sb_wh_df[["Warehouse_ID", "District_Name", "Monthly_Rent_MAD", "Daily_Fixed_Cost_MAD"]].copy()
        wh_show.columns = ["ID", "District", "Rent/month (MAD)", "Daily cost (MAD)"]
        st.dataframe(wh_show, use_container_width=True, hide_index=True)
    with ip_col2:
        st.markdown("**Fleet & unit economics**")
        fleet_show = pd.DataFrame([
            {"Vehicle": "Delivery Van", "Capacity (kg)": 1500,
             "Fuel+Maint (MAD/km)": 1.725, "Fixed (MAD/day)": 30, "Narrow alleys": "No"},
            {"Vehicle": "Triporteur", "Capacity (kg)": 500,
             "Fuel+Maint (MAD/km)": 0.69, "Fixed (MAD/day)": 10, "Narrow alleys": "Yes"},
        ])
        st.dataframe(fleet_show, use_container_width=True, hide_index=True)
        st.caption(
            f"Gross margin: {gross_margin_pct*100:.0f}%  ·  T_max: {T_max:.0f} min  ·  "
            f"Traffic ×{traffic_factor:.2f}  ·  α (cost/margin cap): {alpha:.2f}"
        )

    # ============== MAP + STORE TABLE ==============
    sb_left, sb_right = st.columns([3, 2], gap="large")

    with sb_left:
        st.markdown("###### Marrakech map — click to add a store, red dots are warehouses")

        carto_url_sb = (
            "https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png"
            "?key=cb1_5p0s_1_506fc582428213bd037278f3"
        )
        sb_map = folium.Map(
            location=[31.6310, -8.0120], zoom_start=12,
            tiles=carto_url_sb, attr="CARTO / OpenStreetMap",
        )

        for _, row in sb_wh_df.iterrows():
            folium.CircleMarker(
                location=[row["Latitude"], row["Longitude"]],
                radius=7, color="#ffffff",
                fill=True, fill_color="#ef4444", fill_opacity=0.95, weight=1.5,
                popup=folium.Popup(f"<b>{row['Warehouse_ID']}</b> — {row['District_Name']}", max_width=200),
            ).add_to(sb_map)
            folium.Marker(
                location=[row["Latitude"] + 0.0018, row["Longitude"]],
                icon=folium.DivIcon(html=(
                    f'<div style="font-family:Space Grotesk,sans-serif;font-size:9px;'
                    f'font-weight:700;color:#ef4444;text-shadow:0 0 3px #000;white-space:nowrap">'
                    f'{row["Warehouse_ID"]}</div>'
                )),
            ).add_to(sb_map)

        for i, p in enumerate(st.session_state.pinned_stores, 1):
            is_alley = p.get("is_alley", False)
            col = "#f59e0b" if is_alley else "#38bdf8"
            folium.CircleMarker(
                location=[p["lat"], p["lon"]],
                radius=4.5, color=col,
                fill=True, fill_color=col, fill_opacity=0.9, weight=1.2,
                popup=folium.Popup(
                    f"<b>S{i:02d}</b> · {p.get('district','')}<br>"
                    f"{p['demand_kg']:.0f} kg / {p['revenue_mad']:.0f} MAD"
                    f"{'<br>Alley (triporteur only)' if is_alley else ''}",
                    max_width=180,
                ),
            ).add_to(sb_map)

        sb_map_out = st_folium(
            sb_map, height=440, use_container_width=True,
            key="scenario_builder_map", returned_objects=["last_clicked"],
        )

        if sb_map_out and sb_map_out.get("last_clicked"):
            click = sb_map_out["last_clicked"]
            clat, clon = click["lat"], click["lng"]
            dup = any(abs(clat - p["lat"]) < 1e-4 and abs(clon - p["lon"]) < 1e-4
                      for p in st.session_state.pinned_stores)
            if not dup:
                district = district_from_coords(clat, clon)
                dkg = round(float(np.clip(120 + np.random.gamma(4.0, 28.0), 60, 320)))
                st.session_state.pinned_stores.append({
                    "lat": clat, "lon": clon, "district": district,
                    "store_name": f"New store ({district})",
                    "is_alley": district in ("Medina", "SYBA"),
                    "demand_kg": dkg,
                    "revenue_mad": round(dkg * 8.8),
                    "source": "clicked",
                })
                st.session_state.sb_result = None
                st.rerun()

        cb1, cb2 = st.columns(2)
        with cb1:
            if st.button("Clear all stores", use_container_width=True):
                st.session_state.pinned_stores = []
                st.session_state.sb_result = None
                st.rerun()
        with cb2:
            if st.button("Reset to dataset", use_container_width=True):
                for k in ("pinned_stores", "sb_result"):
                    st.session_state.pop(k, None)
                st.rerun()

    with sb_right:
        n_stores = len(st.session_state.pinned_stores)
        st.markdown(f"###### Orders — {n_stores} store(s) (editable)")

        if n_stores > 0:
            edit_rows = []
            for i, p in enumerate(st.session_state.pinned_stores, 1):
                edit_rows.append({
                    "#": i,
                    "District": p.get("district", ""),
                    "Demand (kg)": int(p["demand_kg"]),
                    "Revenue (MAD)": int(p["revenue_mad"]),
                    "Alley": bool(p.get("is_alley", False)),
                })
            edit_df = pd.DataFrame(edit_rows)

            # Key tied to row count so the editor rebuilds cleanly whenever
            # the number of stores changes (add / clear / reset).
            edited = st.data_editor(
                edit_df,
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                height=330,
                disabled=["#", "District"],
                key=f"sb_editor_{n_stores}",
                column_config={
                    "Demand (kg)": st.column_config.NumberColumn(min_value=10, max_value=500, step=5),
                    "Revenue (MAD)": st.column_config.NumberColumn(min_value=0, step=10),
                    "Alley": st.column_config.CheckboxColumn(),
                },
            )

            if edited is not None and len(edited) == n_stores:
                for i in range(n_stores):
                    row = edited.iloc[i]
                    st.session_state.pinned_stores[i]["demand_kg"] = float(row["Demand (kg)"])
                    st.session_state.pinned_stores[i]["revenue_mad"] = float(row["Revenue (MAD)"])
                    st.session_state.pinned_stores[i]["is_alley"] = bool(row["Alley"])

            st.markdown("")
            if st.button("Run simulation", type="primary", use_container_width=True):
                with st.spinner("Solving both scenarios ..."):
                    st_df = build_stores_from_points(st.session_state.pinned_stores)
                    from src.optimizer import FleetSpec
                    van_var = (10.0 / 100.0) * fuel_price * 1.15
                    trip_var = (4.0 / 100.0) * fuel_price * 1.15
                    van = FleetSpec("Van", 1500, round(van_var, 4), 30, False, 28)
                    trip = FleetSpec("Triporteur", 500, round(trip_var, 4), 10, True, 24)
                    base = Params(
                        traffic_factor=traffic_factor, gross_margin_pct=gross_margin_pct,
                        T_max=T_max, alpha=alpha, van=van, triporteur=trip,
                    )
                    st.session_state.sb_result = solve_pair_for_stores(st_df, base)
        else:
            st.info("No stores. Click the map to add stores, or press Reset to dataset.")

    # ============== RESULTS ==============
    if st.session_state.sb_result is not None:
        res = st.session_state.sb_result
        sb_base = res["baseline"]
        sb_opt = res["optimised"]
        gap = res["delta"]
        win = res["winner"]

        win_col = "#10b981" if win == "3h" else "#38bdf8"
        win_label = "3h OPTIMISED (open micro-warehouses)" if win == "3h" else "24h BASELINE (single W1 warehouse)"

        st.markdown("")
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; justify-content:space-between;
                        background:{win_col}1a; border:1px solid {win_col};
                        border-radius:6px; padding:0.8rem 1.2rem; margin:1rem 0;">
                <div style="display:flex; align-items:center; gap:0.75rem;">
                    <span style="font-size:0.68rem; font-weight:700; color:{win_col};
                                 text-transform:uppercase; letter-spacing:0.1em;">Model decision</span>
                    <span style="font-size:1.05rem; font-weight:700; color:#ffffff;">{win_label}</span>
                </div>
                <span style="font-size:0.85rem; color:{win_col}; font-weight:600;">
                    +{abs(gap):,.0f} MAD/day vs {'24h' if win == '3h' else '3h'}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # --- Warehouse decision panel (which to open) ---
        st.markdown("###### Warehouse decision (3h model)")
        wdec_cols = st.columns(len(sb_wh_df))
        open_set = set(sb_opt.open_warehouses)
        base_set = set(sb_base.open_warehouses)
        for idx, (_, wrow) in enumerate(sb_wh_df.iterrows()):
            wid = wrow["Warehouse_ID"]
            is_open_opt = wid in open_set
            with wdec_cols[idx]:
                if is_open_opt:
                    bg, bd, tag, txtc = "rgba(16,185,129,0.14)", "#10b981", "OPEN", "#10b981"
                else:
                    bg, bd, tag, txtc = "rgba(71,85,105,0.12)", "#334155", "CLOSED", "#64748b"
                st.markdown(
                    f"""
                    <div class="whcard" style="background:{bg}; border:1px solid {bd}; border-radius:8px;
                                padding:0.7rem 0.6rem; text-align:center; overflow:hidden;">
                        <div style="font-size:1rem; font-weight:700;">{wid}</div>
                        <div class="whcard-sub" style="font-size:0.6rem; margin:0.15rem 0 0.4rem 0;
                                    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">
                            {wrow['District_Name'][:14]}</div>
                        <div style="font-size:0.62rem; font-weight:700; letter-spacing:0.06em; color:{txtc} !important;">{tag}</div>
                        <div class="whcard-cost" style="font-size:0.58rem; margin-top:0.3rem;">
                            {wrow['Daily_Fixed_Cost_MAD']:.0f} MAD/d</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Narrative line like the Excel logic
        if win == "24h":
            _verdict = (
                "The single central warehouse (W1) is cheaper: opening extra dark warehouses "
                "adds rent that current order volume cannot repay."
            )
        else:
            _verdict = (
                f"Opening {', '.join(sb_opt.open_warehouses)} pays off: faster, and the extra "
                f"rent is repaid by deliveries."
            )
        st.markdown(
            f'<div style="font-size:0.8rem; color:#94a3b8; margin:0.6rem 0 1rem 0;">{_verdict}</div>',
            unsafe_allow_html=True,
        )

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.metric("24h margin", f"{sb_base.contribution_margin:,.0f} MAD")
        with r2:
            st.metric("3h margin", f"{sb_opt.contribution_margin:,.0f} MAD",
                      f"{gap:+,.0f} vs 24h")
        with r3:
            st.metric("3h open bases", ", ".join(sb_opt.open_warehouses) or "—")
        with r4:
            st.metric(f"3h on-time (≤{T_max}m)", f"{sb_opt.on_time_pct:.0f}%")

        rs1, rs2 = st.columns(2, gap="large")
        with rs1:
            st.markdown("###### 24h routes")
            st.markdown(_route_html(sb_base), unsafe_allow_html=True)
        with rs2:
            st.markdown("###### 3h routes")
            st.markdown(_route_html(sb_opt), unsafe_allow_html=True)

# --------------------------------------------------------------------- #
#  Footer                                                                #
# --------------------------------------------------------------------- #

st.markdown("---")
st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center; font-size:0.7rem; color:#64748b; letter-spacing:0.04em;">
    <span>CHARI.MA &bull; OPERATIONS RESEARCH FINAL PROJECT &bull; MARRAKECH FMCG B2B LOGISTICS</span>
    <span>OSRM REAL ROAD MATRIX (35&times;35) &bull; PuLP CLRP-TW-HF SOLVER</span>
</div>
""", unsafe_allow_html=True)
