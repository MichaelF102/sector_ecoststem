"""Streamlit dashboard for the Sector Ecosystem Model (PULSE Papers, Serial 15).

Run:  streamlit run app.py

All computation comes from main.py. This file holds the ecosystem page and the
navigation; the other pages are in ``views/`` and shared loaders in
``dashboard.py``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st
from pyvis.network import Network

import main as eco
from dashboard import load_returns, sample_note, show_figure


PYVIS_SHAPE = {"Leader": "triangle", "Follower": "dot", "Stabilizer": "square", "Neutral": "diamond"}
PYVIS_FILL = {"Leader": "#000000", "Follower": "#ffffff", "Stabilizer": "#999999", "Neutral": "#ffffff"}


# --------------------------------------------------------------------------
# Cached computation (all of it from main.py)
# --------------------------------------------------------------------------


def _params(lag: int, threshold: float, cap: float) -> eco.Params:
    return replace(eco.BASELINE, lag=lag, leader_threshold=threshold, stabilizer_cap=cap)


@st.cache_data(show_spinner="Classifying roles for every year")
def roles_by_year(lag: int, threshold: float, cap: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rm, _ = eco.annual_roles(load_returns(), _params(lag, threshold, cap))
    return rm, eco.diversity_table(rm)


@st.cache_data(show_spinner="Bootstrapping classification confidence")
def year_snapshot(year: int, lag: int, threshold: float, cap: float) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Classification table and lead-lag matrix for the window ending in that year's December."""
    returns = load_returns()
    p = _params(lag, threshold, cap)
    end_date = next(d for d in eco.evaluation_dates(returns, p) if d.year == year)
    end = returns.index.get_loc(end_date) + 1
    window = returns.iloc[end - p.window:end]
    table = eco.classify_window(window, p, confidence=True)
    lead = eco.leadlag_matrix(window, p.lag, p.method)
    return table, lead, end_date.strftime("%d-%m-%Y")


# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------


def network_html(lead: pd.DataFrame, table: pd.DataFrame, threshold: float) -> str:
    """pyvis network: node size by volatility, shape by role, arrow i -> j where i leads j."""
    roles = table.set_index("Sector")["Role"]
    vol = table.set_index("Sector")["Annualised Vol"]
    vmin, vmax = vol.min(), vol.max()
    net = Network(height="560px", width="100%", directed=True, bgcolor="#ffffff",
                  font_color="#000000", cdn_resources="in_line")
    for sector in lead.index:
        role = roles[sector]
        size = 14 + 26 * (vol[sector] - vmin) / (vmax - vmin + 1e-12)
        net.add_node(sector, label=sector, shape=PYVIS_SHAPE[role], size=size,
                     color={"background": PYVIS_FILL[role], "border": "#000000"}, borderWidth=2,
                     title=f"{sector}: {role}, annualised vol {vol[sector]:.2f}")
    graph = eco.leadlag_graph(lead, threshold)
    for i, j, data in graph.edges(data=True):
        r = data["weight"]
        net.add_edge(i, j, value=r, width=1 + 8 * r, color="#000000", arrows="to",
                     title=f"{i} leads {j}: rho = {r:.2f}")
    net.set_options('{"physics": {"barnesHut": {"springLength": 180}}, "edges": {"smooth": {"type": "curvedCW", "roundness": 0.1}}}')
    return net.generate_html()


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    shown = table[["Sector", "Role", "Avg Forward Cross-Corr", "Avg Lagged Corr", "Annualised Vol",
                   "Classification Confidence", "Sectors Led", "Avg |Contemp Corr|"]].copy()
    for col in shown.columns[2:]:
        if col == "Sectors Led":
            continue
        shown[col] = shown[col].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    return shown


def ecosystem_page() -> None:
    st.title("Sector Ecosystem Model")
    st.caption(f"PULSE Papers, Serial 15, Volume V: Renewal. {load_returns().shape[1]} Nifty sector indices, "
               "monthly log returns, "
               "12-month rolling windows. Roles follow the threshold rules of the paper; the network is a "
               "visualisation, not a centrality model.")

    st.info("At the baseline settings, roles this frequent also appear in random data. "
            "See **Signal or noise** before reading anything into a single year.")

    with st.sidebar:
        st.header("Controls")
        lag = st.slider("Lead-lag window (months)", 1, 3, eco.BASELINE.lag,
                        help="k in rho(i -> j, k) = corr(r_i[t], r_j[t+k])")
        threshold = st.slider("Leader threshold (correlation cutoff)", 0.10, 0.50,
                              eco.BASELINE.leader_threshold, 0.05,
                              help="A leader leads at least 3 sectors with rho above this; "
                                   "followers track the leaders above it.")
        cap = st.slider("Stabilizer correlation cap", 0.10, 0.30, eco.BASELINE.stabilizer_cap, 0.01,
                        help="Stabilizer: average |rho| below this and below-median volatility.")
        role_matrix, diversity = roles_by_year(lag, threshold, cap)
        years = list(role_matrix.columns)
        year = st.selectbox("Year for role snapshot", years, index=len(years) - 1)
        st.caption(sample_note())

    table, lead, end_label = year_snapshot(year, lag, threshold, cap)

    # Row 1: ecosystem network
    st.subheader(f"Ecosystem network, 12 months to {end_label} (lag {lag}M)")
    st.caption("Triangle = Leader, circle = Follower, square = Stabilizer, diamond = Neutral. "
               "Node size = annualised volatility; arrow i -> j where i leads j above the threshold; "
               "edge width = correlation.")
    st.iframe(network_html(lead, table, threshold), height=580)

    # Row 2: lead-lag heatmap | role timeline
    left, right = st.columns(2)
    with left:
        st.subheader("Lead-lag heatmap")
        show_figure(eco.plot_leadlag_heatmap(lead, f"Row leads column at {lag}M, 12 months to {end_label}"))
    with right:
        st.subheader("Role timeline")
        show_figure(eco.plot_role_timeline(role_matrix))

    # Row 3: diversity index
    st.subheader("Ecosystem diversity index")
    show_figure(eco.plot_diversity(diversity))
    st.dataframe(diversity.assign(H_roles=diversity["H_roles"].map(lambda v: f"{v:.2f}")),
                 hide_index=True, width="stretch")

    # Row 4: role classification table
    st.subheader(f"Role classification, {year} (12 months to {end_label})")
    st.dataframe(format_table(table), hide_index=True, width="stretch")
    st.caption(f"Classification confidence: share of {eco.BOOTSTRAP_DRAWS} bootstrap resamples of the "
               "window's month pairs that give the same role. Each window has only "
               f"{eco.BASELINE.window - lag} lead-lag pairs, so roles near a threshold are fragile.")
    if np.all(table["Role"] == "Neutral"):
        st.info("Every sector is Neutral in this window: no sector leads enough others above the threshold, "
                "and none is both weakly correlated and calm.")


def main() -> None:
    st.set_page_config(page_title="Sector Ecosystem Model", layout="wide")
    eco._bw_style()
    st.navigation([
        st.Page(ecosystem_page, title="Ecosystem", default=True),
        st.Page("views/signal_or_noise.py", title="Signal or noise", url_path="signal-or-noise"),
        st.Page("views/robustness.py", title="Robustness", url_path="robustness"),
        st.Page("views/pair_explorer.py", title="Pair explorer", url_path="pair-explorer"),
        st.Page("views/data_health.py", title="Data health", url_path="data-health"),
    ]).run()


main()
