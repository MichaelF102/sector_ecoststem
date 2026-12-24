"""Page: rolling and lead-lag correlation for one pair of sectors."""

import pandas as pd
import streamlit as st

import main as eco
from dashboard import load_returns, sample_note, show_figure

returns = load_returns()
sectors = list(returns.columns)

st.title("Pair explorer")
st.caption("How two sectors move together, and whether one tends to move first.")

with st.sidebar:
    st.header("Controls")
    a = st.selectbox("First sector", sectors, index=0)
    b = st.selectbox("Second sector", [s for s in sectors if s != a], index=0)
    window = st.slider("Rolling window (months)", 12, 36, eco.BASELINE.window, 6)
    lag = st.slider("Lead-lag window (months)", 1, 3, eco.BASELINE.lag)
    st.caption(sample_note())

pair = returns[[a, b]]
same = eco.rolling_pair_correlations(pair, window)[f"{a}-{b}"]
lead = eco.rolling_leadlag(pair, window, lag)
full_lead = eco.leadlag_matrix(pair, lag)
series = [
    (f"{a} and {b}, same month", same, window, pair[a].corr(pair[b]), len(pair)),
    (f"{a} leads {b} by {lag}M", lead[f"{a}->{b}"], window - lag, full_lead.loc[a, b], len(pair) - lag),
    (f"{b} leads {a} by {lag}M", lead[f"{b}->{a}"], window - lag, full_lead.loc[b, a], len(pair) - lag),
]

rows = []
for name, rolling, n, rho, n_full in series:
    lo, hi = eco.fisher_ci(rho, n_full)
    bands = [eco.fisher_ci(r, n) for r in rolling]
    rows.append({
        "Relationship": name,
        "Full-sample correlation": rho,
        "95% low": lo,
        "95% high": hi,
        "Clear of zero?": "Yes" if lo > 0 or hi < 0 else "No",
        "Rolling windows clear of zero": sum(l > 0 or h < 0 for l, h in bands) / len(bands),
    })
st.subheader("Full sample")
st.dataframe(pd.DataFrame(rows).style.format(precision=2)
             .format("{:.0%}", subset=["Rolling windows clear of zero"]), hide_index=True, width="stretch")

st.subheader(f"Rolling {window}-month windows")
show_figure(eco.plot_rolling_correlation(series[0][1], series[0][2], series[0][0]))
for col, (name, rolling, n, _, _) in zip(st.columns(2), series[1:]):
    with col:
        show_figure(eco.plot_rolling_correlation(rolling, n, name))
st.caption(f"Each lead-lag point rests on only {window - lag} month pairs, hence the wide bands. The intervals "
           "are Fisher-z and assume independent, roughly normal months; about 1 in 20 excludes zero by chance, "
           "and neighbouring windows overlap, so a run of them is not independent evidence.")
