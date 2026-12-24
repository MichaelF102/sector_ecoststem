"""Page: are there more roles than chance alone produces?"""

from dataclasses import replace

import pandas as pd
import streamlit as st

import main as eco
from dashboard import load_returns, sample_note, show_figure

NULLS = {
    "Months shuffled jointly": "shuffle",
    "Sectors shifted independently": "shift",
}
NULL_HELP = {
    "shuffle": "Whole months are reordered, the same way for every sector. Same-month correlations and "
               "volatilities survive; any lead from one month to the next is destroyed.",
    "shift": "Each sector is moved in time by its own random offset. Each sector's own pattern survives; "
             "every link between sectors is destroyed, same-month correlation included.",
}


@st.cache_data(show_spinner=f"Simulating {eco.NULL_DRAWS} histories")
def simulate(null: str, lag: int, threshold: float) -> tuple[pd.DataFrame, dict[str, float]]:
    returns = load_returns()
    p = replace(eco.BASELINE, lag=lag, leader_threshold=threshold)
    return eco.simulate_null(returns, p, null, eco.NULL_DRAWS), eco.observed_stats(returns, p)


st.title("Signal or noise")
st.caption("The role rules are applied to simulated histories that contain no lead-lag links. "
           "If the real history looks like the simulated ones, the roles are not evidence of structure.")

with st.sidebar:
    st.header("Controls")
    label = st.radio("Simulated histories", list(NULLS))
    lag = st.slider("Lead-lag window (months)", 1, 3, eco.BASELINE.lag)
    threshold = st.slider("Leader threshold (correlation cutoff)", 0.10, 0.50, eco.BASELINE.leader_threshold, 0.05)
    st.caption(sample_note())

null = NULLS[label]
st.write(NULL_HELP[null])
sim, observed = simulate(null, lag, threshold)

rows = []
for stat, obs in observed.items():
    tail = "lower" if stat == "Mean Transition Rate" else "upper"
    rows.append({
        "Statistic": stat,
        "Observed": obs,
        "Chance average": sim[stat].mean(),
        "Chance 5%": sim[stat].quantile(0.05),
        "Chance 95%": sim[stat].quantile(0.95),
        "Structure would show as": "a higher value" if tail == "upper" else "a lower value",
        "p-value": eco._p_value(sim[stat], obs, tail),
    })
table = pd.DataFrame(rows).set_index("Statistic")

HEADLINE = {"Mean # Leaders": "Leaders per year", "Mean # Followers": "Followers per year",
            "Mean Transition Rate": "Share of roles changing each year"}
beyond = [HEADLINE[s] for s in HEADLINE if table.loc[s, "p-value"] < eco.SIGNIFICANCE]
if beyond:
    st.warning(f"Beyond chance at the 5% level: {', '.join(beyond)}. With three statistics and several "
               "settings to try, an occasional result like this is expected even in random data.")
else:
    st.info("None of the three headline statistics is beyond chance at the 5% level. This means no structure "
            "was detected, not that none exists: weak links could go unnoticed.")

for col, (stat, name) in zip(st.columns(3), HEADLINE.items()):
    with col:
        st.metric(name, f"{observed[stat]:.2f}",
                  help=f"Average over simulated histories: {sim[stat].mean():.2f}")
        show_figure(eco.plot_null_histogram(sim[stat], observed[stat], name))
        st.caption(f"p = {table.loc[stat, 'p-value']:.3f}")

st.subheader("All statistics")
st.dataframe(table.style.format(precision=3), width="stretch")
