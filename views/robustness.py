"""Page: does the main conclusion survive other parameter choices?"""

import numpy as np
import pandas as pd
import streamlit as st

import main as eco
from dashboard import load_returns, sample_note, show_figure

STATS = ["Mean # Leaders", "Mean # Followers"]

st.title("Robustness")
st.caption("Each row changes one setting and repeats the comparison with chance (months shuffled jointly).")
st.sidebar.caption(sample_note())

path = eco.TABLE_DIR / "robustness.csv"
if not path.exists():
    st.error("No robustness table found. Run `python main.py` to create it.")
    st.stop()
full = pd.read_csv(path)

observed = eco.observed_stats(load_returns())
if not np.allclose(full.loc[0, STATS].astype(float), [observed[s] for s in STATS]):
    st.warning("This table was saved from different data or code. Run `python main.py` to update it.")

# The saved table repeats the baseline once per parameter; show it once.
rob = full.drop_duplicates(subset=[c for c in full.columns if c not in ("Parameter", "Value")])
rob = rob.reset_index(drop=True)
beyond = rob["Main Conclusion"] != "Holds"
# Settings with identical leader and follower results (the stabilizer cap) are one test.
n_tests = len(rob.drop_duplicates(subset=STATS + ["p (Leaders)", "p (Followers)"]))

st.info(f"{int(beyond.sum())} of {len(rob)} settings show more leaders or followers than chance at the 5% level. "
        f"They amount to {n_tests} different tests of two counts each, so one or two such results are "
        "expected even if there is no structure.")

for col, role in zip(st.columns(2), ("Leaders", "Followers")):
    with col:
        st.subheader(role)
        show_figure(eco.plot_robustness(rob, role))

st.subheader("All settings")
shown = rob[["Parameter", "Value", "Years", *STATS, "p (Leaders)", "p (Followers)",
             "Mean Transition Rate", "Agreement with Baseline"]].copy()
shown["More roles than chance?"] = np.where(beyond, "Yes", "No")
st.dataframe(shown.style.format(precision=2, subset=shown.select_dtypes("float").columns)
             .format(precision=3, subset=["p (Leaders)", "p (Followers)"]),
             hide_index=True, width="stretch")
st.caption("Agreement with baseline: share of sector-years given the same role. Low agreement means the "
           "roles depend on the setting chosen.")
