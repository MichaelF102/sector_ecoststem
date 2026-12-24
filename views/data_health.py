"""Page: coverage, gaps and freshness of the price data."""

import pandas as pd
import streamlit as st

import main as eco
from dashboard import load_prices, sample_note, show_figure

LARGE_MOVE = 0.25  # absolute monthly log return worth a manual check

prices = load_prices()
spans = eco.usable_spans(prices)
sample = eco.common_sample(prices)
start, end = sample.index[0], sample.index[-1]

st.title("Data health")
st.caption(sample_note())

last_complete = pd.Timestamp.today().normalize().replace(day=1) - pd.Timedelta(days=1)
behind = (last_complete.year - prices.index[-1].year) * 12 + last_complete.month - prices.index[-1].month
cols = st.columns(3)
cols[0].metric("Latest month in the data", prices.index[-1].strftime("%m-%Y"))
cols[1].metric("Complete months not yet downloaded", behind)
cols[2].metric("Sectors in the analysis", f"{sample.shape[1]} of {prices.shape[1]}")
if behind > 0:
    st.warning("The saved prices are out of date. Run `python main.py --refresh` to update them.")

for ticker, row in spans[~spans["Included"]].iterrows():
    st.warning(f"{eco.TICKERS[ticker]} is left out: {row['Missing Months']} months are missing and its unbroken "
               f"history ends {row['Usable End'].strftime('%m-%Y')}. To bring it back, save the official closes "
               f"as `data/{eco.OVERRIDE_PATTERN.format(name=ticker.lstrip('^'))}` with columns Date and Close.")

st.subheader("Coverage")
show_figure(eco.plot_coverage(prices, start, end))
included = spans[spans["Included"]]
latest_start = included["First"].max()
limits = ", ".join(eco.TICKERS[t] for t in included.index[included["First"] == latest_start])
st.caption(f"Dashed lines mark the sample used, {start.strftime('%m-%Y')} to {end.strftime('%m-%Y')}. "
           f"Its start is set by the latest-starting data: {limits}.")

table = pd.DataFrame({
    "Sector": [eco.TICKERS[t] for t in spans.index],
    "Ticker": spans.index,
    "First month": spans["First"].dt.strftime("%m-%Y").values,
    "Last month with data": [prices[t].last_valid_index().strftime("%m-%Y") for t in spans.index],
    "Missing months": spans["Missing Months"].values,
    "Unbroken until": spans["Usable End"].dt.strftime("%m-%Y").values,
    "Official override": ["Yes" if (eco.DATA_DIR / eco.OVERRIDE_PATTERN.format(name=t.lstrip("^"))).exists()
                          else "No" for t in spans.index],
    "Used": ["Yes" if x else "No" for x in spans["Included"]],
})
st.dataframe(table, hide_index=True, width="stretch")

st.subheader("Large monthly moves")
moves = eco.log_returns(sample).stack()
moves = moves[moves.abs() > LARGE_MOVE].sort_values()
st.caption(f"Monthly log returns beyond ±{LARGE_MOVE:.2f} in the sample. These can be real (March 2020) or bad data; "
           "worth checking against an official source.")
st.dataframe(pd.DataFrame({"Month": [m.strftime("%m-%Y") for m, _ in moves.index],
                           "Sector": [s for _, s in moves.index],
                           "Log return": moves.round(2).values}), hide_index=True)
