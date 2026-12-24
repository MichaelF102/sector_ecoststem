"""Data loaders and display helpers shared by the dashboard pages."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import main as eco


@st.cache_data(show_spinner="Loading monthly sector closes")
def load_prices() -> pd.DataFrame:
    return eco.load_prices()


@st.cache_data
def load_returns() -> pd.DataFrame:
    return eco.log_returns(eco.common_sample(load_prices()))


def sample_note() -> str:
    """One-line description of the sample, naming any sector left out."""
    returns = load_returns()
    first_close = returns.index[0] - pd.offsets.MonthEnd(1)
    note = (f"Monthly closes {first_close.strftime('%d-%m-%Y')} to {returns.index[-1].strftime('%d-%m-%Y')} "
            f"({len(returns)} monthly returns, {returns.shape[1]} sectors).")
    left_out = [name for name in eco.TICKERS.values() if name not in returns.columns]
    if left_out:
        note += f" Left out because of missing data: {', '.join(left_out)}."
    return note


def show_figure(fig: plt.Figure) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
