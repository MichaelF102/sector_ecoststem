"""Data-loading rules: partial months, gaps, overrides."""

import numpy as np
import pandas as pd
import pytest

import main as eco


def make_prices(end: str, media_until: str | None = None) -> pd.DataFrame:
    idx = pd.date_range("2015-01-01", end, freq="MS", name="Date")
    rng = np.random.default_rng(0)
    px = pd.DataFrame(100 * np.exp(rng.normal(0, 0.05, (len(idx), 10)).cumsum(axis=0)),
                      index=idx, columns=list(eco.TICKERS))
    if media_until:
        px.loc[(px.index > media_until) & (px.index < idx[-1]), "^CNXMEDIA"] = np.nan
    return px


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(eco, "DATA_DIR", tmp_path)
    monkeypatch.setattr(eco, "PRICE_CACHE", tmp_path / "monthly_prices.csv")
    return tmp_path


def test_partial_month_never_reaches_the_cache(data_dir, monkeypatch):
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    monkeypatch.setattr(eco, "download_prices", lambda: make_prices(str(this_month.date())))
    loaded = eco.load_prices(refresh=True)
    cached = pd.read_csv(eco.PRICE_CACHE, index_col="Date", parse_dates=True)
    assert cached.index[-1] < this_month
    assert loaded.index[-1] == this_month - pd.Timedelta(days=1)


def test_broken_sector_is_left_out_not_truncating():
    px = make_prices("2024-12-01", media_until="2020-06-01")
    sample = eco.common_sample(px)
    assert "^CNXMEDIA" not in sample and sample.shape[1] == 9
    assert sample.index[-1] == px.index[-1]
    full = eco.common_sample(px, keep_all=True)
    assert full.shape[1] == 10 and full.index[-1] == pd.Timestamp("2020-06-01")


def test_short_lag_keeps_the_sector():
    px = make_prices("2024-12-01")
    px.loc["2024-10-01":, "^CNXMEDIA"] = np.nan
    sample = eco.common_sample(px)
    assert sample.shape[1] == 10 and sample.index[-1] == pd.Timestamp("2024-09-01")


def test_override_restores_the_sector(data_dir):
    make_prices("2024-12-01", media_until="2020-06-01").to_csv(eco.PRICE_CACHE)
    days = pd.date_range("2014-11-03", "2024-12-31", freq="B")  # also starts before the cache
    pd.DataFrame({"Date": days.strftime("%d-%m-%Y"), "Close": np.arange(len(days)) + 100.0}).to_csv(
        data_dir / "override_CNXMEDIA.csv", index=False)
    sample = eco.common_sample(eco.load_prices())
    assert sample.shape[1] == 10
    assert sample.index[-1] == pd.Timestamp("2024-12-31")
    assert sample["^CNXMEDIA"].iloc[-1] == len(days) + 99.0
