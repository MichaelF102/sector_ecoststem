"""Sector Ecosystem Model (PULSE Papers, Serial 15, Volume V: Renewal).

Can Indian sector indices behave like interacting species: leaders,
followers and stabilizers?

This file holds the whole analysis: data loading, rolling correlation
structure, annual role classification, role tracking, the ecosystem
diversity index, robustness checks, tables and figures. ``app.py`` imports
its functions for the Streamlit dashboard.

Run:  python main.py
Outputs go to ``outputs/tables`` (CSV and LaTeX) and ``outputs/figures``
(black-and-white PNG and PDF).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

PRICE_CACHE = DATA_DIR / "monthly_prices.csv"
# Optional official history (e.g. from niftyindices.com) for an index whose
# Yahoo series has gaps. Columns: Date, Close. Named data/override_<TICKER>.csv
# with the caret dropped, e.g. data/override_CNXMEDIA.csv.
OVERRIDE_PATTERN = "override_{name}.csv"

# The ten tickers prescribed in the Data section of the brief.
TICKERS: dict[str, str] = {
    "^NSEBANK": "Bank",
    "^CNXIT": "IT",
    "^CNXFMCG": "FMCG",
    "^CNXAUTO": "Auto",
    "^CNXPHARMA": "Pharma",
    "^CNXMETAL": "Metal",
    "^CNXREALTY": "Realty",
    "^CNXENERGY": "Energy",
    "^CNXINFRA": "Infra",
    "^CNXMEDIA": "Media",
}

ROLES = ("Leader", "Follower", "Stabilizer", "Neutral")
MONTHS_PER_YEAR = 12  # monthly data: annualise volatility with sqrt(12)
BOOTSTRAP_DRAWS = 200
NULL_DRAWS = 1000  # simulated histories for the null benchmark
SIGNIFICANCE = 0.05
# The conclusion each robustness row is tested against.
MAIN_CONCLUSION = "leader and follower counts do not exceed chance at the 5% level"
SEED = 15  # serial number of the paper

# Black-and-white encodings for figures.
ROLE_HATCH = {"Leader": "////", "Follower": "....", "Stabilizer": "xxx", "Neutral": ""}
ROLE_MARKER = {"Leader": "^", "Follower": "o", "Stabilizer": "s", "Neutral": "D"}
ROLE_FILL = {"Leader": "black", "Follower": "white", "Stabilizer": "0.6", "Neutral": "white"}


@dataclass(frozen=True)
class Params:
    """Every fixed parameter of the methodology, with the baseline values."""

    window: int = 12  # rolling window, months
    lag: int = 1  # lead-lag horizon k, months
    leader_threshold: float = 0.30  # theta for leaders and followers
    min_led: int = 3  # leader must lead at least this many other sectors
    stabilizer_cap: float = 0.20  # avg |rho| below this (plus below-median vol)
    method: str = "pearson"  # or "spearman"
    eval_month: int = 12  # month-end at which roles are evaluated each year


BASELINE = Params()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def download_prices() -> pd.DataFrame:
    """Download monthly closes for the ten tickers from Yahoo Finance."""
    import yfinance as yf

    log.info("Downloading monthly closes for %d tickers from Yahoo", len(TICKERS))
    raw = yf.download(
        list(TICKERS), period="max", interval="1mo", auto_adjust=False, progress=False
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo returned no data for the sector tickers")
    close = raw["Close"].reindex(columns=list(TICKERS))
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "Date"
    return close


def load_prices(refresh: bool = False) -> pd.DataFrame:
    """Monthly closes, one column per ticker, indexed by month start.

    The Yahoo download is cached in ``data/monthly_prices.csv`` so that every
    run uses the same data. Official overrides, when present, replace the
    Yahoo values month by month.
    """
    if PRICE_CACHE.exists() and not refresh:
        prices = pd.read_csv(PRICE_CACHE, index_col="Date", parse_dates=True)
    else:
        prices = download_prices()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        prices.to_csv(PRICE_CACHE)
        log.info("Cached prices to %s", PRICE_CACHE)

    for ticker in TICKERS:
        path = DATA_DIR / OVERRIDE_PATTERN.format(name=ticker.lstrip("^"))
        if not path.exists():
            continue
        override = pd.read_csv(path, parse_dates=["Date"], dayfirst=True)
        override = override.set_index("Date")["Close"].sort_index()
        monthly = override.resample("MS").last().dropna()  # aligned to Yahoo's month-start stamps
        prices.loc[monthly.index, ticker] = monthly
        log.info("Applied %d official monthly closes for %s from %s", len(monthly), ticker, path.name)

    prices = prices.sort_index()
    # A monthly bar for the current month is a partial month: drop it.
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    prices = prices[prices.index < this_month]
    # Yahoo stamps a monthly bar with the first day of the month; the value is
    # that month's last close, so label it with the month-end.
    prices.index = prices.index + pd.offsets.MonthEnd(0)
    prices.index.name = "Date"
    return prices


def common_sample(prices: pd.DataFrame) -> pd.DataFrame:
    """Restrict to the longest span over which all ten series are gap-free.

    Each series counts from its first valid month to the month before its
    first gap; the common sample is the intersection of those spans.
    """
    starts, ends = {}, {}
    for ticker in prices.columns:
        s = prices[ticker]
        first = s.first_valid_index()
        if first is None:
            raise RuntimeError(f"No data for {ticker}")
        tail = s.loc[first:]
        gaps = tail.index[tail.isna()]
        starts[ticker] = first
        ends[ticker] = tail.index[tail.index < gaps[0]][-1] if len(gaps) else tail.index[-1]
        if len(gaps):
            log.warning(
                "%s has %d missing months from %s; its usable span ends %s",
                ticker, len(gaps), gaps[0].strftime("%d-%m-%Y"), ends[ticker].strftime("%d-%m-%Y"),
            )
    start, end = max(starts.values()), min(ends.values())
    sample = prices.loc[start:end]
    log.info(
        "Common sample %s to %s: %d months",
        start.strftime("%d-%m-%Y"), end.strftime("%d-%m-%Y"), len(sample),
    )
    return sample


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Monthly log returns with sector short names as columns."""
    rets = np.log(prices).diff().dropna(how="any")
    return rets.rename(columns=TICKERS)


def data_summary(prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Per-sector data description for the Data section."""
    rows = []
    for ticker, name in TICKERS.items():
        r = returns[name]
        rows.append({
            "Ticker": ticker,
            "Sector": name,
            "First month": prices.index[0].strftime("%d-%m-%Y"),
            "Last month": prices.index[-1].strftime("%d-%m-%Y"),
            "Months": int(prices[ticker].notna().sum()),
            "Mean monthly log return": r.mean(),
            "Annualised vol": r.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Step 1: correlation structure
# --------------------------------------------------------------------------


def _corr_matrix(x: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    """Correlation of every column of x with every column of y (rows aligned)."""
    if method == "spearman":
        x = np.apply_along_axis(stats.rankdata, 0, x)
        y = np.apply_along_axis(stats.rankdata, 0, y)
    elif method != "pearson":
        raise ValueError(f"Unknown correlation method {method!r}")
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    denom = np.sqrt((xc**2).sum(axis=0))[:, None] * np.sqrt((yc**2).sum(axis=0))[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xc.T @ yc) / denom


def contemporaneous_matrix(window: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Pairwise contemporaneous correlation within one window."""
    m = _corr_matrix(window.values, window.values, method)
    return pd.DataFrame(m, index=window.columns, columns=window.columns)


def leadlag_matrix(window: pd.DataFrame, lag: int, method: str = "pearson") -> pd.DataFrame:
    """Lead-lag matrix: entry (i, j) = corr(r_i[t], r_j[t+lag]), i leads j.

    Within a window of n months there are n - lag aligned pairs.
    """
    if not 1 <= lag < len(window) - 2:
        raise ValueError(f"Lag {lag} does not fit a window of {len(window)} months")
    x = window.values[:-lag]
    y = window.values[lag:]
    m = _corr_matrix(x, y, method)
    np.fill_diagonal(m, np.nan)  # a sector's autocorrelation is not a lead
    return pd.DataFrame(m, index=window.columns, columns=window.columns)


def rolling_pair_correlations(returns: pd.DataFrame, window: int, method: str = "pearson") -> pd.DataFrame:
    """Rolling contemporaneous correlation for all 45 sector pairs."""
    pairs = list(combinations(returns.columns, 2))
    out = {}
    for end in range(window, len(returns) + 1):
        m = contemporaneous_matrix(returns.iloc[end - window:end], method)
        out[returns.index[end - 1]] = [m.loc[a, b] for a, b in pairs]
    return pd.DataFrame.from_dict(out, orient="index", columns=[f"{a}-{b}" for a, b in pairs])


def rolling_leadlag(returns: pd.DataFrame, window: int, lag: int, method: str = "pearson") -> pd.DataFrame:
    """Rolling lead-lag correlation for all 90 directed pairs at one lag."""
    pairs = [(a, b) for a in returns.columns for b in returns.columns if a != b]
    out = {}
    for end in range(window, len(returns) + 1):
        m = leadlag_matrix(returns.iloc[end - window:end], lag, method)
        out[returns.index[end - 1]] = [m.loc[a, b] for a, b in pairs]
    return pd.DataFrame.from_dict(out, orient="index", columns=[f"{a}->{b}" for a, b in pairs])


# --------------------------------------------------------------------------
# Step 2: role classification
# --------------------------------------------------------------------------


def _roles_from_matrices(
    lead: np.ndarray, contemp: np.ndarray, vol: np.ndarray, p: Params
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Apply the role rules to one window's matrices.

    Rules (in order of precedence):
      Leader:     rho(i -> j, k) > theta for at least ``min_led`` sectors j.
      Follower:   not a leader, and the mean of rho(leader_j -> i, k) over the
                  window's leaders exceeds theta.
      Stabilizer: mean |rho_ij| over j != i below the cap, and annualised
                  volatility below the cross-sector median.
      Neutral:    everything else.
    """
    n = lead.shape[0]
    off = ~np.eye(n, dtype=bool)
    avg_fwd = np.nanmean(np.where(off, lead, np.nan), axis=1)
    n_led = np.nansum(np.where(off, lead, np.nan) > p.leader_threshold, axis=1)
    avg_abs = np.nanmean(np.where(off, np.abs(contemp), np.nan), axis=1)

    is_leader = n_led >= p.min_led
    leaders = np.flatnonzero(is_leader)
    avg_lagged = np.full(n, np.nan)
    if len(leaders):
        for i in range(n):
            others = leaders[leaders != i]
            if len(others):
                avg_lagged[i] = np.nanmean(lead[others, i])

    median_vol = np.median(vol)
    roles = []
    for i in range(n):
        if is_leader[i]:
            roles.append("Leader")
        elif not np.isnan(avg_lagged[i]) and avg_lagged[i] > p.leader_threshold:
            roles.append("Follower")
        elif avg_abs[i] < p.stabilizer_cap and vol[i] < median_vol:
            roles.append("Stabilizer")
        else:
            roles.append("Neutral")
    metrics = {
        "avg_fwd": avg_fwd,
        "n_led": n_led,
        "avg_lagged": avg_lagged,
        "avg_abs_corr": avg_abs,
        "vol": vol,
    }
    return roles, metrics


def classify_window(window: pd.DataFrame, p: Params = BASELINE, confidence: bool = False,
                    seed: int = SEED) -> pd.DataFrame:
    """Classify every sector for one window of monthly returns.

    With ``confidence=True`` the classification is repeated on bootstrap
    resamples of the window's aligned (t, t+k) month pairs, and the share of
    resamples that give the same role is reported as the confidence.
    """
    lead = leadlag_matrix(window, p.lag, p.method).values
    contemp = contemporaneous_matrix(window, p.method).values
    vol = window.std(ddof=1).values * np.sqrt(MONTHS_PER_YEAR)
    roles, m = _roles_from_matrices(lead, contemp, vol, p)

    table = pd.DataFrame({
        "Sector": window.columns,
        "Role": roles,
        "Avg Forward Cross-Corr": m["avg_fwd"],
        "Sectors Led": m["n_led"].astype(int),
        "Avg Lagged Corr": m["avg_lagged"],
        "Avg |Contemp Corr|": m["avg_abs_corr"],
        "Annualised Vol": m["vol"],
    })

    if confidence:
        rng = np.random.default_rng(seed)
        values = window.values
        n_pairs = len(values) - p.lag
        agree = np.zeros(len(roles))
        draws = 0
        for _ in range(BOOTSTRAP_DRAWS):
            idx = rng.integers(0, n_pairs, n_pairs)
            x, y = values[idx], values[idx + p.lag]
            if np.any(x.std(axis=0) == 0) or np.any(y.std(axis=0) == 0):
                continue
            b_lead = _corr_matrix(x, y, p.method)
            np.fill_diagonal(b_lead, np.nan)
            b_contemp = _corr_matrix(x, x, p.method)
            b_vol = x.std(axis=0, ddof=1) * np.sqrt(MONTHS_PER_YEAR)
            b_roles, _ = _roles_from_matrices(b_lead, b_contemp, b_vol, p)
            agree += np.array(b_roles) == np.array(roles)
            draws += 1
        table["Classification Confidence"] = agree / draws if draws else np.nan
    return table


# --------------------------------------------------------------------------
# Step 3: dynamic role tracking
# --------------------------------------------------------------------------


def evaluation_dates(returns: pd.DataFrame, p: Params) -> list[pd.Timestamp]:
    """Month-ends in ``eval_month`` of each year with a full window behind them."""
    idx = returns.index
    dates = [d for i, d in enumerate(idx) if d.month == p.eval_month and i + 1 >= p.window]
    return dates


def annual_roles(returns: pd.DataFrame, p: Params = BASELINE) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Sector x year role matrix and the per-year classification tables."""
    matrix, details = {}, {}
    for date in evaluation_dates(returns, p):
        end = returns.index.get_loc(date) + 1
        window = returns.iloc[end - p.window:end]
        table = classify_window(window, p)
        matrix[date.year] = table.set_index("Sector")["Role"]
        details[date.year] = table
    role_matrix = pd.DataFrame(matrix)
    role_matrix.index.name = "Sector"
    return role_matrix, details


def role_transitions(role_matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-sector transition counts and the pooled 4x4 transition matrix."""
    per_sector = []
    trans = pd.DataFrame(0, index=list(ROLES), columns=list(ROLES), dtype=int)
    years = list(role_matrix.columns)
    for sector, row in role_matrix.iterrows():
        changes = 0
        for a, b in zip(years[:-1], years[1:]):
            trans.loc[row[a], row[b]] += 1
            changes += row[a] != row[b]
        modal = row.value_counts().idxmax()
        per_sector.append({
            "Sector": sector,
            "Transitions": int(changes),
            "Possible": len(years) - 1,
            "Transition Rate": changes / (len(years) - 1) if len(years) > 1 else np.nan,
            "Modal Role": modal,
            "Years in Modal Role": int((row == modal).sum()),
        })
    trans.index.name = "From \\ To"
    return pd.DataFrame(per_sector), trans


# --------------------------------------------------------------------------
# Step 4: ecosystem diversity index
# --------------------------------------------------------------------------


def shannon_entropy(roles: pd.Series) -> float:
    """H = -sum p_role * ln(p_role) over the four roles (0 ln 0 = 0)."""
    counts = roles.value_counts().reindex(list(ROLES), fill_value=0).values
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum()) + 0.0  # + 0.0 turns -0.0 into 0.0


def diversity_table(role_matrix: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year in role_matrix.columns:
        col = role_matrix[year]
        rows.append({
            "Year": year,
            "# Leaders": int((col == "Leader").sum()),
            "# Followers": int((col == "Follower").sum()),
            "# Stabilizers": int((col == "Stabilizer").sum()),
            "# Neutral": int((col == "Neutral").sum()),
            "H_roles": shannon_entropy(col),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Extra (clearly labelled): centrality on the lead-lag graph
# --------------------------------------------------------------------------


def leadlag_graph(lead: pd.DataFrame, threshold: float) -> nx.DiGraph:
    """Directed graph with an edge i -> j where rho(i -> j, k) exceeds threshold."""
    g = nx.DiGraph()
    g.add_nodes_from(lead.index)
    for i in lead.index:
        for j in lead.columns:
            r = lead.loc[i, j]
            if i != j and pd.notna(r) and r > threshold:
                g.add_edge(i, j, weight=float(r))
    return g


def centrality_table(lead: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """EXTRA, not part of the role rules: weighted degree and PageRank."""
    g = leadlag_graph(lead, threshold)
    out_s = dict(g.out_degree(weight="weight"))
    in_s = dict(g.in_degree(weight="weight"))
    pr = nx.pagerank(g.reverse(copy=True), weight="weight") if g.number_of_edges() else {n: np.nan for n in g}
    return pd.DataFrame({
        "Sector": list(g.nodes),
        "Weighted Out-Degree": [out_s[n] for n in g.nodes],
        "Weighted In-Degree": [in_s[n] for n in g.nodes],
        "Leadership PageRank": [pr[n] for n in g.nodes],
    })


# --------------------------------------------------------------------------
# Robustness checks
# --------------------------------------------------------------------------


def _role_grid(values: np.ndarray, ends: list[int], p: Params) -> np.ndarray:
    """Year x sector array of roles; the array-only equivalent of annual_roles."""
    grid = []
    for end in ends:
        w = values[end - p.window:end]
        lead = _corr_matrix(w[:-p.lag], w[p.lag:], p.method)
        np.fill_diagonal(lead, np.nan)
        contemp = _corr_matrix(w, w, p.method)
        vol = w.std(axis=0, ddof=1) * np.sqrt(MONTHS_PER_YEAR)
        grid.append(_roles_from_matrices(lead, contemp, vol, p)[0])
    return np.array(grid)


def _grid_stats(grid: np.ndarray) -> dict[str, float]:
    """Sample-wide summary of one role grid."""
    shares = [(grid == r).mean(axis=1) for r in ROLES]
    entropy = -sum(np.where(s > 0, s * np.log(np.where(s > 0, s, 1.0)), 0.0) for s in shares)
    return {
        "Mean # Leaders": float((grid == "Leader").sum(axis=1).mean()),
        "Mean # Followers": float((grid == "Follower").sum(axis=1).mean()),
        "Mean # Stabilizers": float((grid == "Stabilizer").sum(axis=1).mean()),
        "Mean H_roles": float(entropy.mean()),
        "Mean Transition Rate": float((grid[1:] != grid[:-1]).mean()),
    }


def simulate_null(returns: pd.DataFrame, p: Params, null: str, draws: int, seed: int = SEED) -> pd.DataFrame:
    """Role statistics over simulated histories that contain no lead-lag links.

    ``null="shuffle"`` permutes whole months, the same order for every sector:
    contemporaneous correlations and volatilities survive, all time ordering is
    lost. ``null="shift"`` rotates each sector by its own random offset: each
    sector's own autocorrelation survives, all links between sectors are lost.
    """
    rng = np.random.default_rng(seed)
    values = returns.values
    n, k = values.shape
    ends = [returns.index.get_loc(d) + 1 for d in evaluation_dates(returns, p)]
    rows = []
    for _ in range(draws):
        if null == "shuffle":
            sim = values[rng.permutation(n)]
        elif null == "shift":
            offsets = rng.choice(n, size=k, replace=False)  # distinct, so no pair stays aligned
            sim = np.column_stack([np.roll(values[:, j], offsets[j]) for j in range(k)])
        else:
            raise ValueError(f"Unknown null {null!r}")
        rows.append(_grid_stats(_role_grid(sim, ends, p)))
    return pd.DataFrame(rows)


def _p_value(simulated: pd.Series, observed: float, tail: str) -> float:
    """One-sided simulation p-value, counting the observed history as one draw."""
    eps = 1e-12
    extreme = simulated >= observed - eps if tail == "upper" else simulated <= observed + eps
    return float((1 + extreme.sum()) / (1 + len(simulated)))


def null_benchmark(returns: pd.DataFrame, p: Params = BASELINE, draws: int = NULL_DRAWS) -> pd.DataFrame:
    """Observed role statistics against what chance alone produces.

    Real structure would show as more roles than chance (upper tail) and as
    roles that persist, i.e. fewer transitions than chance (lower tail).
    """
    ends = [returns.index.get_loc(d) + 1 for d in evaluation_dates(returns, p)]
    observed = _grid_stats(_role_grid(returns.values, ends, p))
    labels = {"shuffle": "Months shuffled jointly", "shift": "Sectors shifted independently"}
    rows = []
    for null, label in labels.items():
        sim = simulate_null(returns, p, null, draws)
        for stat, obs in observed.items():
            tail = "lower" if stat == "Mean Transition Rate" else "upper"
            rows.append({
                "Null": label,
                "Statistic": stat,
                "Observed": obs,
                "Null Mean": sim[stat].mean(),
                "Null 5%": sim[stat].quantile(0.05),
                "Null 95%": sim[stat].quantile(0.95),
                "Tail": tail,
                "p-value": _p_value(sim[stat], obs, tail),
            })
    return pd.DataFrame(rows)


def _agreement(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Share of common sector-years with the same role in two role matrices."""
    years = [y for y in a.columns if y in b.columns]
    if not years:
        return np.nan
    return float((a[years] == b[years]).values.mean())


def _summarise(name: str, value: str, rm: pd.DataFrame, base: pd.DataFrame) -> dict:
    div = diversity_table(rm)
    per_sector, _ = role_transitions(rm)
    leaders_per_year = div["# Leaders"]
    ever_leader = sorted(rm.index[(rm == "Leader").any(axis=1)])
    ever_stab = sorted(rm.index[(rm == "Stabilizer").any(axis=1)])
    return {
        "Parameter": name,
        "Value": value,
        "Years": len(rm.columns),
        "Mean # Leaders": leaders_per_year.mean(),
        "Years with No Leader": int((leaders_per_year == 0).sum()),
        "Mean # Followers": div["# Followers"].mean(),
        "Mean # Stabilizers": div["# Stabilizers"].mean(),
        "Mean H_roles": div["H_roles"].mean(),
        "Mean Transition Rate": per_sector["Transition Rate"].mean(),
        "Agreement with Baseline": _agreement(rm, base),
        "Ever Leader": ", ".join(ever_leader) or "-",
        "Ever Stabilizer": ", ".join(ever_stab) or "-",
    }


def robustness_checks(returns: pd.DataFrame, base: Params = BASELINE) -> pd.DataFrame:
    """Re-run the role classification over every range in the brief."""
    base_rm, _ = annual_roles(returns, base)
    variants: list[tuple[str, str, Params]] = [("Baseline", "-", base)]
    variants += [("Rolling window", f"{w} months", replace(base, window=w)) for w in (12, 18, 24, 36)]
    variants += [("Leader threshold", f"{t:.2f}", replace(base, leader_threshold=t)) for t in (0.20, 0.30, 0.40)]
    variants += [("Minimum sectors led", str(m), replace(base, min_led=m)) for m in (2, 3, 4)]
    variants += [("Stabilizer cap", f"{c:.2f}", replace(base, stabilizer_cap=c)) for c in (0.15, 0.20, 0.25)]
    variants += [("Lead-lag lag", f"{k} month{'s' if k > 1 else ''}", replace(base, lag=k)) for k in (1, 2, 3)]
    variants += [("Correlation measure", m.title(), replace(base, method=m)) for m in ("pearson", "spearman")]
    variants += [("Evaluation month", pd.Timestamp(2000, m, 1).strftime("%b"), replace(base, eval_month=m))
                 for m in (3, 6, 9, 12)]
    rows = []
    null_cache: dict[Params, pd.DataFrame] = {}
    for name, value, p in variants:
        rm, _ = annual_roles(returns, p)
        row = _summarise(name, value, rm, base_rm)
        if p not in null_cache:
            null_cache[p] = simulate_null(returns, p, "shuffle", NULL_DRAWS)
        sim = null_cache[p]
        for stat, short in (("Mean # Leaders", "Leaders"), ("Mean # Followers", "Followers")):
            row[f"Null Mean # {short}"] = sim[stat].mean()
            row[f"p ({short})"] = _p_value(sim[stat], row[stat], "upper")
        holds = min(row["p (Leaders)"], row["p (Followers)"]) >= SIGNIFICANCE
        row["Main Conclusion"] = "Holds" if holds else "Does not hold"
        rows.append(row)
        log.info("Robustness %s = %s: %d years", name, value, len(rm.columns))
    return pd.DataFrame(rows)


def lag_consistency(returns: pd.DataFrame, base: Params = BASELINE) -> pd.DataFrame:
    """Share of sector-years with the same role at each pair of lags."""
    rms = {k: annual_roles(returns, replace(base, lag=k))[0] for k in (1, 2, 3)}
    rows = [{"Lags": f"{a}M vs {b}M", "Role Agreement": _agreement(rms[a], rms[b])}
            for a, b in combinations(rms, 2)]
    return pd.DataFrame(rows)


def fisher_ci(r: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Fisher-z confidence interval for a Pearson correlation from n observations."""
    if n <= 3 or not np.isfinite(r):
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    half = stats.norm.ppf(0.5 + level / 2) / np.sqrt(n - 3)
    return (float(np.tanh(z - half)), float(np.tanh(z + half)))


def leadlag_ci_table(window: pd.DataFrame, lag: int, threshold: float) -> pd.DataFrame:
    """Directed pairs above the threshold, with Fisher-z 95% intervals.

    Also flags pairs whose interval excludes zero, to show how many of the
    90 directed lead-lag links survive sampling noise.
    """
    lead = leadlag_matrix(window, lag)
    n = len(window) - lag
    rows = []
    for i in lead.index:
        for j in lead.columns:
            r = lead.loc[i, j]
            if i == j or not pd.notna(r) or r <= threshold:
                continue
            lo, hi = fisher_ci(r, n)
            rows.append({"Leader": i, "Follower": j, "rho": r, "CI Low": lo, "CI High": hi,
                         "Excludes Zero": lo > 0})
    return pd.DataFrame(rows).sort_values("rho", ascending=False) if rows else pd.DataFrame(
        columns=["Leader", "Follower", "rho", "CI Low", "CI High", "Excludes Zero"])


# --------------------------------------------------------------------------
# Figures (black and white)
# --------------------------------------------------------------------------


def _bw_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def plot_network(lead: pd.DataFrame, roles: pd.Series, vol: pd.Series, threshold: float,
                 title: str, ax: plt.Axes | None = None) -> plt.Figure:
    """Ecosystem network: node shape by role, edge width by |rho|, arrows i -> j."""
    g = leadlag_graph(lead, threshold)
    pos = nx.circular_layout(sorted(g.nodes))
    fig = ax.figure if ax is not None else plt.figure(figsize=(6.2, 6.2))
    ax = ax or fig.add_subplot(111)
    weights = [g[u][v]["weight"] for u, v in g.edges]
    if weights:
        nx.draw_networkx_edges(
            g, pos, ax=ax, edge_color="black", width=[0.5 + 5 * w for w in weights],
            arrows=True, arrowstyle="-|>", arrowsize=12, node_size=900,
            connectionstyle="arc3,rad=0.08",
        )
    vmin, vmax = vol.min(), vol.max()
    for role in ROLES:
        nodes = [n for n in g.nodes if roles[n] == role]
        if not nodes:
            continue
        sizes = [350 + 650 * (vol[n] - vmin) / (vmax - vmin + 1e-12) for n in nodes]
        nx.draw_networkx_nodes(g, pos, nodelist=nodes, ax=ax, node_shape=ROLE_MARKER[role],
                               node_color=ROLE_FILL[role], edgecolors="black", linewidths=1.2,
                               node_size=sizes)
    for n, (x, y) in pos.items():
        ax.text(x * 1.3, y * 1.3, n, ha="center", va="center", fontsize=9)
    handles = [plt.Line2D([], [], marker=ROLE_MARKER[r], color="black", markerfacecolor=ROLE_FILL[r],
                          linestyle="", markersize=9, label=r) for r in ROLES]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)
    ax.set_title(title)
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)
    ax.axis("off")
    return fig


def plot_role_timeline(role_matrix: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Figure:
    """Hatched grid: sector (y) x year (x), hatch pattern by role."""
    sectors, years = list(role_matrix.index), list(role_matrix.columns)
    fig = ax.figure if ax is not None else plt.figure(figsize=(max(6, 0.55 * len(years)), 4.2))
    ax = ax or fig.add_subplot(111)
    for yi, sector in enumerate(sectors):
        for xi, year in enumerate(years):
            role = role_matrix.loc[sector, year]
            ax.add_patch(Rectangle((xi, yi), 1, 1, facecolor="white", edgecolor="black",
                                   hatch=ROLE_HATCH[role], linewidth=0.6))
    ax.set_xlim(0, len(years))
    ax.set_ylim(0, len(sectors))
    ax.set_xticks(np.arange(len(years)) + 0.5, [str(y) for y in years], rotation=90)
    ax.set_yticks(np.arange(len(sectors)) + 0.5, sectors)
    ax.invert_yaxis()
    ax.set_xlabel("Year (roles at the evaluation month-end)")
    handles = [Patch(facecolor="white", edgecolor="black", hatch=ROLE_HATCH[r], label=r) for r in ROLES]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
    ax.set_title("Role timeline")
    return fig


def plot_leadlag_heatmap(lead: pd.DataFrame, title: str, ax: plt.Axes | None = None) -> plt.Figure:
    """Annotated greyscale heatmap: row i leads column j."""
    fig = ax.figure if ax is not None else plt.figure(figsize=(6.4, 5.6))
    ax = ax or fig.add_subplot(111)
    vals = lead.values.astype(float)
    im = ax.imshow(vals, cmap="Greys", vmin=-1, vmax=1)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isnan(vals[i, j]):
                ax.text(j, i, "-", ha="center", va="center", fontsize=7)
                continue
            ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if vals[i, j] > 0.45 else "black")
    ax.set_xticks(range(len(lead.columns)), lead.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(lead.index)), lead.index)
    ax.set_xlabel("Follower j (month t + k)")
    ax.set_ylabel("Leader i (month t)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Correlation")
    return fig


def plot_diversity(div: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Figure:
    """H_roles over time, with the four-role maximum ln 4 for reference."""
    fig = ax.figure if ax is not None else plt.figure(figsize=(6.4, 3.2))
    ax = ax or fig.add_subplot(111)
    ax.plot(div["Year"], div["H_roles"], color="black", marker="o", markerfacecolor="white", linewidth=1.4)
    ax.axhline(np.log(len(ROLES)), color="black", linestyle="--", linewidth=0.8, label="Maximum (ln 4)")
    ax.set_ylim(0, np.log(len(ROLES)) * 1.08)
    ax.set_xlabel("Year")
    ax.set_ylabel("H_roles (nats)")
    ax.set_xticks(div["Year"], [str(y) for y in div["Year"]], rotation=90)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Ecosystem diversity index")
    return fig


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------


def _fmt(x: object) -> str:
    if isinstance(x, (float, np.floating)):
        return "-" if not np.isfinite(x) else f"{x:.2f}"
    return "-" if x is None else str(x)


def save_table(df: pd.DataFrame, name: str, caption: str, index: bool = False) -> None:
    """Write a table as CSV and as a LaTeX booktabs table."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE_DIR / f"{name}.csv", index=index)
    body = df.copy()
    if index:
        body = body.reset_index()
    body = body.map(_fmt)
    body.columns = [str(c) for c in body.columns]
    latex = body.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}",
                          column_format="l" * len(body.columns), position="htbp")
    latex = latex.replace("\\begin{tabular}", "\\small\n\\begin{tabular}")
    (TABLE_DIR / f"{name}.tex").write_text(latex)


def save_figure(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------


def run(refresh: bool = False) -> None:
    _bw_style()
    prices = common_sample(load_prices(refresh=refresh))
    returns = log_returns(prices)
    p = BASELINE

    save_table(data_summary(prices, returns), "data_summary", "Data: sector indices and sample")

    # Step 1
    pair_corr = rolling_pair_correlations(returns, p.window)
    pair_corr.index = pair_corr.index.strftime("%d-%m-%Y")
    pair_corr.to_csv(TABLE_DIR / "rolling_pair_correlations.csv", index_label="Window End")
    latest = returns.iloc[-p.window:]
    latest_end = returns.index[-1].strftime("%d-%m-%Y")
    for k in (1, 2, 3):
        rl = rolling_leadlag(returns, p.window, k)
        rl.index = rl.index.strftime("%d-%m-%Y")
        rl.to_csv(TABLE_DIR / f"rolling_leadlag_{k}m.csv", index_label="Window End")
        full = leadlag_matrix(returns, k)
        save_table(full, f"leadlag_matrix_{k}m",
                   f"Lead-lag correlation matrix at lag {k}M, full sample (row leads column)", index=True)
        save_table(leadlag_matrix(latest, k), f"leadlag_matrix_{k}m_latest",
                   f"Lead-lag correlation matrix at lag {k}M, 12 months to {latest_end}", index=True)

    # Step 2: current roles (latest window), with bootstrap confidence
    current = classify_window(latest, p, confidence=True)
    save_table(current, "current_roles", f"Current role classification, 12 months to {latest_end}")

    # Step 3
    role_matrix, details = annual_roles(returns, p)
    save_table(role_matrix, "annual_role_matrix", "Annual role matrix (December month-ends)", index=True)
    per_sector, trans = role_transitions(role_matrix)
    save_table(per_sector, "role_transitions", "Role transitions by sector")
    save_table(trans, "transition_matrix", "Pooled role transition counts", index=True)

    # Step 4
    div = diversity_table(role_matrix)
    save_table(div, "ecosystem_diversity", "Ecosystem diversity by year")

    # Extra: centrality, clearly labelled
    save_table(centrality_table(leadlag_matrix(latest, p.lag), p.leader_threshold), "centrality_extra",
               "EXTRA (not used in role rules): lead-lag graph centrality, latest window")

    # Null benchmark: are there more roles than chance alone produces?
    save_table(null_benchmark(returns, p), "null_benchmark",
               f"Observed roles against {NULL_DRAWS} simulated histories with no lead-lag links")

    # Robustness
    rob = robustness_checks(returns, p)
    save_table(rob, "robustness", "Robustness checks. Main conclusion tested: " + MAIN_CONCLUSION.replace("%", "\\%"))
    save_table(lag_consistency(returns, p), "lag_consistency", "Role agreement across lags")
    save_table(leadlag_ci_table(latest, p.lag, p.leader_threshold), "leadlag_ci",
               f"Lead-lag links above threshold with Fisher-z 95\\% intervals, 12 months to {latest_end}")

    # Figures
    lead_latest = leadlag_matrix(latest, p.lag)
    roles_latest = current.set_index("Sector")["Role"]
    vol_latest = current.set_index("Sector")["Annualised Vol"]
    save_figure(plot_network(lead_latest, roles_latest, vol_latest, p.leader_threshold,
                             f"Ecosystem network, 12 months to {latest_end} (lag 1M)"), "ecosystem_network")
    save_figure(plot_role_timeline(role_matrix), "role_timeline")
    for k in (1, 2, 3):
        save_figure(plot_leadlag_heatmap(leadlag_matrix(returns, k),
                                         f"Lead-lag correlation at {k}M, full sample"), f"leadlag_heatmap_{k}m")
    save_figure(plot_diversity(div), "ecosystem_diversity")

    log.info("Done. Tables in %s, figures in %s", TABLE_DIR, FIG_DIR)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="re-download prices from Yahoo")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(refresh=args.refresh)
