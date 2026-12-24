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
# The baseline comparison; every other control setting is exploratory.
MAIN_TEST = {
    "null": "Months shuffled jointly",
    "lag": eco.BASELINE.lag,
    "threshold": eco.BASELINE.leader_threshold,
}
HEADLINE = {"Mean # Leaders": "Leaders per year", "Mean # Followers": "Followers per year",
            "Mean Transition Rate": "Roles changing"}

AXIS = {"Mean Transition Rate": "Share of roles changing each year"}


@st.cache_data(show_spinner=f"Simulating {eco.NULL_DRAWS} histories")
def simulate(null: str, lag: int, threshold: float) -> tuple[pd.DataFrame, dict[str, float], int]:
    returns = load_returns()
    p = replace(eco.BASELINE, lag=lag, leader_threshold=threshold)
    years = len(eco.evaluation_dates(returns, p))
    return eco.simulate_null(returns, p, null, eco.NULL_DRAWS), eco.observed_stats(returns, p), years


def reset_to_main_test() -> None:
    st.session_state.update(MAIN_TEST)


def in_words(stat: str, simulated: pd.Series, obs: float) -> str:
    """The comparison with chance as a sentence."""
    average = simulated.mean()
    if stat == "Mean Transition Rate":
        share = (simulated <= obs + 1e-12).mean()
        return (f"**{obs:.0%}** of roles change each year. Chance alone gives {average:.0%}, and {share:.0%} of "
                "random histories were at least this stable.")
    share = (simulated >= obs - 1e-12).mean()
    role = "leaders" if stat == "Mean # Leaders" else "followers"
    return (f"**{obs:.2f}** {role} per year. Chance alone gives {average:.2f}, and {share:.0%} of random "
            "histories had at least as many.")


def power_panel() -> None:
    st.header("Could we have spotted a real leader?")
    st.write("Finding nothing only means something if the test can find a leader that is there. Here one sector "
             "is planted as a leader in random histories, with the main test's settings, and we count how "
             "often the test notices.")
    path = eco.TABLE_DIR / "detection_power.csv"
    if not path.exists():
        st.error("No detection table found. Run `python main.py` to create it.")
        return
    power = pd.read_csv(path)
    returns = load_returns()
    if (power["Sample Sectors"].iloc[0], power["Sample Months"].iloc[0]) != (returns.shape[1], len(returns)):
        st.warning("This table was saved from a different sample. Run `python main.py` to update it.")

    left, right = st.columns([1, 2])
    with left:
        counts = sorted(power["Sectors Following"].unique(), reverse=True)
        following = st.radio("Sectors that follow the leader", counts, key="following",
                             format_func=lambda c: f"All {c} others" if c == counts[0] else f"Only {c}")
        strengths = [r for r in sorted(power["Planted rho"].unique()) if r > 0]
        rho = st.select_slider("Strength of the leader (correlation)", strengths, value=0.3, key="strength")
        chosen = power[power["Sectors Following"] == following]
        row = chosen[chosen["Planted rho"] == rho].iloc[0]
        false_alarm = chosen[chosen["Planted rho"] == 0].iloc[0]
        st.metric("Noticed by the leaders test", f"{row['Detected (Leaders)']:.0%}")
        st.metric("Noticed by the followers test", f"{row['Detected (Followers)']:.0%}")
    with right:
        show_figure(eco.plot_detection_power(chosen, rho))
    st.caption(f"At strength 0 there is no leader, so those points are false alarms "
               f"({false_alarm['Detected (Leaders)']:.0%} and {false_alarm['Detected (Followers)']:.0%}). "
               f"Each point uses {eco.POWER_DRAWS} histories, so it is accurate to about 4 percentage points. "
               "The planted leader keeps its role in every year; one that comes and goes would be harder to notice.")


for key, value in MAIN_TEST.items():
    st.session_state.setdefault(key, value)

st.title("Signal or noise")
st.caption("The role rules are applied to simulated histories that contain no lead-lag links. "
           "If the real history looks like the simulated ones, the roles are not evidence of structure.")

with st.sidebar:
    st.header("Controls")
    label = st.radio("Simulated histories", list(NULLS), key="null")
    lag = st.slider("Lead-lag window (months)", 1, 3, key="lag")
    threshold = st.slider("Leader threshold (correlation cutoff)", 0.10, 0.50, step=0.05, key="threshold")
    is_main = label == MAIN_TEST["null"] and lag == MAIN_TEST["lag"] and abs(threshold - MAIN_TEST["threshold"]) < 1e-9
    st.button("Back to the main test", on_click=reset_to_main_test, disabled=is_main)
    st.caption(sample_note())

null = NULLS[label]
sim, observed, years = simulate(null, lag, threshold)
tails = {stat: "lower" if stat == "Mean Transition Rate" else "upper" for stat in observed}
p_values = {stat: eco._p_value(sim[stat], obs, tails[stat]) for stat, obs in observed.items()}
beyond = [HEADLINE[s] for s in HEADLINE if p_values[s] < eco.SIGNIFICANCE]

if is_main:
    st.markdown("**Main test.** These are the baseline settings of the paper, so this is the result to quote.")
else:
    st.warning("**Exploratory.** You have moved away from the main test. If you try enough settings, some will look "
               "significant by luck, so treat anything found here as an idea to check, not a result.")

if beyond:
    st.info(f"**Beyond chance at the 5% level:** {', '.join(beyond)}. With three statistics tested, one can cross "
            "the line by luck.")
else:
    st.info("**No structure detected.** None of the three measures shows more structure than chance alone produces. "
            "That does not prove there is none: see below for how weak a leader the test could miss.")

steps = {"Mean # Leaders": 1 / years, "Mean # Followers": 1 / years,
         "Mean Transition Rate": 1 / ((years - 1) * load_returns().shape[1])}
for col, (stat, name) in zip(st.columns(3), HEADLINE.items()):
    with col:
        st.subheader(name)
        st.write(in_words(stat, sim[stat], observed[stat]))
        show_figure(eco.plot_null_histogram(sim[stat], observed[stat], AXIS.get(stat, name), steps[stat]))
st.caption(f"{label}: {NULL_HELP[null]}")

power_panel()

st.header("All statistics")
table = pd.DataFrame([{
    "Statistic": stat,
    "Observed": obs,
    "Chance average": sim[stat].mean(),
    "Chance 5%": sim[stat].quantile(0.05),
    "Chance 95%": sim[stat].quantile(0.95),
    "Structure would show as": "a higher value" if tails[stat] == "upper" else "a lower value",
    "p-value": p_values[stat],
} for stat, obs in observed.items()]).set_index("Statistic")
st.dataframe(table.style.format(precision=3), width="stretch")
