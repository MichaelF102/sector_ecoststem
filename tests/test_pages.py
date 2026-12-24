"""Every dashboard page renders on the committed data without an exception."""

import pytest
from streamlit.testing.v1 import AppTest

import main as eco

VIEWS = ["signal_or_noise", "robustness", "pair_explorer", "data_health"]


def run(path):
    app = AppTest.from_file(str(eco.ROOT / path), default_timeout=120).run()
    assert not app.exception, [e.value for e in app.exception]
    return app


@pytest.mark.parametrize("view", VIEWS)
def test_view_renders(view):
    app = run(f"views/{view}.py")
    assert app.title
    assert not any("saved from different" in w.value for w in app.warning)


def test_ecosystem_page_renders():
    assert run("app.py").title[0].value == "Sector Ecosystem Model"


def test_pair_explorer_survives_picking_the_other_sector():
    app = run("views/pair_explorer.py")
    second = app.selectbox[1].value
    app.selectbox[0].set_value(second).run()
    assert not app.exception
    assert app.selectbox[1].value != second


def test_signal_page_flags_exploratory_settings_and_resets():
    app = run("views/signal_or_noise.py")
    assert not app.warning
    app.slider(key="lag").set_value(3).run()
    assert not app.exception and "Exploratory" in app.warning[0].value
    app.sidebar.button[0].click().run()
    assert not app.exception and not app.warning
    assert app.slider(key="lag").value == eco.BASELINE.lag
