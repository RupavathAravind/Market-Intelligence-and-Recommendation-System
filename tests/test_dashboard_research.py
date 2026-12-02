"""Headless test of the Streamlit 'Backtest & Research' view.

Runs app.py with Streamlit's AppTest (no browser, no API, no database) and
renders every analysed experiment found in reports/.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.dashboard import research_view  # noqa: E402


APP = str(Path(__file__).resolve().parents[1] / "app.py")


def open_research_view():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.radio[0].set_value("Backtest & Research").run()
    assert not at.exception, at.exception
    return at


def test_research_view_renders_without_api():
    at = open_research_view()
    headers = [h.value for h in at.header]
    assert "Backtest & Research" in headers


def test_every_analysed_experiment_renders():
    analysed = [
        c.name
        for c in research_view.experiment_configs()
        if research_view.status_of(c.name).startswith("✅")
    ]
    if not analysed:
        pytest.skip("no analysed experiments in reports/")

    at = open_research_view()
    selector = at.selectbox(key="research_experiment")
    assert len(selector.options) == len(analysed)

    for option in selector.options:
        selector.set_value(option).run()
        assert not at.exception, (option, at.exception)
        selector = at.selectbox(key="research_experiment")


def test_status_lists_every_configured_experiment():
    names = [c.name for c in research_view.experiment_configs()]
    statuses = {name: research_view.status_of(name) for name in names}
    assert all(s[0] in "✅⏳⬜" for s in statuses.values())
    for name, status in statuses.items():
        command = research_view.next_command(name)
        assert (command == "") == status.startswith("✅")


def test_research_log_comes_from_readme():
    log = research_view.research_log_markdown()
    assert log.startswith("## What we learned")
    assert "Phase 1" in log
