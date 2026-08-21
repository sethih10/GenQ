"""execute/offline.py -- PLAN.md S5.1's self-imposed offline rule.

The rule is self-imposed, which is exactly why it needs a test: nothing about
the site enforces it, so the only thing standing between us and a job that
quietly downloads a checkpoint mid-run is this check and the job script that
sets up for it. (Measured on LUMI 2026-08-20: a compute node *can* reach
1.1.1.1:443 with the proxies unset. The door is genuinely unlocked -- see
NOTES/compute-plane-network.md.)
"""

from __future__ import annotations

import pytest

from litbench.execute.offline import (
    PROXY_VARS,
    REQUIRED_OFFLINE_FLAGS,
    check_offline_discipline,
    offline_flag_violations,
    proxy_discipline_violations,
)


@pytest.fixture
def clean_env(monkeypatch):
    """A compute-plane environment set up the way the job script sets it up."""
    for name in PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in REQUIRED_OFFLINE_FLAGS.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def test_clean_environment_has_no_violations(clean_env):
    assert proxy_discipline_violations() == []
    assert offline_flag_violations() == []


@pytest.mark.parametrize("var", PROXY_VARS)
def test_any_set_proxy_variable_is_a_violation(clean_env, var):
    clean_env.setenv(var, "http://proxy.example:8080")
    assert proxy_discipline_violations() == [var]


def test_an_empty_proxy_variable_is_not_a_violation(clean_env):
    """The job script blanks rather than unsets in some shells; an empty value
    routes no traffic, so treating it as a violation would fail every task for
    nothing."""
    clean_env.setenv("http_proxy", "")
    assert proxy_discipline_violations() == []


def test_missing_offline_flag_is_a_violation(clean_env):
    clean_env.delenv("HF_HUB_OFFLINE")
    violations = offline_flag_violations()
    assert len(violations) == 1
    assert "HF_HUB_OFFLINE" in violations[0]


def test_probe_is_skipped_when_the_environment_is_already_wrong(clean_env):
    """No point paying a 5 s timeout per array task to learn something we are
    not going to act on -- the task fails on the env violation regardless."""
    clean_env.setenv("https_proxy", "http://proxy.example:8080")
    report = check_offline_discipline()
    assert report["env_discipline_ok"] is False
    assert report["network_reachable"] is None


def test_report_shape_is_stable(clean_env, monkeypatch):
    """The report is embedded verbatim in every provenance record (S5.5), so
    its keys are part of the on-disk format, not an implementation detail."""
    monkeypatch.setattr("litbench.execute.offline.network_reachable", lambda *a, **k: False)
    report = check_offline_discipline()
    assert set(report) == {
        "proxy_vars_set",
        "offline_flag_violations",
        "network_reachable",
        "probe",
        "env_discipline_ok",
    }
    assert report["env_discipline_ok"] is True


def test_enforce_offline_raises_on_a_reachable_network(clean_env, monkeypatch):
    from litbench.execute.task import OfflineDisciplineError, enforce_offline

    monkeypatch.setattr("litbench.execute.offline.network_reachable", lambda *a, **k: True)
    with pytest.raises(OfflineDisciplineError, match="unlocked door"):
        enforce_offline()
    # ...and records it instead when told to, which is what LUMI actually needs.
    report = enforce_offline(allow_reachable_network=True)
    assert report["network_reachable"] is True
