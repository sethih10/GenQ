"""PLAN.md S4.7.1 / NOTES/agent-layout.md: the four agents are
NotImplementedError stubs until M0's LeMat-Synth decision + API keys exist.
This just confirms they fail loudly (not silently) and stay importable, so
the rest of the pipeline can depend on the Protocol contracts without the
agents/ package breaking `import litbench`.
"""

import pytest

from litbench.agents.critic.agent import CriticAgent
from litbench.agents.localizer.agent import LocalizerAgent
from litbench.agents.text_extractor.agent import TextExtractorAgent
from litbench.agents.vlm_extractor.agent import VlmExtractorAgent


def test_text_extractor_agent_is_implemented():
    """Agent 1 is real as of 2026-08-21 -- the first of the four. It satisfies
    the `MethodExtractor` Protocol and is exercised in tests/test_extract_agent.py
    against a fake model response. The other three still raise, and that is the
    honest state: PLAN.md S4.7 says "a stub that makes a real call is worse
    than no stub"."""
    agent = TextExtractorAgent()
    assert hasattr(agent, "extract") and hasattr(agent, "extract_full")
    assert agent.model


def test_vlm_extractor_agent_raises_not_implemented():
    with pytest.raises(NotImplementedError):
        VlmExtractorAgent().extract(["fig1.png"])


def test_critic_agent_raises_not_implemented():
    with pytest.raises(NotImplementedError):
        CriticAgent().vote("functional", [])


def test_localizer_agent_raises_not_implemented():
    with pytest.raises(NotImplementedError):
        LocalizerAgent().localize("some paper text", "equation_of_state")
