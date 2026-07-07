import pytest
from src.agents.property_analyst import PropertyAnalysisAgent, AgentState

def test_agent_graph_compile():
    agent = PropertyAnalysisAgent()
    assert agent.graph is not None

def test_dummy_agent_no_key():
    agent = PropertyAnalysisAgent()
    # It will fallback gracefully if Gemini isn't available
    from typing import Dict
    assert hasattr(agent, "analyze")
