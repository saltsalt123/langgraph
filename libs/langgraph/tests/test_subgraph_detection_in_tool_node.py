"""Tests for find_subgraph_pregel detecting sub-agents inside tool functions.

Part 1 of the fix for issue #7910: ToolNode wraps tool functions in a class
method (_func), so find_subgraph_pregel's BFS over nonlocals only sees module
globals — not the user's tool closures where sub-graph references live.
"""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.outputs import ChatResult, ChatGeneration

from langgraph.graph import StateGraph, END, MessagesState
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.pregel._utils import find_subgraph_pregel
from langgraph.pregel import Pregel
from typing import Annotated


# ---------------------------------------------------------------------------
# Helper: build a minimal agent graph with StateGraph + ToolNode
# ---------------------------------------------------------------------------

class AgentState(MessagesState):
    """Minimal agent state with messages."""
    pass


def _build_minimal_agent(
    tools: list,
    name: str = "agent",
) -> Pregel:
    """Build a minimal ReAct-style agent using StateGraph + ToolNode.

    This avoids create_react_agent which needs model.bind_tools().
    """
    from langgraph.prebuilt import ToolNode

    tool_node = ToolNode(tools, name="tools")

    def call_model(state: AgentState) -> dict:
        """Call the model and return a response."""
        # Just return a canned response — we only need the graph structure
        # for detection testing, not actual execution
        return {"messages": [AIMessage(content=f"Response from {name}")]}

    def should_continue(state: AgentState) -> str:
        """Route to tools or end."""
        return "tools" if state.get("messages") and state["messages"][-1].tool_calls else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    compiled = graph.compile()
    compiled.name = name
    return compiled


# ---------------------------------------------------------------------------
# Helper tools
# ---------------------------------------------------------------------------

@tool("dummy_tool", description="A dummy tool")
def dummy_tool(query: str) -> str:
    """Tool that does nothing meaningful."""
    return f"dummy result for: {query}"


# ---------------------------------------------------------------------------
# Tests for find_subgraph_pregel detection
# ---------------------------------------------------------------------------


def test_detects_sub_agent_in_tool_node():
    """find_subgraph_pregel should find a sub-agent when a ToolNode
    has a tool whose closure captures a CompiledStateGraph."""
    # Create sub-agent
    weather_agent = _build_minimal_agent([dummy_tool], name="weather_agent")

    # Tool that captures the sub-agent in its closure
    @tool("call_weather", description="Query weather agent")
    def call_weather(city: str) -> str:
        return weather_agent.invoke(
            {"messages": [HumanMessage(f"Weather in {city}?")]}
        )["messages"][-1].content

    # Build supervisor
    supervisor = _build_minimal_agent([call_weather], name="supervisor")
    assert isinstance(supervisor, Pregel)

    # Get the ToolNode from the supervisor graph's PregelNode.bound
    tools_node = supervisor.nodes.get("tools")
    assert tools_node is not None, "Expected supervisor to have a 'tools' node"
    assert hasattr(tools_node, "bound"), f"Expected PregelNode, got {type(tools_node)}"
    tool_node = tools_node.bound
    assert isinstance(tool_node, ToolNode), f"Expected ToolNode, got {type(tool_node)}"

    # Before the fix, find_subgraph_pregel(tool_node) returns None
    # After the fix, it should find the weather_agent
    result = find_subgraph_pregel(tool_node)
    assert result is not None, (
        "find_subgraph_pregel should detect sub-agent inside ToolNode, "
        "but got None. The tool call_weather captures weather_agent "
        "in its closure, which should be discoverable."
    )
    assert result.name == "weather_agent", (
        f"Expected sub-agent name 'weather_agent', got '{result.name}'"
    )


def test_empty_tool_node_returns_none():
    """A ToolNode with no tools that reference sub-graphs should return None."""
    tn = ToolNode([dummy_tool], name="tools")
    result = find_subgraph_pregel(tn)
    assert result is None, (
        "No sub-agent expected for a ToolNode with simple tools, "
        f"but got {result}"
    )


def test_supervisor_and_weather_agent_both_detectable():
    """Both the supervisor and weather_agent should be independently detectable."""
    # The weather_agent itself is a Pregel — find_subgraph_pregel should find it directly
    weather_agent = _build_minimal_agent([dummy_tool], name="weather_agent")
    result = find_subgraph_pregel(weather_agent)
    assert result is not None
    assert result.name == "weather_agent"

    # Build supervisor with a tool that captures the weather_agent
    @tool("call_weather", description="Query weather agent")
    def call_weather(city: str) -> str:
        return weather_agent.invoke(
            {"messages": [HumanMessage(f"Weather in {city}?")]}
        )["messages"][-1].content

    supervisor = _build_minimal_agent([call_weather], name="supervisor")
    assert isinstance(supervisor, Pregel)

    # The supervisor's ToolNode should also detect the weather_agent
    tools_node = supervisor.nodes.get("tools")
    assert tools_node is not None
    assert hasattr(tools_node, "bound")
    tool_node = tools_node.bound
    assert isinstance(tool_node, ToolNode)
    result_from_tools = find_subgraph_pregel(tool_node)
    assert result_from_tools is not None
    assert result_from_tools.name == "weather_agent"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
