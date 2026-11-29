"""LangGraph workflow — v2.0: multi-asset analysis + trigger subgraph.

Two subgraphs:
  1. weekly_graph: Full weekly analysis (Fri 21:00)
  2. trigger_graph: Post-trigger LLM re-evaluation (when condition fires)
"""

from langgraph.graph import END, StateGraph

from src.agents.fed_agent import fed_agent as fed_node
from src.agents.fusion_agent import fusion_agent_multi as fusion_node
from src.agents.macro_agent import macro_agent as macro_node
from src.agents.news_agent import news_agent as news_node
from src.agents.portfolio_agent import portfolio_agent_multi as portfolio_node
from src.agents.risk_agent import risk_agent_multi as risk_node
from src.agents.ta_agent import ta_agent as ta_node
from src.state import AgentState


def build_weekly_graph() -> StateGraph:
    """Build the v2.0 weekly analysis workflow graph.

    Architecture:
             -> Macro  ->
      TA                Fusion -> Risk -> Portfolio
             -> Fed   ->
             -> News  ->
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("ta", ta_node)
    workflow.add_node("macro", macro_node)
    workflow.add_node("fed", fed_node)
    workflow.add_node("news", news_node)
    workflow.add_node("fusion", fusion_node)
    workflow.add_node("risk", risk_node)
    workflow.add_node("portfolio", portfolio_node)

    # TA -> Macro, Fed, News (parallel)
    workflow.set_entry_point("ta")
    workflow.add_edge("ta", "macro")
    workflow.add_edge("ta", "fed")
    workflow.add_edge("ta", "news")

    # Macro + Fed + News -> Fusion
    workflow.add_edge("macro", "fusion")
    workflow.add_edge("fed", "fusion")
    workflow.add_edge("news", "fusion")

    # Fusion -> Risk -> Portfolio -> END
    workflow.add_edge("fusion", "risk")
    workflow.add_edge("risk", "portfolio")
    workflow.add_edge("portfolio", END)

    return workflow.compile()


def build_trigger_graph() -> StateGraph:
    """Build the post-trigger re-evaluation graph.

    When a condition fires (entry/stop-loss/take-profit), this graph:
    1. Fetches fresh market data for the triggered asset
    2. Runs TA on that single asset
    3. Runs LLM analysis to decide: adjust stop, add, reduce, or exit
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("ta", ta_node)
    workflow.add_node("fusion", fusion_node)
    workflow.add_node("risk", risk_node)
    workflow.add_node("portfolio", portfolio_node)

    workflow.set_entry_point("ta")
    workflow.add_edge("ta", "fusion")
    workflow.add_edge("fusion", "risk")
    workflow.add_edge("risk", "portfolio")
    workflow.add_edge("portfolio", END)

    return workflow.compile()


def run_weekly_analysis(state: AgentState) -> dict:
    """Run a full v2.0 weekly analysis cycle."""
    graph = build_weekly_graph()
    result = graph.invoke(state)
    return result.get("final_report", {})


def run_trigger_analysis(state: AgentState) -> dict:
    """Run a post-trigger re-evaluation."""
    graph = build_trigger_graph()
    result = graph.invoke(state)
    return result.get("final_report", {})


# v1.x compat
def build_graph() -> StateGraph:
    """v1.x compat: build weekly graph."""
    return build_weekly_graph()