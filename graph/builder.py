
from langgraph.graph import StateGraph, START, END

from graph.state import NexusState

from agents.supervisor import supervisor_agent
from agents.research import research_agent
from agents.knowledge import knowledge_agent
from agents.doc_research import doc_research_agent
from agents.analysis import analysis_agent
from agents.fact_checker import fact_checker_agent
from agents.report_writer import report_writer_agent
from agents.general import general_agent

from agents.human_review import (
    approval_node,
    cancelled_agent
)

from graph.routing import after_approval


def hybrid_merge_node(state: NexusState):

    print("\n[HYBRID] Both research branches completed.")

    return {
        "execution_log": [
            "Web and document research successfully merged"
        ]
    }


def build_graph(checkpointer=None):

    builder = StateGraph(NexusState)

    # Register agents

    builder.add_node("supervisor", supervisor_agent)
    builder.add_node("approval", approval_node)
    builder.add_node("cancelled", cancelled_agent)

    # Normal and hybrid web research use the same agent function.
    builder.add_node("research", research_agent)
    builder.add_node("hybrid_research", research_agent)

    builder.add_node("knowledge", knowledge_agent)
    builder.add_node("doc_research", doc_research_agent)

    builder.add_node("analysis", analysis_agent)
    builder.add_node("fact_checker", fact_checker_agent)
    builder.add_node("report", report_writer_agent)
    builder.add_node("general", general_agent)

    builder.add_node("hybrid_merge", hybrid_merge_node)

    # Entry point

    builder.add_edge(START, "supervisor")
    builder.add_edge("supervisor", "approval")

    # Human approval routing

    builder.add_conditional_edges(
        "approval",
        after_approval,
        {
            "supervisor": "supervisor",
            "cancelled": "cancelled",
            "research": "research",
            "hybrid_research": "hybrid_research",
            "doc_research": "doc_research",
            "analysis": "analysis",
            "report": "report",
            "knowledge": "knowledge",
            "general": "general"
        }
    )

    # Normal research

    builder.add_edge("research", "analysis")

    # Hybrid parallel execution and synchronization

    builder.add_edge(
        ["hybrid_research", "doc_research"],
        "hybrid_merge"
    )

    builder.add_edge("hybrid_merge", "analysis")

    # Analysis pipeline

    builder.add_edge("analysis", "fact_checker")
    builder.add_edge("fact_checker", "report")

    # Terminal nodes

    builder.add_edge("report", END)
    builder.add_edge("knowledge", END)
    builder.add_edge("general", END)
    builder.add_edge("cancelled", END)

    return builder.compile(
        checkpointer=checkpointer
    )
