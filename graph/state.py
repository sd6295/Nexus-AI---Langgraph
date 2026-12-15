
import operator

from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


# ============================================================
# ROUTE TYPES
# ============================================================

Route = Literal[
    "research",
    "analysis",
    "report",
    "knowledge",
    "hybrid",
    "general"
]


# ============================================================
# SUPERVISOR OUTPUT SCHEMA
# ============================================================

class SupervisorDecision(BaseModel):

    objective_summary: str = Field(
        description="A short summary of the user's objective."
    )

    standalone_objective: str = Field(
        description=(
            "The user's request rewritten so it is fully "
            "self-contained, resolving references using "
            "conversation history."
        )
    )

    route: Route = Field(
        description="The most suitable agent route."
    )

    reasoning: str = Field(
        description="Why this route was selected."
    )

    plan: list[str] = Field(
        description="A step-by-step execution plan."
    )


# ============================================================
# FACT-CHECKER OUTPUT SCHEMA
# ============================================================

class ClaimsToVerify(BaseModel):

    claims: list[str] = Field(
        description=(
            "Up to three specific, important factual claims "
            "that can be checked using external evidence."
        )
    )


# ============================================================
# SHARED LANGGRAPH STATE
# ============================================================

class NexusState(TypedDict, total=False):

    # Conversation
    messages: Annotated[list[BaseMessage], add_messages]

    # User objective
    objective: str
    objective_summary: str

    # Supervisor decisions
    route: Route
    reasoning: str
    plan: list[str]

    # Agent outputs
    research_result: str
    knowledge_result: str
    analysis_result: str
    fact_check_result: str
    result: str

    # Human-in-the-loop
    approval_status: str
    user_feedback: str

    # Execution tracking
    execution_log: Annotated[list[str], operator.add]
