
from langgraph.types import interrupt
from langchain_core.runnables import RunnableConfig

from graph.state import NexusState


APPROVAL_ROUTES = {
    "research",
    "analysis",
    "report",
    "hybrid"
}


def approval_node(
    state: NexusState,
    config: RunnableConfig
):
    """Pause execution and request human approval."""

    require = config.get(
        "configurable", {}
    ).get("require_approval", True)

    if not require or state.get("route") not in APPROVAL_ROUTES:

        return {
            "approval_status": "approved",
            "execution_log": ["Plan auto-approved"]
        }

    decision = interrupt({
        "objective_summary": {state.get("objective_summary", "")},
        "route": {state.get("route", "")},
        "reasoning": {state.get("reasoning", "")},
        "plan": state.get("plan")
    })

    action = "reject"
    feedback = ""

    if isinstance(decision, dict):
        action = decision.get("action", "reject")
        feedback = decision.get("feedback", "")

    if action == "approve":

        return {
            "approval_status": "approved",
            "execution_log": ["User approved the plan"]
        }

    if action == "revise":

        return {
            "approval_status": "revise",
            "user_feedback": feedback,
            "execution_log": [
                f"User requested plan changes: {feedback}"
            ]
        }

    return {
        "approval_status": "rejected",
        "execution_log": ["User rejected the plan"]
    }


def cancelled_agent(state: NexusState):

    from langchain_core.messages import AIMessage

    message = (
        "The plan was rejected, so no agents were run. "
        "Rephrase your request whenever you're ready."
    )

    return {
        "result": message,
        "messages": [AIMessage(content=message)],
        "execution_log": ["Run cancelled by user"]
    }
