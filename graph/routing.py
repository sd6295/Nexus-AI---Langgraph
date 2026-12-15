
from graph.state import NexusState


def route_decision(state: NexusState) -> str | list[str]:
    route = state.get("route", "supervisor")

    if route == "hybrid":
        return ["hybrid_research", "doc_research"]

    return route


def after_approval(state: NexusState) -> str | list[str]:

    status = state.get("approval_status")

    if status == "revise":
        return "supervisor"

    if status == "rejected":
        return "cancelled"

    return route_decision(state)
