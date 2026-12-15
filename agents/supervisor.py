
from langchain_core.messages import SystemMessage, HumanMessage

from config.llm import llm
from graph.state import NexusState, SupervisorDecision
from prompts.agent_prompts import SUPERVISOR_SYSTEM_PROMPT

from rag import list_sources
from agents.utils import format_history


# Structured output from Gemini
supervisor_llm = llm.with_structured_output(SupervisorDecision)


def describe_sources() -> str:
    """List indexed documents for the supervisor."""

    sources = list_sources()

    if not sources:
        return "None. No documents have been indexed."

    return "\n".join(f"- {name}" for name in sources)


def supervisor_agent(state: NexusState):

    print("\n[SUPERVISOR] Understanding objective...")

    user_content = (
        f"INDEXED DOCUMENTS:\n{describe_sources()}\n\n"
        f"CONVERSATION HISTORY:\n{format_history(state)}\n\n"
        f"LATEST USER MESSAGE:\n{state.get('objective', '')}"
    )

    feedback = state.get("user_feedback", "")

    # Handle plan revision requested through HITL
    if feedback:

        user_content += (
            f"\n\nPREVIOUS PLAN (the user asked for changes):\n"
            f"{state.get('plan', [])}\n\n"
            f"USER FEEDBACK ON THE PLAN:\n{feedback}\n\n"
            f"Revise the route and plan to address this feedback."
        )

    decision = supervisor_llm.invoke([
        SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
        HumanMessage(content=user_content)
    ])

    decision = SupervisorDecision.model_validate(decision)

    print("[SUPERVISOR] Selected route:", decision.route)
    print("[SUPERVISOR] Reasoning:", decision.reasoning)

    return {
        "objective": decision.standalone_objective,
        "objective_summary": decision.objective_summary,
        "route": decision.route,
        "reasoning": decision.reasoning,
        "plan": decision.plan,
        "execution_log": [
            f"Supervisor selected route: {decision.route}"
        ]
    }
