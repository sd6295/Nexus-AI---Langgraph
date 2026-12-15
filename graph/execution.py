
import uuid
from langchain_core.messages import HumanMessage
from typing import cast

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from graph.builder import build_graph
from graph.checkpoint import checkpointer
from graph.state import NexusState

from config.settings import REQUIRE_APPROVAL


# ============================================================
# 1. COMPILE NEXUS GRAPH
# ============================================================

nexus_graph = build_graph(
    checkpointer=checkpointer
)


# ============================================================
# 2. THREAD MANAGEMENT
# ============================================================

def create_thread_id() -> str:

    return uuid.uuid4().hex[:8]


def get_config(
    thread_id: str,
    require_approval: bool = True
) -> RunnableConfig:

    return {
        "configurable": {
            "thread_id": thread_id,
            "require_approval": require_approval
        }
    }


# ============================================================
# 3. INTERRUPT DETECTION
# ============================================================

def get_pending_interrupt(config: RunnableConfig):

    snapshot = nexus_graph.get_state(config)

    for task in snapshot.tasks:

        if task.interrupts:

            return task.interrupts[0].value

    return None


# ============================================================
# 4. HUMAN APPROVAL HANDLER
# ============================================================

def cli_approval_handler(request: dict) -> dict:

    print("\n" + "=" * 65)
    print("NEXUS AI - PLAN AWAITING YOUR APPROVAL")
    print("=" * 65)

    print("\nObjective:", request.get("objective_summary", ""))

    print("Route:", request.get("route", ""))

    print("Reasoning:", request.get("reasoning", ""))

    print("\nExecution Plan:")

    for index, step in enumerate(
        request.get("plan", []),
        start=1
    ):

        print(f"{index}. {step}")

    print("\nOPTIONS:")
    print("1. Approve plan")
    print("2. Reject plan")
    print("3. Request changes")

    while True:

        choice = input("\nYour decision: ").strip().lower()

        if choice in ("1", "y", "yes", "approve"):

            return {"action": "approve"}

        elif choice in ("2", "n", "no", "reject"):

            return {"action": "reject"}

        elif choice in ("3", "revise"):

            feedback = input(
                "Describe the changes you want: "
            ).strip()

            if feedback:

                return {
                    "action": "revise",
                    "feedback": feedback
                }

            print("Please provide revision feedback.")

        else:

            print("Invalid choice. Try again.")


# ============================================================
# 5. EXECUTION SUMMARY
# ============================================================

def display_execution_summary(result: dict, thread_id: str):

    print("\n" + "=" * 65)
    print("NEXUS AI - EXECUTION SUMMARY")
    print("=" * 65)

    print("\nThread:", thread_id)

    print(
        "Objective:",
        result.get("objective_summary", "")
    )

    print(
        "Selected Route:",
        result.get("route", "")
    )

    print(
        "Reasoning:",
        result.get("reasoning", "")
    )

    print("\nExecution Plan:")

    for index, task in enumerate(
        result.get("plan", []),
        start=1
    ):

        print(f"{index}. {task}")

    print("\nExecution History:")

    for event in result.get("execution_log", []):

        print("-", event)

    print("\n" + "=" * 65)
    print("FINAL RESULT")
    print("=" * 65)

    print(result.get("result", "No result generated."))

    print("\n" + "=" * 65)


# ============================================================
# 6. MAIN EXECUTION FUNCTION
# ============================================================

def run_nexus(
    objective: str,
    thread_id: str,
    require_approval: bool = REQUIRE_APPROVAL
):

    if not objective or not objective.strip():

        raise ValueError("Objective cannot be empty.")

    config = get_config(
        thread_id,
        require_approval
    )

    # Check whether an older execution is awaiting approval.

    previous = nexus_graph.get_state(config).values

    log_offset = len(
        previous.get("execution_log", [])
    )

    if get_pending_interrupt(config) is not None:

        print(
            "\n[NEXUS] This thread has a pending approval. "
            "Resuming the previous execution first. "
            "Your new message was not submitted."
        )

        graph_input = None

    else:

        graph_input = cast(
            NexusState,
            {
                "messages": [],
                "objective": objective.strip(),

                # Reset outputs for the new execution.

                "research_result": "",
                "knowledge_result": "",
                "analysis_result": "",
                "fact_check_result": "",
                "result": "",

                "approval_status": "",
                "user_feedback": ""
            }
        )

        # Add the new user message.
        from langchain_core.messages import HumanMessage

        graph_input["messages"] = [
            HumanMessage(content=objective.strip())
        ]

    # ========================================================
    # EXECUTE GRAPH UNTIL COMPLETION
    # ========================================================

    while True:

        if graph_input is None:

            request = get_pending_interrupt(config)

            if request is None:

                raise RuntimeError(
                    "Expected an approval interrupt, but none was found."
                )

            decision = cli_approval_handler(request)

            graph_input = Command(
                resume=decision
            )

        result = nexus_graph.invoke(
            graph_input,
            config=config
        )

        request = get_pending_interrupt(config)

        if request is None:

            break

        graph_input = None

    # ========================================================
    # DISPLAY FINAL RESULT
    # ========================================================

    new_log = result.get("execution_log", [])[log_offset:]

    display_result = dict(result)
    display_result["execution_log"] = new_log

    display_execution_summary(
        display_result,
        thread_id
    )

    return result

# ============================================================
# STREAMLIT UI EXECUTION FUNCTIONS
# ============================================================

def start_nexus(
    objective: str,
    thread_id: str,
    require_approval: bool = True
):
    """Start a new Nexus execution without terminal input."""

    if not objective.strip():
        raise ValueError("Objective cannot be empty.")

    config = get_config(thread_id, require_approval)

    if get_pending_interrupt(config) is not None:
        raise RuntimeError(
            "This thread already has an execution awaiting approval."
        )

    graph_input = cast(NexusState, {
        "messages": [
            HumanMessage(content=objective.strip())
        ],
        "objective": objective.strip(),
        "research_result": "",
        "knowledge_result": "",
        "analysis_result": "",
        "fact_check_result": "",
        "result": "",
        "approval_status": "",
        "user_feedback": "",
    })

    result = nexus_graph.invoke(
        graph_input,
        config=config
    )

    pending = get_pending_interrupt(config)

    if pending is not None:
        return {
            "status": "pending",
            "request": pending,
            "result": result
        }

    return {
        "status": "completed",
        "result": result
    }


def resume_nexus(
    thread_id: str,
    decision: dict,
    require_approval: bool = True
):
    """Resume an interrupted execution using a UI decision."""

    config = get_config(thread_id, require_approval)

    if get_pending_interrupt(config) is None:
        raise RuntimeError(
            "No pending approval exists for this thread."
        )

    result = nexus_graph.invoke(
        Command(resume=decision),
        config=config
    )

    pending = get_pending_interrupt(config)

    if pending is not None:
        return {
            "status": "pending",
            "request": pending,
            "result": result
        }

    return {
        "status": "completed",
        "result": result
    }
