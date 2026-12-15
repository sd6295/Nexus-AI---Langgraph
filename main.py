
from graph.execution import (
    run_nexus,
    create_thread_id
)

from graph.checkpoint import close_checkpoint

from config.settings import REQUIRE_APPROVAL

from rag import ingest_path, list_sources


# ============================================================
# NEXUS AI APPLICATION
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("WELCOME TO NEXUS AI")
    print("Multi-Agent Research & Intelligence System")
    print("=" * 60)

    thread_id = "default"

    require_approval = REQUIRE_APPROVAL

    print("\nCurrent Thread:", thread_id)

    print(
        "Human Approval:",
        "ON" if require_approval else "OFF"
    )

    try:

        sources = list_sources()

        print("Indexed Documents:", len(sources))

    except Exception as error:

        print("Could not read document index:", error)

    print("\nAVAILABLE COMMANDS:")

    print("/new                 - Create a new conversation")
    print("/thread <id>         - Switch conversation")
    print("/ingest <path>       - Ingest documents")
    print("/sources             - List indexed documents")
    print("/approval on         - Enable human approval")
    print("/approval off        - Disable human approval")
    print("exit                 - Exit Nexus AI")

    # ========================================================
    # MAIN INTERACTION LOOP
    # ========================================================

    while True:

        objective = input(
            f"\n[{thread_id}] Enter your objective: "
        ).strip()

        if objective.lower() in ("exit", "quit"):

            print("\nNexus AI shutting down.")

            break

        if not objective:

            print("Please enter an objective.")

            continue

        # ----------------------------------------------------
        # CREATE NEW THREAD
        # ----------------------------------------------------

        if objective == "/new":

            thread_id = create_thread_id()

            print(
                f"Started new conversation: {thread_id}"
            )

            continue

        # ----------------------------------------------------
        # SWITCH THREAD
        # ----------------------------------------------------

        if objective.startswith("/thread "):

            new_thread = objective.split(
                maxsplit=1
            )[1].strip()

            if new_thread:

                thread_id = new_thread

                print(
                    f"Switched to thread: {thread_id}"
                )

            continue

        # ----------------------------------------------------
        # HUMAN APPROVAL SETTINGS
        # ----------------------------------------------------

        if objective.startswith("/approval"):

            parts = objective.split()

            if len(parts) == 2:

                setting = parts[1].lower()

                if setting == "on":

                    require_approval = True

                elif setting == "off":

                    require_approval = False

                else:

                    print("Use /approval on or /approval off")

                    continue

            else:

                print("Use /approval on or /approval off")

                continue

            print(
                "Human Approval:",
                "ON" if require_approval else "OFF"
            )

            continue

        # ----------------------------------------------------
        # DOCUMENT INGESTION
        # ----------------------------------------------------

        if objective.startswith("/ingest"):

            parts = objective.split(
                maxsplit=1
            )

            path = (
                parts[1].strip().strip("\"'")
                if len(parts) > 1
                else "documents"
            )

            try:

                total = ingest_path(path)

                print(
                    f"\nSuccessfully indexed {total} chunks."
                )

            except Exception as error:

                print("\nDocument ingestion failed:", error)

            continue

        # ----------------------------------------------------
        # LIST INDEXED DOCUMENTS
        # ----------------------------------------------------

        if objective == "/sources":

            try:

                sources = list_sources()

                if sources:

                    print("\nINDEXED DOCUMENTS:")

                    for source in sources:

                        print("-", source)

                else:

                    print("No documents indexed.")

            except Exception as error:

                print("Could not retrieve sources:", error)

            continue

        # ----------------------------------------------------
        # RUN NEXUS AI
        # ----------------------------------------------------

        try:

            run_nexus(
                objective=objective,
                thread_id=thread_id,
                require_approval=require_approval
            )

        except Exception as error:

            print("\n[NEXUS ERROR]", error)


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\n\nNexus AI interrupted by user.")

    finally:

        close_checkpoint()
