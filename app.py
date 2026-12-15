
import streamlit as st

import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, AIMessage

from graph.execution import (
    nexus_graph,
    get_config,
    get_pending_interrupt,
    start_nexus,
    resume_nexus,
    create_thread_id
)

from rag import ingest_path, list_sources


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Nexus AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0B0D13;
    color: #F1F1F5;
}

[data-testid="stSidebar"] {
    background: #11131C;
    border-right: 1px solid #242633;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #F5F5FA !important;
}

.nexus-logo {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 27px;
    font-weight: 700;
    letter-spacing: -1.2px;
    color: #FFFFFF;
}

.nexus-logo span {
    color: #A78BFA;
}

.nexus-subtitle {
    color: #777B8F;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 4px;
}

.hero {
    padding: 30px 0 22px 0;
}

.hero-label {
    color: #A78BFA;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 39px;
    line-height: 1.2;
    font-weight: 700;
    letter-spacing: -1.5px;
    color: #FFFFFF;
    margin-top: 10px;
}

.hero-description {
    color: #9295A8;
    font-size: 15px;
    margin-top: 10px;
}

.metric-card {
    background: #151823;
    border: 1px solid #282B3A;
    border-radius: 13px;
    padding: 17px;
    min-height: 105px;
}

.metric-label {
    color: #9295A8;
    font-size: 12px;
}

.metric-value {
    color: #FFFFFF;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    font-weight: 700;
    margin-top: 8px;
}

.section-label {
    font-size: 12px;
    font-weight: 700;
    color: #A78BFA;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin: 25px 0 12px 0;
}

.info-card {
    background: #151823;
    border: 1px solid #282B3A;
    border-radius: 12px;
    padding: 18px;
}

div[data-testid="stChatMessage"] {
    background: #151823;
    border: 1px solid #282B3A;
    border-radius: 12px;
    padding: 15px;
}

.stButton > button {
    border-radius: 9px;
    border: 1px solid #37394B;
    background: #1A1D29;
    color: #FFFFFF;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    border-color: #A78BFA;
    color: #C4B5FD;
}

div.stButton > button[kind="primary"] {
    background: #8B5CF6;
    border: none;
    color: white;
}

div.stButton > button[kind="primary"]:hover {
    background: #7C3AED;
    color: white;
}

.stTextArea textarea,
.stTextInput input {
    background: #151823 !important;
    color: white !important;
    border: 1px solid #343748 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"] {
    background: #151823;
    border: 1px dashed #49445E;
    border-radius: 12px;
    padding: 12px;
}

hr {
    border-color: #292C3A;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "default"

if "require_approval" not in st.session_state:
    st.session_state.require_approval = True

if "pending_request" not in st.session_state:
    st.session_state.pending_request = None

if "active_page" not in st.session_state:
    st.session_state.active_page = "Workspace"

if "notice" not in st.session_state:
    st.session_state.notice = None


# ============================================================
# HELPERS
# ============================================================

def get_thread_state():

    config = get_config(
        st.session_state.thread_id,
        st.session_state.require_approval
    )

    return nexus_graph.get_state(config).values


def load_pending_request():

    config = get_config(
        st.session_state.thread_id,
        st.session_state.require_approval
    )

    return get_pending_interrupt(config)


def get_message_text(message):

    content = message.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))

            elif isinstance(item, str):
                parts.append(item)

        return "\n".join(parts)

    return str(content)


def get_chat_messages():

    try:

        state = get_thread_state()

        return state.get("messages", [])

    except Exception:
        return []


def notify(message):

    st.session_state.notice = message


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <div class="nexus-logo">✦ NEXUS<span> AI</span></div>
    <div class="nexus-subtitle">Research Intelligence System</div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Workspace")

    pages = [
        "Workspace",
        "Knowledge Base",
        "Execution Monitor",
        "Reports"
    ]

    for page in pages:

        if st.button(
            page,
            key=f"nav_{page}",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.active_page == page
                else "secondary"
            )
        ):

            st.session_state.active_page = page
            st.rerun()

    st.markdown("---")

    st.markdown("### Conversation")

    st.caption(
        f"Current thread: `{st.session_state.thread_id}`"
    )

    if st.button(
        "＋ New Conversation",
        use_container_width=True
    ):

        st.session_state.thread_id = create_thread_id()
        st.session_state.pending_request = None

        st.rerun()

    thread_to_open = st.text_input(
        "Open existing thread",
        placeholder="Enter thread ID"
    )

    if st.button(
        "Switch Thread",
        use_container_width=True
    ):

        if thread_to_open.strip():

            st.session_state.thread_id = thread_to_open.strip()

            st.session_state.pending_request = None

            st.rerun()

    st.markdown("---")

    st.markdown("### Settings")

    st.session_state.require_approval = st.toggle(
        "Human approval",
        value=st.session_state.require_approval,
        help="Require approval before expensive execution routes."
    )

    st.markdown("---")

    st.markdown("""
    <div style="color:#777B8F;font-size:12px;">
        Powered by LangGraph · Gemini · ChromaDB
        <br><br>
        Nexus AI v1.0
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# GLOBAL NOTIFICATIONS
# ============================================================

if st.session_state.notice:

    st.success(st.session_state.notice)

    st.session_state.notice = None


# ============================================================
# PAGE 1: WORKSPACE
# ============================================================

if st.session_state.active_page == "Workspace":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">✦ Intelligent Research Workspace</div>
        <div class="hero-title">
            Think deeper.<br>
            Research smarter.
        </div>
        <div class="hero-description">
            Your multi-agent AI research and intelligence system.
            Give Nexus an objective and let your agents handle the rest.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Metrics

    try:
        sources = list_sources()
    except Exception:
        sources = []

    thread_state = get_thread_state()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Knowledge Documents</div>
            <div class="metric-value">{len(sources)}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Current Thread</div>
            <div class="metric-value" style="font-size:19px;">
                {st.session_state.thread_id}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        approval_text = (
            "Enabled"
            if st.session_state.require_approval
            else "Disabled"
        )

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Human Approval</div>
            <div class="metric-value" style="font-size:21px;">
                {approval_text}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Chat section

    st.markdown(
        '<div class="section-label">AI Conversation</div>',
        unsafe_allow_html=True
    )

    # Display conversation from persistent graph state.

    messages = get_chat_messages()

    if not messages:

        st.markdown("""
        <div class="info-card" style="text-align:center;padding:35px;">
            <div style="font-size:35px;">✦</div>
            <h3>Welcome to Nexus AI</h3>
            <p style="color:#9295A8;">
                Start by giving Nexus a research objective,
                asking a question, or exploring your documents.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:

        for message in messages:

            if isinstance(message, HumanMessage):

                with st.chat_message("user"):

                    st.markdown(
                        get_message_text(message)
                    )

            elif isinstance(message, AIMessage):

                with st.chat_message("assistant", avatar="✦"):

                    st.markdown(
                        get_message_text(message)
                    )

    # Input box

    pending_request = load_pending_request()

    if pending_request is None:

        objective = st.chat_input(
            "Give Nexus an objective...",
            key="objective_input"
        )

        if objective:

            try:

                with st.spinner(
                    "Nexus is analyzing your objective..."
                ):

                    response = start_nexus(
                        objective=objective,
                        thread_id=st.session_state.thread_id,
                        require_approval=st.session_state.require_approval
                    )

                if response["status"] == "pending":

                    st.session_state.pending_request = (
                        response["request"]
                    )

                else:

                    notify("Nexus completed the objective.")

                st.rerun()

            except Exception as error:

                st.error(f"Execution failed: {error}")

    else:

        st.warning(
            "An execution is awaiting your decision. "
            "Approve, reject or revise the plan below."
        )

    # Human approval section

    if pending_request:

        st.markdown(
            '<div class="section-label">Human-in-the-Loop Approval</div>',
            unsafe_allow_html=True
        )

        with st.container(border=True):

            st.markdown("### Execution Plan Review")

            st.markdown(
                f"**Objective:** {pending_request.get('objective_summary', '')}"
            )

            st.markdown(
                f"**Selected route:** `{pending_request.get('route', '')}`"
            )

            st.markdown(
                f"**Supervisor reasoning:** {pending_request.get('reasoning', '')}"
            )

            st.markdown("#### Proposed steps")

            for index, step in enumerate(
                pending_request.get("plan", []),
                start=1
            ):

                st.markdown(f"**{index}.** {step}")

            st.markdown("---")

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "✓ Approve Plan",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Executing approved workflow..."
                        ):

                            response = resume_nexus(
                                thread_id=st.session_state.thread_id,
                                decision={"action": "approve"},
                                require_approval=st.session_state.require_approval
                            )

                        if response["status"] == "pending":

                            st.session_state.pending_request = (
                                response["request"]
                            )

                        else:

                            st.session_state.pending_request = None

                            notify("Execution completed successfully.")

                        st.rerun()

                    except Exception as error:

                        st.error(f"Resume failed: {error}")

            with col2:

                if st.button(
                    "✕ Reject Plan",
                    use_container_width=True
                ):

                    try:

                        response = resume_nexus(
                            thread_id=st.session_state.thread_id,
                            decision={"action": "reject"},
                            require_approval=st.session_state.require_approval
                        )

                        st.session_state.pending_request = None

                        notify("Execution cancelled.")

                        st.rerun()

                    except Exception as error:

                        st.error(f"Rejection failed: {error}")

            feedback = st.text_area(
                "Request plan changes",
                placeholder="Tell Nexus what you want changed...",
                key="revision_feedback"
            )

            if st.button(
                "↻ Revise Plan",
                use_container_width=True
            ):

                if not feedback.strip():

                    st.warning("Please describe the changes.")

                else:

                    try:

                        with st.spinner("Revising the execution plan..."):

                            response = resume_nexus(
                                thread_id=st.session_state.thread_id,
                                decision={
                                    "action": "revise",
                                    "feedback": feedback
                                },
                                require_approval=st.session_state.require_approval
                            )

                        if response["status"] == "pending":

                            st.session_state.pending_request = (
                                response["request"]
                            )

                        else:

                            st.session_state.pending_request = None

                            notify("Execution completed.")

                        st.rerun()

                    except Exception as error:

                        st.error(f"Revision failed: {error}")


# ============================================================
# PAGE 2: KNOWLEDGE BASE
# ============================================================

elif st.session_state.active_page == "Knowledge Base":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">Knowledge Management</div>
        <div class="hero-title">Your AI knowledge base.</div>
        <div class="hero-description">
            Upload documents and let Nexus learn from your
            private knowledge collection using RAG.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Upload documents")

    uploaded_files = st.file_uploader(
        "Upload PDF, TXT or Markdown files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )

    if st.button(
        "Upload & Index Documents",
        type="primary",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Please select documents first.")

        else:

            upload_dir = Path("documents/uploads")

            upload_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            total_chunks = 0

            progress = st.progress(0)

            for index, uploaded_file in enumerate(
                uploaded_files,
                start=1
            ):

                file_path = upload_dir / uploaded_file.name

                file_path.write_bytes(
                    uploaded_file.getvalue()
                )

                try:

                    chunks = ingest_path(str(file_path))

                    total_chunks += chunks

                except Exception as error:

                    st.error(
                        f"Failed to index {uploaded_file.name}: {error}"
                    )

                progress.progress(
                    index / len(uploaded_files)
                )

            st.success(
                f"Document processing finished. "
                f"{total_chunks} chunks indexed."
            )

            st.rerun()

    st.markdown("---")

    st.markdown("### Indexed documents")

    try:

        sources = list_sources()

        if sources:

            for source in sources:

                st.markdown(
                    f"""
                    <div class="info-card" style="margin-bottom:10px;">
                        📄 &nbsp; {source}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:

            st.info("No documents have been indexed yet.")

    except Exception as error:

        st.error(f"Could not load knowledge base: {error}")


# ============================================================
# PAGE 3: EXECUTION MONITOR
# ============================================================

elif st.session_state.active_page == "Execution Monitor":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">System Intelligence</div>
        <div class="hero-title">Execution monitor.</div>
        <div class="hero-description">
            Inspect the latest LangGraph execution,
            selected route and agent activity.
        </div>
    </div>
    """, unsafe_allow_html=True)

    state = get_thread_state()

    if not state:

        st.info("No execution history available.")

    else:

        st.markdown("### Execution details")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                f"""
                <div class="info-card">
                    <div class="metric-label">Selected Route</div>
                    <div class="metric-value">
                        {state.get('route', 'Not selected')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                f"""
                <div class="info-card">
                    <div class="metric-label">Approval Status</div>
                    <div class="metric-value" style="font-size:20px;">
                        {state.get('approval_status', 'N/A')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("### Supervisor execution plan")

        for index, step in enumerate(
            state.get("plan", []),
            start=1
        ):

            st.markdown(f"**{index}.** {step}")

        st.markdown("---")

        st.markdown("### Agent execution history")

        for event in state.get("execution_log", []):

            st.markdown(
                f"""
                <div class="info-card" style="margin-bottom:8px;">
                    <span style="color:#A78BFA;">●</span>
                    &nbsp; {event}
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("---")

        agent_outputs = {
            "Research Agent": state.get("research_result", ""),
            "Knowledge Agent": state.get("knowledge_result", ""),
            "Analysis Agent": state.get("analysis_result", ""),
            "Fact Checker": state.get("fact_check_result", "")
        }

        st.markdown("### Agent outputs")

        for agent_name, output in agent_outputs.items():

            if output:

                with st.expander(agent_name):

                    st.markdown(output)


# ============================================================
# PAGE 4: REPORTS
# ============================================================

elif st.session_state.active_page == "Reports":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">Research Deliverables</div>
        <div class="hero-title">Your reports.</div>
        <div class="hero-description">
            Access the final research report generated by Nexus AI.
        </div>
    </div>
    """, unsafe_allow_html=True)

    state = get_thread_state()

    report = state.get("result", "") if state else ""

    if report:

        st.markdown("### Final research report")

        st.download_button(
            label="⬇ Download Markdown Report",
            data=report,
            file_name=f"nexus_report_{st.session_state.thread_id}.md",
            mime="text/markdown",
            use_container_width=True
        )

        st.markdown("---")

        st.markdown(report)

    else:

        st.info(
            "No final report is available for this conversation yet. "
            "Complete a research objective to generate one."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#666B7E;font-size:12px;padding:10px;">
        ✦ NEXUS AI · Multi-Agent Research & Intelligence System
        <br>
        Built with LangGraph, Gemini, Tavily and ChromaDB
    </div>
    """,
    unsafe_allow_html=True
)
