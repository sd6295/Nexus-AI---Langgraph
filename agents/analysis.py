
from config.llm import llm
from graph.state import NexusState
from agents.utils import response_to_text


def analysis_agent(state: NexusState):

    print("\n[ANALYSIS AGENT] Analyzing information...")

    research_data = state.get("research_result", "")
    knowledge_data = state.get("knowledge_result", "")
    objective = state.get("objective", "")

    sections = []

    if research_data:
        sections.append(f"WEB RESEARCH:\n{research_data}")

    if knowledge_data:
        sections.append(
            f"DOCUMENT FINDINGS:\n{knowledge_data}"
        )

    input_data = (
        "\n\n".join(sections)
        if sections
        else objective
    )

    prompt = f"""
You are the Analysis Agent of Nexus AI.

USER OBJECTIVE:
{objective}

SUPERVISOR PLAN:
{state.get('plan', '')}

AVAILABLE INFORMATION:
{input_data}

YOUR RESPONSIBILITIES:

1. Identify key findings.
2. Extract patterns and trends.
3. Compare relevant technologies or approaches.
4. Explain advantages and disadvantages.
5. Evaluate evidence quality.
6. Identify missing information and limitations.
7. Generate useful insights.
8. Provide a clear conclusion.

RULES:

- Do not invent facts or statistics.
- Distinguish evidence from assumptions.
- Preserve relevant source URLs and document citations.
- When both web and document sources exist, compare them.
- Point out agreements, conflicts, and gaps.
- Mention when evidence is insufficient.
- Do not merely repeat the research report.

OUTPUT FORMAT:

# Analysis Report

## 1. Key Findings
## 2. Patterns and Trends
## 3. Comparative Analysis
## 4. Advantages and Limitations
## 5. Evidence Gaps
## 6. Important Insights
## 7. Conclusion
"""

    analysis = response_to_text(llm.invoke(prompt))

    print("[ANALYSIS AGENT] Analysis completed.")

    return {
        "analysis_result": analysis,
        "execution_log": [
            "Analysis Agent completed",
            "Findings, patterns, comparisons, and insights extracted"
        ]
    }
