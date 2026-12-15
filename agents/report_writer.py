
from langchain_core.messages import AIMessage

from config.llm import llm
from graph.state import NexusState
from agents.utils import response_to_text


def report_writer_agent(state: NexusState):

    print("\n[REPORT WRITER] Preparing final report...")

    research_data = state.get("research_result", "")
    analysis_data = state.get("analysis_result", "")
    fact_check_data = state.get("fact_check_result", "")
    knowledge_data = state.get("knowledge_result", "")

    prompt = f"""
You are the Report Writer Agent of Nexus AI.

Create a complete, professional report based on the
available information below.

USER OBJECTIVE:
{state.get("objective", "")}

OBJECTIVE SUMMARY:
{state.get("objective_summary", "")}

EXECUTION PLAN:
{state.get("plan", "")}

RESEARCH FINDINGS (web):
{research_data or "No separate research report is available."}

DOCUMENT FINDINGS:
{knowledge_data or "No document findings are available."}

ANALYSIS:
{analysis_data or "No separate analysis is available."}

FACT-CHECKING RESULTS:
{fact_check_data or "No separate fact-checking results are available."}

REPORT STRUCTURE:

# Title

## 1. Executive Summary
## 2. Introduction
## 3. Research Findings
## 4. Detailed Analysis
## 5. Fact-Checking and Evidence Review
## 6. Limitations and Evidence Gaps
## 7. Key Insights and Recommendations
## 8. Conclusion
## 9. References

IMPORTANT RULES:

- Combine available agent outputs into one coherent report.
- Avoid unnecessary repetition.
- Preserve important source URLs.
- Preserve document citations such as [file, p.N].
- Keep web sources and document sources distinguished.
- Preserve the fact-checker's verdicts accurately.
- Do not invent facts, statistics, or references.
- Do not claim a fact was verified if it was not.
- Clearly disclose if research or fact-checking was not performed.
- Distinguish evidence-based conclusions from suggestions.
- Use professional Markdown formatting.

Return only the final report.
"""

    final_report = response_to_text(
        llm.invoke(prompt)
    )

    print("[REPORT WRITER] Final report generated.")

    return {
        "result": final_report,
        "messages": [AIMessage(content=final_report)],
        "execution_log": [
            "Report Writer Agent completed",
            "Research, analysis, and fact-checking outputs consolidated"
        ]
    }
