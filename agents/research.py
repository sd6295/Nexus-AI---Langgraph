
from config.llm import llm, tavily_search
from graph.state import NexusState
from agents.utils import response_to_text, format_search_results, format_evidence


def research_agent(state: NexusState):

    print("\n[RESEARCH AGENT] Starting live web research...")

    search_response = tavily_search.invoke({
        "query": {state.get("objective", "")}
    })

    results = format_search_results(search_response)

    if not results:
        return {
            "research_result": "No relevant web search results were returned.",
            "execution_log": [
                "Research Agent completed: no web results found"
            ]
        }

    evidence = format_evidence(results)

    prompt = f"""
You are the Research Agent of Nexus AI.

USER OBJECTIVE:
{state.get("objective", "")}

SUPERVISOR PLAN:
{state.get("plan", "")}

LIVE SEARCH RESULTS:
{evidence}

YOUR TASK:

1. Research the user's objective using the supplied sources.
2. Organize findings into meaningful sections.
3. Include relevant facts, examples, and applications.
4. Preserve source titles and URLs.
5. Do not invent statistics, facts, or references.
6. Identify conflicting or incomplete information.
7. Distinguish source-reported claims from established facts.

Write a professional research report in Markdown.
"""

    report = response_to_text(llm.invoke(prompt))

    print(f"[RESEARCH AGENT] Processed {len(results)} sources.")

    return {
        "research_result": report,
        "execution_log": [
            "Research Agent completed live web research using Tavily",
            f"Retrieved {len(results)} search results"
        ]
    }
