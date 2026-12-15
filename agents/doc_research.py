
from config.llm import llm
from graph.state import NexusState
from agents.utils import response_to_text

from rag import retrieve, format_chunks


def doc_research_agent(state: NexusState):

    print("\n[DOC RESEARCH] Retrieving from indexed documents...")

    objective = state.get("objective", "")
    chunks = retrieve(objective, k=8)

    if not chunks:

        return {
            "knowledge_result": (
                "No relevant passages were found in the indexed documents."
            ),
            "execution_log": [
                "Document Research: no relevant passages found"
            ]
        }

    context = format_chunks(chunks)

    prompt = f"""
You are the Document Research Agent of Nexus AI.

USER OBJECTIVE:
{objective}

SUPERVISOR PLAN:
{state.get('plan', 'No supervisor plan provided.')}

DOCUMENT PASSAGES:
{context}

YOUR TASK:

1. Extract everything relevant to the objective.
2. Organize findings into clear sections.
3. Cite every claim as [filename, p.N].
4. Use ONLY the supplied passages.
5. Note gaps and missing information.
6. Do not invent facts, page numbers, or quotations.

Write the findings in Markdown.
"""

    findings = response_to_text(llm.invoke(prompt))

    print(f"[DOC RESEARCH] Used {len(chunks)} passages.")

    return {
        "knowledge_result": findings,
        "execution_log": [
            "Document Research completed from indexed documents",
            f"Retrieved {len(chunks)} passages"
        ]
    }
