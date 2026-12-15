from langchain_core.messages import AIMessage
from config.llm import llm
from graph.state import NexusState
from agents.utils import response_to_text, format_history

from rag import retrieve, format_chunks


def knowledge_agent(state: NexusState):

    print("\n[KNOWLEDGE AGENT] Searching indexed documents...")

    chunks = retrieve(state.get("objective", ""), k=8)

    if not chunks:

        answer = (
            "I could not find relevant passages in the indexed documents. "
            "Use /sources to see what is indexed, or /ingest <path> "
            "to add documents."
        )

        return {
            "result": answer,
            "messages": [],
            "execution_log": [
                "Knowledge Agent completed: no relevant passages found"
            ]
        }

    context = format_chunks(chunks)

    prompt = f"""
You are the Knowledge Agent of Nexus AI.

Answer the user's question using ONLY the document passages below.

CONVERSATION HISTORY:
{format_history(state)}

USER QUESTION:
{state.get("objective", "")}

DOCUMENT PASSAGES:
{context}

RULES:

- Use only the supplied passages.
- Do not use outside knowledge.
- Cite every claim with its source in the form [filename, p.N].
- If the passages do not contain the answer, say so clearly.
- If the passages conflict or are incomplete, point that out.
- Do not invent facts, page numbers, or quotations.
- Write in clear Markdown.
"""

    answer = response_to_text(llm.invoke(prompt))

    print(f"[KNOWLEDGE AGENT] Used {len(chunks)} passages.")

    from langchain_core.messages import AIMessage

    return {
        "result": answer,
        "messages": [AIMessage(content=answer)],
        "execution_log": [
            "Knowledge Agent answered from indexed documents",
            f"Retrieved {len(chunks)} passages"
        ]
    }
