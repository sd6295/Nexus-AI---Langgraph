
from langchain_core.messages import AIMessage

from config.llm import llm
from graph.state import NexusState

from agents.utils import response_to_text, format_history


def general_agent(state: NexusState):

    print("\n[GENERAL AGENT] Preparing response...")

    prompt = f"""
You are the General Assistant of Nexus AI.

Answer the user's question clearly and accurately.

CONVERSATION HISTORY:
{format_history(state)}

USER QUESTION:
{state.get('objective', '')}

RULES:

- Provide a clear and useful answer.
- Use conversation history when relevant.
- Do not claim to have performed web research.
- Do not claim to have performed fact-checking.
- If the question requires current information, explain that
  live research was not performed in this route.
"""

    answer = response_to_text(llm.invoke(prompt))

    return {
        "result": answer,
        "messages": [AIMessage(content=answer)],
        "execution_log": [
            "General Agent completed"
        ]
    }
