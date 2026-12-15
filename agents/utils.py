
from langchain_core.messages import HumanMessage


def response_to_text(response) -> str:
    """Convert a LangChain response into plain text."""

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

            elif isinstance(block, str):
                text_parts.append(block)

        return "\n".join(text_parts)

    return str(content)


def format_search_results(search_response) -> list:
    """Extract Tavily results safely."""

    if isinstance(search_response, dict):
        return search_response.get("results", [])

    return []


def format_evidence(results: list) -> str:
    """Format search results for the LLM."""

    formatted = []

    for index, item in enumerate(results, start=1):
        formatted.append(
            f"""
SOURCE {index}
Title: {item.get("title", "Untitled")}
URL: {item.get("url", "No URL")}
Content: {item.get("content", "No content available")}
"""
        )

    return "\n".join(formatted)


def format_history(state, max_messages: int = 6) -> str:
    """Format recent conversation turns, excluding current request."""

    history = state.get("messages", [])[:-1][-max_messages:]

    if not history:
        return "No previous conversation."

    lines = []

    for message in history:
        role = "User" if isinstance(message, HumanMessage) else "Nexus"

        content = getattr(message, "content", str(message))

        if not isinstance(content, str):
            content = str(content)

        lines.append(f"{role}: {content[:1500]}")

    return "\n\n".join(lines)
