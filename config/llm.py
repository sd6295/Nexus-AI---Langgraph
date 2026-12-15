
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from config.settings import GOOGLE_API_KEY, MODEL_NAME


llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    google_api_key=GOOGLE_API_KEY
)

tavily_search = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)
