import os
from dotenv import load_dotenv
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "models/gemini-embedding-001"
)

MEMORY_DB_PATH = os.getenv(
    "NEXUS_MEMORY_DB",
    "nexus_memory.db"
)

CHROMA_DIR = os.getenv(
    "NEXUS_CHROMA_DIR",
    "chroma_db"
)

REQUIRE_APPROVAL = (
    os.getenv("REQUIRE_APPROVAL", "true").lower()
    != "false"
)
