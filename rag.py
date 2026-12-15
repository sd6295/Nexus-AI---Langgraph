"""
Nexus AI - RAG module.

Handles document ingestion (PDF, TXT, MD) into a persistent ChromaDB
collection and retrieval of relevant passages.
"""

import os
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
CHROMA_DIR = os.getenv("NEXUS_CHROMA_DIR", "chroma_db")
COLLECTION_NAME = "nexus_knowledge"

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
BATCH_SIZE = 64

_vectorstore = None

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)


# ------------------------------------------------------------
# Vector store (created lazily so importing this file is cheap)
# ------------------------------------------------------------

def get_vectorstore() -> Chroma:
    global _vectorstore

    if _vectorstore is None:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=SecretStr(GOOGLE_API_KEY) if GOOGLE_API_KEY else None,
        )

        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )

    return _vectorstore


# ------------------------------------------------------------
# Loading files
# ------------------------------------------------------------

def load_file(path: Path) -> list[Document]:
    """Load a file into page-level Documents."""

    suffix = path.suffix.lower()
    documents = []

    if suffix == ".pdf":
        reader = PdfReader(str(path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()

            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": path.name, "page": page_number},
                    )
                )

    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()

        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "page": 1},
                )
            )

    return documents


# ------------------------------------------------------------
# Ingestion
# ------------------------------------------------------------

def ingest_file(path: Path) -> int:
    """Index one file. Re-ingesting a file replaces its old chunks."""

    pages = load_file(path)

    if not pages:
        print(
            f"[RAG] No extractable text in {path.name} "
            "(scanned PDFs need OCR). Skipped."
        )
        return 0

    chunks = splitter.split_documents(pages)

    store = get_vectorstore()

    # Remove any previous version of this file
    existing = store.get(where={"source": path.name})
    if existing and existing.get("ids"):
        store.delete(ids=existing["ids"])

    ids = [
        hashlib.sha1(
            f"{path.name}:{index}:{chunk.page_content}".encode("utf-8")
        ).hexdigest()
        for index, chunk in enumerate(chunks)
    ]

    for start in range(0, len(chunks), BATCH_SIZE):
        store.add_documents(
            chunks[start:start + BATCH_SIZE],
            ids=ids[start:start + BATCH_SIZE],
        )

    print(f"[RAG] Indexed {path.name}: {len(chunks)} chunks")
    return len(chunks)


def ingest_path(path_str: str) -> int:
    """Index a single file or every supported file in a folder."""

    path = Path(path_str).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {path.suffix}. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        return ingest_file(path)

    files = sorted(
        item for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        print(f"[RAG] No supported files found in {path}")
        return 0

    total = 0
    for file in files:
        total += ingest_file(file)

    print(f"[RAG] Done. {len(files)} files, {total} chunks.")
    return total


# ------------------------------------------------------------
# Retrieval
# ------------------------------------------------------------

def list_sources() -> list[str]:
    """Names of all indexed documents."""

    data = get_vectorstore().get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    return sorted({m.get("source", "unknown") for m in metadatas if m})


def retrieve(query: str, k: int = 8) -> list[Document]:
    """Return the k most relevant chunks, or [] if nothing is indexed."""

    if not list_sources():
        return []

    return get_vectorstore().similarity_search(query, k=k)


def format_chunks(chunks: list[Document]) -> str:
    """Format retrieved chunks for the LLM, with citation labels."""

    parts = []

    for index, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "?")

        parts.append(
            f"PASSAGE {index} [{source}, p.{page}]\n{chunk.page_content}"
        )

    return "\n\n".join(parts)