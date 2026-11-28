"""All settings in one place. Override any of them in a .env file (see .env.example)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    docs_dir: str = os.getenv("DOCS_DIR", "data/docs")
    chroma_dir: str = os.getenv("CHROMA_DIR", "chroma_db")
    collection: str = os.getenv("COLLECTION", "doc_ai")

    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    llm_model: str = os.getenv("LLM_MODEL", "qwen2.5:3b")
    # Add the "search_query:" / "search_document:" prefixes nomic-embed-text was trained with.
    # Off by default: in our eval it raised MRR slightly but also raised off-topic scores,
    # which weakens the MIN_SCORE refusal guard. See README "Experiments".
    embed_prefixes: bool = os.getenv("EMBED_PREFIXES", "false").lower() == "true"

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    # If the best chunk's similarity is below this, we refuse without calling the LLM.
    min_score: float = float(os.getenv("MIN_SCORE", "0.5"))


settings = Settings()
