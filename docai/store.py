"""Connections to Ollama (embeddings + chat model) and the Chroma vector store."""

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings

from docai.config import settings


class PrefixedEmbeddings(Embeddings):
    """nomic-embed-text was trained with task prefixes; adding them improves retrieval.

    Documents are embedded as "search_document: ..." and questions as "search_query: ...".
    """

    def __init__(self, inner: Embeddings):
        self.inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(f"search_query: {text}")


def get_embeddings() -> Embeddings:
    base = OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_url)
    return PrefixedEmbeddings(base) if settings.embed_prefixes else base


def get_llm() -> ChatOllama:
    return ChatOllama(model=settings.llm_model, base_url=settings.ollama_url, temperature=0)


def open_store(chroma_dir: str | None = None) -> Chroma:
    # Cosine space makes relevance scores easy to read: 1.0 = same meaning, 0 = unrelated.
    return Chroma(
        collection_name=settings.collection,
        embedding_function=get_embeddings(),
        persist_directory=chroma_dir or settings.chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )
