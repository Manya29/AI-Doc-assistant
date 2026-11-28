"""The RAG pipeline: retrieve relevant chunks, refuse if nothing is relevant, otherwise ask the LLM."""

import time
from dataclasses import asdict, dataclass, field

from docai.config import settings

REFUSAL = "I don't know based on the provided documents."


@dataclass
class Source:
    source: str
    page: int
    score: float
    text: str
    section: str = ""

    @property
    def location(self) -> str:
        return f'section "{self.section}"' if self.section else f"page {self.page}"


@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    sources: list[Source] = field(default_factory=list)
    latency_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def build_prompt(question: str, sources: list[Source]) -> str:
    context = "\n\n".join(
        f"[{i}] ({s.source}, {s.location})\n{s.text}" for i, s in enumerate(sources, start=1)
    )
    # Small models refuse too often when the refusal rule comes first, so the prompt asks them
    # to look for the answer before it allows "I don't know".
    return f"""Answer the question using the numbered passages below.

Passages:
{context}

Question: {question}

Instructions:
1. Look through every passage. The answer is often stated in a single sentence.
2. If you find it, answer in one or two sentences and cite the passage number, like [1].
3. Use only the passages, not outside knowledge.
4. Only if no passage contains the answer, reply with exactly: {REFUSAL}

Answer:"""


class DocAssistant:
    def __init__(self, store=None, llm=None, top_k: int | None = None, min_score: float | None = None):
        if store is None or llm is None:
            from docai.store import get_llm, open_store  # imported late so tests need no Ollama

            store = store or open_store()
            llm = llm or get_llm()
        self.store = store
        self.llm = llm
        self.top_k = top_k or settings.top_k
        self.min_score = settings.min_score if min_score is None else min_score

    def retrieve(self, question: str) -> list[Source]:
        hits = self.store.similarity_search_with_relevance_scores(question, k=self.top_k)
        return [
            Source(source=d.metadata.get("source", "?"), page=int(d.metadata.get("page", 0)),
                   score=round(float(score), 3), text=d.page_content, section=d.metadata.get("section", ""))
            for d, score in hits
        ]

    def ask(self, question: str) -> Answer:
        started = time.perf_counter()
        sources = self.retrieve(question)

        # Guard: if even the best chunk is a weak match, don't let the LLM guess.
        if not sources or sources[0].score < self.min_score:
            return Answer(question, REFUSAL, refused=True, sources=sources,
                          latency_ms=int((time.perf_counter() - started) * 1000))

        reply = self.llm.invoke(build_prompt(question, sources))
        text = getattr(reply, "content", str(reply)).strip()
        refused = "i don't know" in text.lower() or "i do not know" in text.lower()
        return Answer(question, text, refused=refused, sources=sources,
                      latency_ms=int((time.perf_counter() - started) * 1000))
