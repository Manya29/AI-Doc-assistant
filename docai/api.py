"""HTTP API + chat page.

    uvicorn docai.api:app --reload
    open http://127.0.0.1:8000
"""

from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from docai.assistant import DocAssistant
from docai.config import settings

app = FastAPI(title="doc-ai", description="Ask questions about your documents, with citations.")
STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class SourceOut(BaseModel):
    source: str
    page: int
    section: str = ""
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[SourceOut]
    latency_ms: int


@lru_cache
def get_assistant() -> DocAssistant:
    return DocAssistant()


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": settings.llm_model, "embeddings": settings.embed_model}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, assistant: DocAssistant = Depends(get_assistant)) -> AskResponse:
    result = assistant.ask(req.question.strip())
    return AskResponse(
        answer=result.answer,
        refused=result.refused,
        latency_ms=result.latency_ms,
        sources=[SourceOut(source=s.source, page=s.page, section=s.section, score=s.score, snippet=s.text[:300])
                 for s in result.sources],
    )
