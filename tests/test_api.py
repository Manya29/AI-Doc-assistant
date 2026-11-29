from fastapi.testclient import TestClient

from docai.api import app, get_assistant
from docai.assistant import Answer, Source


class StubAssistant:
    def ask(self, question):
        return Answer(question, "Triveni [1]", refused=False,
                      sources=[Source("book.pdf", 9, 0.81, "Kashi Yatre by Triveni")], latency_ms=42)


app.dependency_overrides[get_assistant] = StubAssistant
client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_ask_returns_answer_with_citations():
    body = client.post("/ask", json={"question": "Who wrote Kashi Yatre?"}).json()
    assert body["answer"] == "Triveni [1]"
    assert body["sources"][0] == {"source": "book.pdf", "page": 9, "section": "", "score": 0.81,
                                  "snippet": "Kashi Yatre by Triveni"}


def test_empty_question_is_rejected():
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_chat_page_is_served():
    res = client.get("/")
    assert res.status_code == 200 and "doc-ai" in res.text
