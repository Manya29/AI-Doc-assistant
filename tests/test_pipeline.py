"""Fast tests that need no Ollama: fake store and fake LLM stand in for the real ones."""

from langchain_core.documents import Document

from docai.assistant import REFUSAL, DocAssistant, Source, build_prompt
from docai.ingest import clean_text, split_pages
from eval.run_eval import answer_matches, first_hit_rank, summarize


class FakeStore:
    def __init__(self, hits):
        self.hits = hits

    def similarity_search_with_relevance_scores(self, question, k):
        return self.hits[:k]


class FakeLLM:
    def __init__(self, reply="Kashi Yatre [1]"):
        self.reply = reply
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return type("Msg", (), {"content": self.reply})()


def doc(text, page=3, source="book.pdf"):
    return Document(page_content=text, metadata={"source": source, "page": page})


def test_clean_text_removes_print_footer():
    raw = "she would listen. Unit 1.indd   3Unit 1.indd   3 28-Jan-26   5:25:02 PM28-Jan-26   5:25:02 PM"
    assert clean_text(raw) == "she would listen."


def test_split_pages_keeps_page_and_adds_chunk_ids():
    pages = [doc("word " * 400, page=7)]
    chunks = split_pages(pages, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(c.metadata["page"] == 7 for c in chunks)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert ids[0] == "book.pdf:p7:c1" and len(set(ids)) == len(ids)


def test_prompt_numbers_sources_with_pages():
    prompt = build_prompt("Who?", [Source("a.pdf", 2, 0.9, "alpha"), Source("b.pdf", 5, 0.8, "beta")])
    assert "[1] (a.pdf, page 2)\nalpha" in prompt
    assert "[2] (b.pdf, page 5)\nbeta" in prompt
    assert REFUSAL in prompt


def test_low_score_refuses_without_calling_llm():
    llm = FakeLLM()
    assistant = DocAssistant(store=FakeStore([(doc("unrelated"), 0.2)]), llm=llm, min_score=0.5)
    result = assistant.ask("What is the capital of France?")
    assert result.refused and result.answer == REFUSAL
    assert llm.prompts == []


def test_good_match_calls_llm_and_returns_sources():
    llm = FakeLLM("The novel is Kashi Yatre [1].")
    store = FakeStore([(doc("Kashi Yatre was a serial", page=3), 0.8), (doc("other", page=9), 0.6)])
    result = DocAssistant(store=store, llm=llm, top_k=2, min_score=0.5).ask("Which novel?")
    assert not result.refused
    assert [s.page for s in result.sources] == [3, 9]
    assert "Kashi Yatre was a serial" in llm.prompts[0]


def test_llm_saying_i_dont_know_counts_as_refusal():
    store = FakeStore([(doc("some text"), 0.9)])
    result = DocAssistant(store=store, llm=FakeLLM(REFUSAL), min_score=0.5).ask("Price?")
    assert result.refused


def test_prefixed_embeddings_add_nomic_task_prefixes():
    from docai.store import PrefixedEmbeddings

    class Echo:
        def embed_documents(self, texts):
            self.docs = texts
            return [[0.0]] * len(texts)

        def embed_query(self, text):
            self.query = text
            return [0.0]

    inner = Echo()
    emb = PrefixedEmbeddings(inner)
    emb.embed_documents(["page text"])
    emb.embed_query("who?")
    assert inner.docs == ["search_document: page text"]
    assert inner.query == "search_query: who?"


def test_markdown_is_cleaned_and_split_into_sections(tmp_path):
    from docai.ingest import load_documents

    (tmp_path / "pods.md").write_text(
        "---\ntitle: Pods\n---\n<!-- overview -->\n"
        'A {{< glossary_tooltip text="Pod" term_id="pod" >}} runs [containers](/docs/c/).\n\n'
        "## Restart policy {#restart}\n\n```shell\n# not a heading\n```\n",
        encoding="utf-8",
    )
    docs = load_documents(str(tmp_path))
    assert [d.metadata["section"] for d in docs] == ["Introduction", "Restart policy"]
    assert docs[0].page_content == "A Pod runs containers."
    assert "# not a heading" in docs[1].page_content


def test_eval_matches_expected_file_names():
    from eval.run_eval import first_source_rank

    assert first_source_rank(["a.md", "b.md"], ["b.md"]) == 2
    assert first_source_rank(["a.md"], ["b.md"]) is None


def test_eval_scoring_helpers():
    assert first_hit_rank([9, 3, 5], [3]) == 2
    assert first_hit_rank([9, 4], [3]) is None
    assert answer_matches("It was written by Triveni [1].", ["triveni"])
    rows = [
        {"answerable": True, "hit_rank": 1, "correct": True, "refused": False, "latency_ms": 1000},
        {"answerable": True, "hit_rank": None, "correct": False, "refused": True, "latency_ms": 1000},
        {"answerable": False, "hit_rank": None, "correct": None, "refused": True, "latency_ms": 0},
    ]
    s = summarize(rows, retrieval_only=False)
    assert s["retrieval_hit_rate"] == 0.5 and s["mrr"] == 0.5
    assert s["answer_accuracy"] == 0.5 and s["refusal_accuracy"] == 1.0 and s["false_refusals"] == 1
