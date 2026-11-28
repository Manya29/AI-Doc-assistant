# doc-ai: local PDF question answering with citations

A retrieval-augmented generation (RAG) assistant that answers questions about your PDFs.
Every answer cites the page it came from, and when the documents don't contain the answer it says
**"I don't know"** instead of guessing. Everything runs locally on [Ollama](https://ollama.com),
so no document text leaves the machine and there is no API cost.

```
PDFs ──► clean text ──► chunk (1000 chars, 200 overlap) ──► embed (nomic-embed-text) ──► Chroma (on disk)
                                                                                         │
question ──► embed ──► top-4 similar chunks ──► best score < 0.5? ──yes──► "I don't know" (no LLM call)
                                                      │ no
                                                      ▼
                                      qwen2.5:3b with numbered context ──► answer with [1] [2] citations
```

## Features
- **Ingest once, ask many times**: the vector index is saved to `chroma_db/`, so questions take seconds.
- **Page-level citations**: each chunk keeps its file name and page number.
- **Refusal guard**: weak matches are refused before the LLM is called, and the prompt tells the
  LLM to refuse when the context lacks the answer.
- **Text cleanup**: strips print-layout footers (e.g. `Unit 1.indd 3 28-Jan-26 5:25 PM`) that
  otherwise pollute every chunk.
- **Three ways to use it**: command line, REST API (FastAPI) and a browser chat page.
- **Evaluation**: 21 questions with known answers (17 answerable, 4 not) measure retrieval and answers.
- **Unit tests**: run without Ollama, using a fake store and LLM.

## Setup (Windows PowerShell)
1. Install [Ollama](https://ollama.com) and pull the models:
   ```powershell
   ollama pull nomic-embed-text
   ollama pull qwen2.5:3b
   ```
2. Create the environment and install packages:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Put your PDFs in `data/docs/` (PDFs are git-ignored). Optionally copy `.env.example` to `.env`.

## Usage
```powershell
python -m docai.ingest                                   # build the index (re-run when docs change)
python -m docai.ask "Who wrote Kashi Yatre?"             # one question
python -m docai.ask --retrieve-only "Who wrote Kashi Yatre?"   # see which chunks were found
uvicorn docai.api:app --reload                           # chat page at http://127.0.0.1:8000, API docs at /docs
python -m eval.run_eval                                  # full evaluation
pytest                                                   # unit tests
```

API example:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body '{"question": "Who wrote Kashi Yatre?"}'
```

## Evaluation results
Test document: a 32-page English textbook chapter. Questions are in `eval/questions.json`.

Final settings: chunk size 1000, overlap 200, top-4 retrieval, refusal cutoff 0.5,
qwen2.5:3b on CPU (laptop, no GPU).

| Metric | Result |
|---|---|
| Retrieval hit rate (right page in top 4) | **94%** (16/17) |
| MRR (how high the right page ranks) | 0.71 |
| Answer accuracy | **65%** (11/17) |
| Correct "I don't know" on unanswerable questions | **100%** (4/4) |
| Answerable questions wrongly refused | 5 |
| Median time per answer | ~28 s |

**What the numbers say:** retrieval is good; the weak point is the 3B model, which often answers
"I don't know" even when the right page is ranked first. It never invented an answer to an
unanswerable question. A larger model (e.g. 7B, which needs more RAM than this laptop has free)
is the next thing to test.

### Experiments
| Change | Retrieval hit rate | MRR | Answer accuracy | Notes |
|---|---|---|---|---|
| First version (strict prompt, footer noise in text) | 82% | 0.59 | 59% | 7 wrongful refusals |
| Rewrote prompt: look for the answer first, refuse last | — | — | better on 2 of 6 refused | refusals still correct |
| Removed `.indd` print footers from every page | same | same | — | cleaner context |
| nomic `search_query:`/`search_document:` prefixes | 82% | 0.66 (from 0.61) | — | off-topic scores rose above the 0.5 cutoff, so **kept off** |
| Chunk size 500 / 300 instead of 1000 | 82% / 82% | 0.58 / 0.57 | — | no gain, **kept 1000** |
| Fixed answer key (answers also appear on exercise pages) | 94% | 0.71 | 65% | final |

Lesson: two of the biggest "improvements" came from checking the evaluation itself, not from
changing the model.

## Project layout
```
docai/
  config.py     settings (overridable via .env)
  store.py      Ollama embeddings/LLM and the Chroma store
  ingest.py     load PDFs, clean, chunk, embed, save
  assistant.py  retrieve, refusal guard, prompt, answer with sources
  ask.py        command line
  api.py        FastAPI: POST /ask, GET /health, chat page at /
  static/index.html
eval/           question set and evaluation runner
tests/          unit tests (no Ollama needed)
experiments/    my first scripts: Ollama test, PDF summary, single-file RAG
```

## Limitations and next steps
- A 3B model is fast on a laptop but sometimes misses details a larger model would catch.
- The model sometimes cites the wrong passage number (e.g. "[1]" when the fact is in [3]); the
  page list returned with every answer is always correct. Citation accuracy is not yet measured.
- Broad questions ("What is this document about?") retrieve only 4 chunks, so they get partial answers.
- Next: add documents from my own field (Kubernetes, Helm, Azure), try `search_query:` /
  `search_document:` prefixes for nomic-embed-text, add Docker and deploy.
