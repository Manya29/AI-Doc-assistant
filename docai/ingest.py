"""Build the vector index: load PDFs -> clean -> chunk -> embed -> save to Chroma on disk.

Run once (and again whenever documents or chunk settings change):
    python -m docai.ingest
    python -m docai.ingest --chunk-size 500 --chunk-overlap 100
"""

import argparse
import re
import shutil
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from docai.config import settings
from docai.store import open_store

# Print-layout footers such as "Unit 1.indd   3 28-Jan-26   5:25:02 PM" add noise to every page.
_INDD_FOOTER = re.compile(
    r"((?:[A-Za-z]+\s+)?[\w-]+\.indd\s+\d+\s*)+"
    r"(\d{1,2}-\w{3}-\d{2}\s+\d{1,2}:\d{2}:\d{2}\s*[AP]M\s*)*"
)
_WHITESPACE = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    text = _INDD_FOOTER.sub(" ", text)
    text = _WHITESPACE.sub(" ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def load_pdfs(docs_dir: str) -> list[Document]:
    """One Document per PDF page, with the file name and 1-based page number in metadata."""
    pages: list[Document] = []
    pdf_paths = sorted(Path(docs_dir).glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {docs_dir}/. Put your documents there first.")
    for path in pdf_paths:
        for number, page in enumerate(PdfReader(path).pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                pages.append(Document(page_content=text, metadata={"source": path.name, "page": number}))
    return pages


def split_pages(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(pages)
    counters: dict[tuple[str, int], int] = {}
    for chunk in chunks:
        key = (chunk.metadata["source"], chunk.metadata["page"])
        counters[key] = counters.get(key, 0) + 1
        chunk.metadata["chunk_id"] = f"{key[0]}:p{key[1]}:c{counters[key]}"
    return chunks


def build_index(chunks: list[Document], chroma_dir: str) -> None:
    """Rebuild from scratch so old chunks never mix with new settings."""
    shutil.rmtree(chroma_dir, ignore_errors=True)
    store = open_store(chroma_dir)
    batch = 64
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        store.add_documents(part, ids=[c.metadata["chunk_id"] for c in part])


def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs into Chroma.")
    parser.add_argument("--docs-dir", default=settings.docs_dir)
    parser.add_argument("--chroma-dir", default=settings.chroma_dir)
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    args = parser.parse_args()

    started = time.perf_counter()
    pages = load_pdfs(args.docs_dir)
    chunks = split_pages(pages, args.chunk_size, args.chunk_overlap)
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks "
          f"(size={args.chunk_size}, overlap={args.chunk_overlap}). Embedding...")
    build_index(chunks, args.chroma_dir)
    print(f"Saved index to {args.chroma_dir}/ in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
