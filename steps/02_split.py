"""Step 2: split the documents into chunks.

Two LangChain text splitters, one after the other (the same idea as paper-rag's loader.py):
1. MarkdownHeaderTextSplitter: one piece per "## Section", heading saved in metadata.
2. RecursiveCharacterTextSplitter: cut pieces longer than 800 characters, with
   150 characters of overlap, trying to cut at paragraphs, then lines, then words.

Run:  python steps/02_split.py
"""

import importlib

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

# File names starting with a digit can't be imported with "import", so we use importlib
load_documents = importlib.import_module("01_load").load_documents

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# 1. Split at headings. The heading text goes into metadata under the name we choose.
by_heading = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")],
    strip_headers=False,   # keep "## Monitoring" in the text: it helps the search find it
)

# 2. Cut long sections into smaller, overlapping pieces.
by_size = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def split_documents(docs: list[Document]) -> list[Document]:
    chunks = []
    for doc in docs:
        sections = by_heading.split_text(doc.page_content)   # -> Documents, one per section
        for section in sections:
            section.metadata["source"] = doc.metadata["source"]  # keep where it came from
        chunks += by_size.split_documents(sections)           # metadata is copied to each piece
    # A unique id for every chunk, like "asthma.md::3" (used later to avoid duplicates)
    for i, chunk in enumerate(chunks):
        chunk.id = f"{chunk.metadata['source']}::{i}"
    return chunks


if __name__ == "__main__":
    chunks = split_documents(load_documents())
    print(f"{len(chunks)} chunks\n")
    for c in chunks[:6]:
        print(f"{c.id:<28} section={c.metadata.get('section', '-')!r:<34} {len(c.page_content)} chars")
    print("...\n\nOne chunk, up close:")
    example = next(c for c in chunks if c.metadata.get("section") == "Monitoring")
    print("  metadata:", example.metadata)
    print("  text:\n" + example.page_content)
