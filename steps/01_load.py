"""Step 1: load the documents as LangChain Document objects.

Every part of LangChain passes Documents to the next part. A Document is just:
    Document(page_content="the text", metadata={"source": "asthma.md"})

LangChain used to read files with "document loaders" from the langchain-community
package. That package was retired in 2026, and LangChain now recommends writing small
loaders in your own code. So we read the files ourselves (like paper-rag's loader.py)
and only use LangChain's Document class, which lives in the maintained langchain-core.

Run:  python steps/01_load.py
"""

from pathlib import Path

from langchain_core.documents import Document

# The project folder = one level up from this file (steps/01_load.py). Using it means the
# script finds data/ wherever you run it from.
PROJECT = Path(__file__).resolve().parent.parent


def load_documents(folder: Path = PROJECT / "data") -> list[Document]:
    """One Document per .md file, with the file name as its source."""
    docs = []
    for path in sorted(folder.glob("*.md")):
        docs.append(Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name},   # anything you like goes in metadata
        ))
    return docs


if __name__ == "__main__":   # only runs when you start this file directly
    docs = load_documents()
    print(f"Loaded {len(docs)} documents\n")
    for doc in docs:
        print(f"- {doc.metadata['source']}: {len(doc.page_content)} characters")

    first = docs[0]
    print("\nOne Document, up close:")
    print("  type:        ", type(first).__name__)
    print("  metadata:    ", first.metadata)
    print("  page_content:", repr(first.page_content[:100]), "...")
