"""Step 3: embed the chunks and store them in Chroma.

Two separate, swappable LangChain parts:
- HuggingFaceEmbeddings: text -> 384 numbers (the same all-MiniLM-L6-v2 model as paper-rag)
- Chroma: stores the chunks with their numbers, and finds the closest ones

Run:  python steps/03_store.py      (the first run downloads the model, about 90 MB)
"""

import importlib

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load = importlib.import_module("01_load")
split = importlib.import_module("02_split")

DB_DIR = str(load.PROJECT / "chroma_db")   # the database folder (in .gitignore)
COLLECTION = "medical"

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def get_store() -> Chroma:
    """Open the vector store (created if it doesn't exist yet)."""
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,        # Chroma calls this to embed chunks and questions
        persist_directory=DB_DIR,             # saved on disk, so it survives restarts
        collection_metadata={"hnsw:space": "cosine"},  # cosine similarity, like paper-rag
    )


def build_store() -> Chroma:
    """Load -> split -> embed -> store. Starts fresh, so running it twice doesn't duplicate."""
    chunks = split.split_documents(load.load_documents())
    store = get_store()
    store.reset_collection()                  # empty it first
    store.add_documents(chunks, ids=[c.id for c in chunks])  # embeds each chunk, then saves
    return store


if __name__ == "__main__":
    store = build_store()
    print(f"Stored {store._collection.count()} chunks in {DB_DIR}\n")

    # What does an embedding look like? Just a list of 384 numbers.
    vector = embeddings.embed_query("How is asthma treated?")
    print(f"An embedding: {len(vector)} numbers, starting {[round(x, 3) for x in vector[:5]]}\n")

    # A first search: the 3 chunks closest in meaning to the question, with their score
    # (relevance = 1 - cosine distance: 1 means the same meaning, like paper-rag's similarity)
    question = "What INR target is used for warfarin?"
    print(f"Search: {question!r}")
    # embeds the question, searches the HNSW index, and returns the 3 closest chunks with a score. 
    # Chroma returns a cosine distance, and LangChain converts it to relevance = 1 − distance. 
    # So 1 means the same meaning and values near 0 mean unrelated.
    for doc, score in store.similarity_search_with_relevance_scores(question, k=3):
        print(f"  {score:.3f}  {doc.metadata['source']} > {doc.metadata.get('section', '-')}")
