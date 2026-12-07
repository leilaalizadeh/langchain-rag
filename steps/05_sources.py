"""Step 5: return sources with the answer, and refuse when nothing relevant is found.

Three changes compared with Step 4 (Steps 3 and 4 are left as they were):
1. Better chunks: drop the intro chunks (only "# Title" + "> disclaimer") and put
   "Title - Section" in front of each chunk, like paper-rag. Stored in a NEW collection,
   "medical_titled", so Step 4 still uses the old one and you can compare.
2. A similarity threshold: if the best chunk scores below MIN_SIMILARITY, return a fixed
   "not covered" answer WITHOUT calling the model (like paper-rag's is_covered()).
3. The chain returns a dict, not just text: the answer AND the sources it used.

    question ──▶ search (chunks + scores) ──▶ covered? ──no──▶ "not covered" answer
                                                 │yes
                                                 ▼
                                prompt ──▶ model ──▶ answer      + sources

Run:  python steps/05_sources.py          (Ollama must be running)
"""

import importlib
import re
from operator import itemgetter

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load = importlib.import_module("01_load")
split = importlib.import_module("02_split")
store_step = importlib.import_module("03_store")
chain_step = importlib.import_module("04_chain")   # reuse its prompt, llm and format_docs

COLLECTION = "medical_titled"
TOP_K = 4
# Below this best-chunk score the question counts as "not covered". Same value as paper-rag.
# Checked on eval_questions.json: unrelated questions score at most 0.34, covered ones at
# least 0.44 (with the title prefix; without it the two groups overlapped, see docs/05_SOURCES.md).
MIN_SIMILARITY = 0.4
NOT_COVERED_ANSWER = (
    "The documents in the knowledge base don't cover this question, so I can't answer it."
)


# ---------------------------------------------------------------- 1. better chunks

def has_content(chunk: Document) -> bool:
    """False for chunks that are only a "# Title" line and "> note" lines (the disclaimers)."""
    return any(line.strip() and not line.startswith(("#", ">"))
               for line in chunk.page_content.splitlines())


def add_title(chunk: Document) -> Document:
    """A copy of the chunk with "Title - Section" in front, so the embedding knows the topic.

    Without it, a chunk like "## Monitoring / INR is checked..." doesn't say it is about
    warfarin; with it, the text starts "Warfarin: Monitoring and Drug Interactions - Monitoring".
    """
    title = chunk.metadata.get("title", "")
    section = chunk.metadata.get("section", "")
    return Document(page_content=f"{title} - {section}\n{chunk.page_content}",
                    metadata=chunk.metadata, id=chunk.id)


def get_store() -> Chroma:
    """Same settings as Step 3, only another collection name."""
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=store_step.embeddings,
        persist_directory=store_step.DB_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )


store = get_store()


def build_store() -> Chroma:
    chunks = split.split_documents(load.load_documents())        # 30 chunks (Steps 1 + 2)
    chunks = [add_title(c) for c in chunks if has_content(c)]    # 25 chunks
    # Reset THIS store object: reset_collection() deletes the collection and makes a new
    # one, so another Chroma object opened earlier would still point to the deleted one.
    store.reset_collection()
    store.add_documents(chunks, ids=[c.id for c in chunks])
    return store


# ---------------------------------------------------------------- 2. search + threshold

def search(question: str) -> list[tuple[Document, float]]:
    """The TOP_K closest chunks, each with its relevance score (best first).

    Step 4 used store.as_retriever(), which returns Documents only. We need the scores
    for the threshold, so we call the store's search directly.
    """
    return store.similarity_search_with_relevance_scores(question, k=TOP_K)


def is_covered(hits: list[tuple[Document, float]]) -> bool:
    """True if the best chunk is similar enough to answer from."""
    return bool(hits) and hits[0][1] >= MIN_SIMILARITY


# ---------------------------------------------------------------- 3. the chain

# Step 4's prompt | llm | parser, but its input is now {"question", "hits"}:
# the first part builds {context, question} for the prompt from it.
generate = (
    {"context": lambda x: chain_step.format_docs([doc for doc, _ in x["hits"]]),
     "question": itemgetter("question")}           # itemgetter("question")(x) == x["question"]
    | chain_step.prompt
    | chain_step.llm
    | StrOutputParser()
)


def answer_or_refuse(x: dict):
    """Not covered -> the fixed answer (the model is never called).
    Covered -> return the `generate` chain. When a function in a chain returns a Runnable,
    LangChain runs that Runnable with the same input. That's how a chain takes a branch."""
    if not is_covered(x["hits"]):
        return NOT_COVERED_ANSWER
    return generate


chain = (
    # question -> {"question": ..., "hits": [(Document, score), ...]}
    {"question": RunnablePassthrough(), "hits": search}
    # .assign() keeps the dict and adds one more key -> {"question", "hits", "answer"}
    | RunnablePassthrough.assign(answer=answer_or_refuse)
)

# Without | it is just:
#   hits = search(question)
#   if not is_covered(hits):
#       answer = NOT_COVERED_ANSWER
#   else:
#       answer = generate.invoke({"question": question, "hits": hits})
#   result = {"question": question, "hits": hits, "answer": answer}


def ask(question: str) -> dict:
    """The answer plus a list of sources, numbered like the [n] in the prompt."""
    result = chain.invoke(question)
    if result["answer"] == NOT_COVERED_ANSWER:
        return {"answer": result["answer"], "sources": []}   # like paper-rag: no sources
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", result["answer"])}
    sources = [
        {"n": i, "source": doc.metadata["source"], "section": doc.metadata.get("section", ""),
         "score": round(score, 3), "cited": i in cited}
        for i, (doc, score) in enumerate(result["hits"], start=1)
    ]
    return {"answer": result["answer"], "sources": sources}


if __name__ == "__main__":
    if store._collection.count() == 0:
        print("Building the 'medical_titled' collection...")
        build_store()
    print(f"Collection '{COLLECTION}': {store._collection.count()} chunks\n")

    for question in ["Which antibiotics increase the INR in patients on warfarin?",
                     "What are the symptoms of Parkinson's disease?"]:      # not in our documents
        hits = search(question)
        print("=" * 80)
        print(f"Question: {question}")
        print(f"Best score {hits[0][1]:.3f} -> "
              f"{'covered' if is_covered(hits) else 'NOT covered'} (threshold {MIN_SIMILARITY})\n")
        result = ask(question)
        print(result["answer"], "\n")
        print("Sources:" if result["sources"] else "Sources: none")
        for s in result["sources"]:
            mark = "  <- cited" if s["cited"] else ""
            print(f"  [{s['n']}] {s['score']:.3f}  {s['source']} > {s['section']}{mark}")
        print()
