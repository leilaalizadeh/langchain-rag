"""Step 6: measure Step 4 and Step 5 with the same questions and checks as paper-rag.

eval_questions.json has 20 questions:
- 16 covered: we know the file + section with the answer ("source", "sections")
  and words a correct answer must contain ("must_contain")
- 4 not covered ("not_covered": true): the system should refuse

The same checks as paper-rag's evaluate.py:
- Retrieval:  is the right section ranked 1st? Is it in the top 4?
- Refusal:    covered questions answered, unrelated questions refused
- Answers:    does the answer contain the expected words? (calls the model)

Run:  python steps/06_evaluate.py                    (both steps, with answers: a few minutes)
      python steps/06_evaluate.py --retrieval-only   (no model calls: a few seconds)
"""

import argparse
import importlib
import json

load = importlib.import_module("01_load")
store_step = importlib.import_module("03_store")
chain_step = importlib.import_module("04_chain")
sources_step = importlib.import_module("05_sources")

QUESTIONS = json.loads((load.PROJECT / "eval_questions.json").read_text(encoding="utf-8"))
TOP_K = 4

# paper-rag's results for the same 20 questions (README, "Without graph", llama3.2)
PAPER_RAG = {"top1": 12, "topk": 15, "answered": 16, "refused": 4, "answers_ok": 15}


# ---------------------------------------------------------------- the two setups
# Each setup says: how to search (to check retrieval), which threshold, and how to answer.

old_store = store_step.get_store()    # Step 3's "medical" collection (30 chunks, no title)

SETUPS = {
    "Step 4": {
        "search": lambda q: old_store.similarity_search_with_relevance_scores(q, k=TOP_K),
        "threshold": None,                                   # Step 4 has no threshold
        "answer": lambda q: chain_step.chain.invoke(q),
    },
    "Step 5": {
        "search": sources_step.search,                       # "medical_titled" (25 chunks)
        "threshold": sources_step.MIN_SIMILARITY,
        "answer": lambda q: sources_step.ask(q)["answer"],
    },
}


# ---------------------------------------------------------------- the checks

def found_rank(item: dict, hits) -> int | None:
    """Position (1 = best) of the first chunk from the expected file and section, else None."""
    for rank, (doc, _score) in enumerate(hits, start=1):
        section = doc.metadata.get("section", "")
        if doc.metadata["source"] == item["source"] and any(s in section for s in item["sections"]):
            return rank
    return None


def missing_words(item: dict, answer: str) -> list[str]:
    """Expected words that are not in the answer (ignoring upper/lower case)."""
    return [w for w in item["must_contain"] if w.lower() not in answer.lower()]


def says_not_covered(answer: str) -> bool:
    """Did the MODEL say the documents don't cover it? (Step 4 has no threshold, so the
    only way it can refuse is the prompt rule.) A simple word check, not perfect."""
    a = answer.lower()
    return any(p in a for p in ("not cover", "don't cover", "do not cover",
                                "not contain", "no information", "not mention"))


def evaluate(name: str, setup: dict, with_answers: bool) -> dict:
    score = {"top1": 0, "topk": 0, "answered": 0, "refused": 0, "answers_ok": 0}
    threshold = setup["threshold"]
    print(f"\n{'=' * 30} {name} {'=' * 30}")

    for item in QUESTIONS:
        q = item["question"]
        hits = setup["search"](q)
        best = hits[0][1]
        passes = threshold is None or best >= threshold     # no threshold: always passes
        answer = setup["answer"](q) if with_answers and passes else ""

        if item.get("not_covered"):
            # Refused = blocked by the threshold, or (no threshold) the model said so itself
            refused = not passes or (with_answers and says_not_covered(answer))
            score["refused"] += refused
            how = "threshold" if not passes else "model said so" if refused else ""
            status = "OK  " if refused else "FAIL"
            print(f"{status} [not covered] best {best:.2f}  {q}" + (f"  <- {how}" if how else ""))
            continue

        rank = found_rank(item, hits)
        score["top1"] += rank == 1
        score["topk"] += rank is not None
        score["answered"] += passes

        problems = []
        if rank is None:
            problems.append("right section not retrieved")
        if not passes:
            problems.append("wrongly refused by threshold")
        if with_answers and passes:
            missing = missing_words(item, answer)
            if missing:
                problems.append(f"answer missing {missing}")
            else:
                score["answers_ok"] += 1

        status = "FAIL" if problems else "OK  "
        detail = f"  <- {'; '.join(problems)}" if problems else ""
        print(f"{status} rank {rank or '-'}  best {best:.2f}  {q}{detail}")
    return score


def print_summary(results: dict, with_answers: bool) -> None:
    covered = sum(not q.get("not_covered") for q in QUESTIONS)
    uncovered = len(QUESTIONS) - covered
    rows = [("Right section ranked 1st", "top1", covered),
            (f"Right section in top {TOP_K}", "topk", covered),
            ("Covered questions answered", "answered", covered),
            ("Unrelated questions refused", "refused", uncovered)]
    if with_answers:
        rows.append(("Answers contain the key facts", "answers_ok", covered))

    names = list(results) + ["paper-rag"]
    print("\n\nSummary\n")
    print(f"  {'Check':<32}" + "".join(f"{n:>12}" for n in names))
    for label, key, total in rows:
        cells = [f"{results[n][key]}/{total}" for n in results] + [f"{PAPER_RAG[key]}/{total}"]
        print(f"  {label:<32}" + "".join(f"{c:>12}" for c in cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true",
                        help="skip the model calls (answers are not checked)")
    with_answers = not parser.parse_args().retrieval_only

    results = {name: evaluate(name, setup, with_answers) for name, setup in SETUPS.items()}
    print_summary(results, with_answers)
