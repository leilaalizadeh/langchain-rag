"""Step 7: an agent that decides itself when to search the documents.

Steps 4-5 are CHAINS: the path is fixed. Every question is searched, then answered.
An AGENT is a model in a loop with tools:

    question ──▶ model ──"call search_medical_documents('warfarin INR antibiotics')"──▶ tool
                   ▲                                                                   │
                   └──────────────────────── the tool's result ◀──────────────────────┘
                 model ──"no more tools, here is the answer"──▶ answer

The model chooses: which tool, with which input, how many times, or none at all.
create_agent() builds this loop for us (on top of LangGraph).

Run:  python steps/07_agent.py          (a demo conversation; Ollama must be running)
      python steps/07_agent.py --eval   (the 20 questions from Step 6)
"""

import importlib

from langchain.agents import create_agent
from langchain.agents.middleware import after_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

load = importlib.import_module("01_load")
chain_step = importlib.import_module("04_chain")
sources_step = importlib.import_module("05_sources")   # reuse search + threshold


# ---------------------------------------------------------------- 1. the tools
# @tool turns a normal function into a tool. The model never sees the code: it sees the
# function NAME, the DOCSTRING (what the tool does) and the ARGUMENTS with their types.
# So the docstring is a prompt: it tells the model when to use the tool.

@tool
def search_medical_documents(query: str) -> str:
    """Search the medical reference documents (asthma, hypertension, pneumonia,
    type 2 diabetes, warfarin) and return the most relevant excerpts.
    Use this for every medical question. The query should be a short search phrase."""
    hits = sources_step.search(query)                       # Step 5: 4 chunks + scores
    if not sources_step.is_covered(hits):                   # Step 5: the 0.4 threshold
        return f"{NO_RESULTS}: the knowledge base does not cover this."
    return chain_step.format_docs([doc for doc, _ in hits])  # Step 4: <excerpt index=...>


@tool
def list_topics() -> str:
    """List the documents in the knowledge base and the sections in each one.
    Use this when the user asks what you know about or what you can help with."""
    lines = []
    for doc in load.load_documents():
        title = next(l[2:] for l in doc.page_content.splitlines() if l.startswith("# "))
        sections = [l[3:] for l in doc.page_content.splitlines() if l.startswith("## ")]
        lines.append(f"- {title} ({doc.metadata['source']}): {', '.join(sections)}")
    return "\n".join(lines)


TOOLS = [search_medical_documents, list_topics]


# ---------------------------------------------------------------- 2. the agent

SYSTEM_PROMPT = (
    "You are a medical information assistant. You can only use information from the "
    "medical reference documents, which you reach through your tools.\n\n"
    "Rules:\n"
    "- For any medical question, call search_medical_documents first. Never answer a "
    "medical question from your own knowledge.\n"
    "- If the tool says NO RELEVANT DOCUMENTS, tell the user the documents don't cover it.\n"
    "- Answer only from the excerpts and cite them inline like [1], [2].\n"
    "- Be concise and precise with numbers, units, and names.\n"
    # Added after testing: in a longer conversation llama3.2 sometimes WROTE the tool call
    # as JSON text in its answer instead of calling the tool. This rule fixed that.
    "- To use a tool, call it. Never write a tool call or JSON in your answer.\n"
    "- Every new medical question needs a new search, also follow-up questions."
)

NO_RESULTS = "NO RELEVANT DOCUMENTS"


# A guardrail in CODE. Testing showed that when the search found nothing, llama3.2 sometimes
# answered from its own knowledge anyway, with made-up citations, although the prompt
# forbids it. A prompt is a request; this is a rule. Middleware is LangChain's way to add
# code around the agent loop: @after_agent runs once, after the loop has finished.
@after_agent
def refuse_without_documents(state, runtime):
    messages = state["messages"]
    # Only look at this turn: the messages after the user's last question
    last_question = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    turn = messages[last_question + 1:]
    searches = [m for m in turn
                if isinstance(m, ToolMessage) and m.name == "search_medical_documents"]
    if searches and all(m.content.startswith(NO_RESULTS) for m in searches):
        final = messages[-1]
        # A message with the SAME id replaces the old one instead of being added after it
        return {"messages": [AIMessage(content=sources_step.NOT_COVERED_ANSWER, id=final.id)]}
    return None   # searched something useful, or didn't search: keep the answer


# temperature=0: an agent makes decisions (which tool? which input?), so less randomness
llm = ChatOllama(model="llama3.2", temperature=0, num_ctx=8192, num_predict=1000)

agent = create_agent(
    model=llm,
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    middleware=[refuse_without_documents],
    checkpointer=InMemorySaver(),   # memory: keeps each conversation's messages (by thread_id)
)


def ask(question: str, thread_id: str = "default") -> dict:
    """One turn of a conversation. Same thread_id = the agent remembers earlier turns."""
    return agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id}},
    )


def show(result: dict, from_message: int = 0) -> None:
    """Print what happened inside the agent loop, message by message."""
    for m in result["messages"][from_message:]:
        kind = type(m).__name__
        if kind == "HumanMessage":
            print(f"  [user]   {m.content}")
        elif kind == "AIMessage" and m.tool_calls:
            for call in m.tool_calls:
                print(f"  [model]  calls {call['name']}({call['args']})")
        elif kind == "ToolMessage":
            first = m.content.splitlines()[0] if m.content else ""
            print(f"  [tool]   {m.name} -> {len(m.content)} chars: {first[:90]}")
        elif kind == "AIMessage":
            print(f"  [model]  answer:\n\n{m.content}\n")


# ---------------------------------------------------------------- 3. measure it
# The same 20 questions as Step 6. Each question gets a new thread (no memory between them).

def evaluate() -> None:
    ev = importlib.import_module("06_evaluate")      # reuse its questions and checks
    score = {"searched": 0, "answers_ok": 0, "refused": 0, "json_as_text": 0}
    covered = sum(not q.get("not_covered") for q in ev.QUESTIONS)
    for i, item in enumerate(ev.QUESTIONS):
        q = item["question"]
        messages = ask(q, thread_id=f"eval-{i}")["messages"]
        searches = [c["args"].get("query") for m in messages
                    for c in getattr(m, "tool_calls", []) if c["name"] == "search_medical_documents"]
        answer = messages[-1].content
        score["searched"] += bool(searches)
        json_as_text = '"name"' in answer and "search_medical_documents" in answer
        score["json_as_text"] += json_as_text

        if item.get("not_covered"):
            ok = answer == sources_step.NOT_COVERED_ANSWER or ev.says_not_covered(answer)
            score["refused"] += ok
            print(f"{'OK  ' if ok else 'FAIL'} [not covered] searches {len(searches)}  {q}")
            continue
        missing = ev.missing_words(item, answer)
        score["answers_ok"] += not missing
        problems = ([] if searches else ["no search"]) + ([f"missing {missing}"] if missing else [])
        problems += ["wrote the tool call as text"] if json_as_text else []
        print(f"{'FAIL' if problems else 'OK  '} searches {len(searches)}  {q}"
              + (f"  <- {'; '.join(problems)}" if problems else ""))

    n = len(ev.QUESTIONS)
    print("\nSummary (Step 5 chain from Step 6 in brackets)")
    print(f"  Searched the documents         {score['searched']}/{n}   (always)")
    print(f"  Answers contain the key facts  {score['answers_ok']}/{covered}   (15/16)")
    print(f"  Unrelated questions refused    {score['refused']}/{n - covered}    (4/4)")
    print(f"  Wrote a tool call as text      {score['json_as_text']}/{n}   (never: no tools)")


if __name__ == "__main__":
    import sys
    if "--eval" in sys.argv:
        evaluate()
        sys.exit()

    conversation = [
        "What topics can you help me with?",
        "Which antibiotics increase the INR in patients on warfarin?",
        "And which drugs lower it?",                       # "it" = the INR: needs memory
        "What are the symptoms of Parkinson's disease?",   # not in the documents
    ]
    seen = 0
    for question in conversation:
        print("=" * 80)
        result = ask(question, thread_id="demo")
        show(result, from_message=seen)   # only the new messages of this turn
        seen = len(result["messages"])
