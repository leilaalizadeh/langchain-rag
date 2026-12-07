<div align="center">

# LangChain RAG

### The same RAG system, rebuilt with LangChain one step at a time, and measured at every step.

A companion to [Paper RAG](https://github.com/leilaalizadeh/paper-rag), which was built from scratch.
Here every part is replaced by its LangChain version, from loading documents to an agent with tools,
so you can see exactly what the framework does for you, and what it doesn't.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)](https://docs.langchain.com/oss/python/langchain/overview)
[![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C?logo=langchain&logoColor=white)](#step-7-an-agent-with-tools)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20llama3.2-000000?logo=ollama&logoColor=white)](https://ollama.com)
[![Chroma](https://img.shields.io/badge/Vector%20DB-Chroma-FF6446)](#the-steps)
[![Eval](https://img.shields.io/badge/eval-16%2F16%20%C2%B7%204%2F4-1f883d)](#results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Contents

- [Why this project](#why-this-project)
- [The steps](#the-steps)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Results](#results)
- [What I learned](#what-i-learned)
- [Step 7: an agent with tools](#step-7-an-agent-with-tools)
- [paper-rag vs langchain-rag](#paper-rag-vs-langchain-rag)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [License](#license)

## Why this project

I first built a RAG system **without a framework** ([paper-rag](https://github.com/leilaalizadeh/paper-rag)):
loading, chunking, embeddings, vector search, prompts, citations, a similarity threshold and
an evaluation, all in plain Python. Then I rebuilt **the same system with LangChain**, one small
step at a time, with the same documents, the same model and the same 20 evaluation questions.

That makes it possible to answer, with numbers: *does the framework version work as well, and
what does LangChain actually add?*

> The documents in `data/` are synthetic and written for demonstration. This project is for
> learning and does not give medical advice.

## The steps

Every step is one short, runnable file in `steps/`. Each one **imports** the earlier steps
instead of copying them, and older steps are never changed. You can run any step and compare it
with the one before.

| Step | File | What it does | LangChain parts |
|---|---|---|---|
| 1 | [`01_load.py`](steps/01_load.py) | Markdown files → `Document`s | `Document` |
| 2 | [`02_split.py`](steps/02_split.py) | Split at `#`/`##` headings, then by size (800 / 150 overlap) | `MarkdownHeaderTextSplitter`, `RecursiveCharacterTextSplitter` |
| 3 | [`03_store.py`](steps/03_store.py) | Embed the chunks and store them, then a first search | `HuggingFaceEmbeddings`, `Chroma` |
| 4 | [`04_chain.py`](steps/04_chain.py) | Retriever → prompt → llama3.2 → answer, as one chain | LCEL `\|`, `ChatPromptTemplate`, `ChatOllama`, `StrOutputParser` |
| 5 | [`05_sources.py`](steps/05_sources.py) | Better chunks, a 0.4 similarity threshold, answer **+ sources** | `RunnablePassthrough.assign`, branching |
| 6 | [`06_evaluate.py`](steps/06_evaluate.py) | 20 questions, same checks as paper-rag, Step 4 vs Step 5 | (none: plain Python) |
| 7 | [`07_agent.py`](steps/07_agent.py) | An agent that decides when to search, with memory and a guardrail | `create_agent`, `@tool`, middleware, `InMemorySaver` |

## How it works

**Steps 4–5: a chain.** The path is fixed: every question is searched, then answered.

```mermaid
flowchart LR
    Q[Question] --> S[Search Chroma<br/>top 4 chunks + scores]
    S --> T{Best score<br/>at least 0.4?}
    T -- no --> R[Not covered<br/>no model call]
    T -- yes --> P[Prompt with<br/>numbered excerpts]
    P --> L[llama3.2]
    L --> A[Answer with 1, 2 citations<br/>+ sources]
```

**Step 7: an agent.** The model decides which tool to call, with which query, and how often.

```mermaid
flowchart LR
    Q[Question] --> M[llama3.2]
    M -- calls a tool --> T[search_medical_documents<br/>or list_topics]
    T -- result --> M
    M -- final answer --> G[Guardrail:<br/>every search empty?]
    G -- yes --> R[Not covered]
    G -- no --> A[Answer]
```

The chain in Step 4 is one expression. Each `|` passes the output of one part to the next:

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
answer = chain.invoke("Which antibiotics increase the INR in patients on warfarin?")
```

## Quick start

You need **Python 3.12** and **[Ollama](https://ollama.com)** with the llama3.2 model.

```bash
git clone https://github.com/leilaalizadeh/langchain-rag.git
cd langchain-rag

# Create a virtual environment and install
python3.12 -m venv .venv            # or: uv venv --python 3.12
source .venv/bin/activate
pip install -r requirements.txt     # or: uv pip install -r requirements.txt

# The local model
ollama pull llama3.2
```

Run the steps in order (Step 3 builds the database, the first run downloads the ~90 MB embedding model):

```bash
python steps/01_load.py
python steps/02_split.py
python steps/03_store.py
python steps/04_chain.py
python steps/05_sources.py
python steps/06_evaluate.py                  # a few minutes; --retrieval-only: seconds, no model
python steps/07_agent.py                     # a demo conversation
python steps/07_agent.py --eval              # the agent on the 20 questions
```

Each step prints what it does: the chunks, the scores, the prompt messages, the answer and its sources.

## Results

Same 20 questions as paper-rag (`eval_questions.json`): **16** the documents cover, with the
expected file, section and key words, plus **4** they don't cover, which should be refused.
Model: llama3.2 (3B) running locally.

| Check | Step 4 chain | Step 5 chain | Step 7 agent | paper-rag |
|---|---|---|---|---|
| Right section ranked 1st | 10/16 | **13/16** | – | 12/16 |
| Right section in top 4 | 15/16 | **16/16** | – | 15/16 |
| Unrelated questions refused | 4/4 ¹ | 4/4 | 4/4 ² | 4/4 |
| Answers contain the key facts | 15/16 | 15/16 | **16/16** | 15/16 |

¹ Step 4 has no threshold: the model refused because of the prompt (4 model calls).
² Only 2/4 before the guardrail was added (see [below](#step-7-an-agent-with-tools)).

The small model varies between runs, so answer scores move by about one point from run to run.
Single failures were re-run before drawing conclusions.

## What I learned

**1. How you prepare chunks matters more than the framework.**
Step 3's chunks gave scores where a question the documents **don't** cover (Parkinson's, 0.454)
scored higher than 6 that they do. No threshold could separate them. Two changes taken from
paper-rag fixed it: drop the chunks that are only a title + disclaimer, and put
`"Title - Section"` in front of each chunk before embedding. After that, the 4 unrelated questions
scored at most 0.337 and the 16 covered ones at least 0.438, a clean gap for the 0.4 threshold.
Ranked 1st went from 10/16 to 13/16.

**2. Rules in code beat rules in the prompt.**
Twice, the model ignored a clear instruction:
- In Step 7 the search tool returned *"NO RELEVANT DOCUMENTS"*, and the model answered from its
  own knowledge anyway, **with citations [1] pointing to nothing**. A middleware guardrail that
  replaces such answers fixed it (2/4 → 4/4).
- The Step 5 threshold refuses **before** the model is called, so the model can't get it wrong.

**3. Measure, don't eyeball.**
The same question gave a hedged answer without citations in one run and a cited, direct answer
in the next. Only the 20-question evaluation made changes comparable.

**4. A chain is safer than an agent for a small local model.**
The agent scored as well on single questions, but in a longer conversation llama3.2 sometimes
wrote a tool call as text instead of making it, or misread a follow-up question. For a fixed
"search then answer" task, the chain is simpler, cheaper and more predictable.

## Step 7: an agent with tools

```python
@tool
def search_medical_documents(query: str) -> str:
    """Search the medical reference documents ... Use this for every medical question."""
    hits = sources_step.search(query)                        # Step 5's search
    if not sources_step.is_covered(hits):                    # Step 5's threshold
        return "NO RELEVANT DOCUMENTS: the knowledge base does not cover this."
    return chain_step.format_docs([doc for doc, _ in hits])  # Step 4's excerpts

agent = create_agent(
    model=ChatOllama(model="llama3.2", temperature=0),
    tools=[search_medical_documents, list_topics],
    system_prompt=SYSTEM_PROMPT,
    middleware=[refuse_without_documents],   # the guardrail, runs after the loop
    checkpointer=InMemorySaver(),            # memory per conversation (thread_id)
)
```

A demo conversation:

```
[user]   What topics can you help me with?
[model]  calls list_topics({})
[user]   Which antibiotics increase the INR in patients on warfarin?
[model]  calls search_medical_documents({'query': 'warfarin antibiotics INR increase'})
[model]  answer: Metronidazole, Ciprofloxacin, Trimethoprim-sulfamethoxazole
[user]   What are the symptoms of Parkinson's disease?
[model]  calls search_medical_documents({'query': 'Parkinson'})
[tool]   NO RELEVANT DOCUMENTS: the knowledge base does not cover this.
[model]  answer: The documents in the knowledge base don't cover this question, so I can't answer it.
```

The model picks the tool and writes its own search query. The guardrail makes sure that when
nothing was found, the answer is a refusal, whatever the model wrote.

## paper-rag vs langchain-rag

| | paper-rag (from scratch) | langchain-rag |
|---|---|---|
| Loading | own code | own code + `Document` (`langchain-community` loaders were retired in 2026) |
| Splitting | own code | two LangChain splitters |
| Embeddings + vector DB | sentence-transformers + ChromaDB / pgvector | `HuggingFaceEmbeddings` + `Chroma`, one interface for any provider |
| Connecting the parts | `pipeline.py` calls each part | one LCEL chain with `\|` |
| Model providers | own classes for Ollama, Claude, OpenAI, Gemini, DeepSeek | `ChatOllama`; `ChatAnthropic`, `ChatOpenAI`, … share one interface |
| Threshold + citations | yes | yes (Step 5) |
| Evaluation | own `evaluate.py` | own script (LangChain's is the paid LangSmith service) |
| Agent with tools | no | `create_agent` with tools, memory and middleware |
| Web UI, knowledge graph | yes (Streamlit, GraphRAG) | no |

**Where LangChain helped most:** the agent (the tool-calling loop, `@tool`, memory and middleware
would be a lot of code by hand) and swapping providers. **Where it helped least:** loading and
evaluation, which stayed plain Python, and the chunk preparation that mattered most for quality.

## Project structure

```
langchain-rag/
├── data/                   5 synthetic medical documents (Markdown)
├── eval_questions.json     20 questions with expected sources and key words
├── steps/
│   ├── 01_load.py          files → Documents
│   ├── 02_split.py         Documents → 30 chunks
│   ├── 03_store.py         embeddings + Chroma ("medical" collection)
│   ├── 04_chain.py         the RAG chain (LCEL)
│   ├── 05_sources.py       title-prefixed chunks ("medical_titled"), threshold, sources
│   ├── 06_evaluate.py      Step 4 vs Step 5 vs paper-rag
│   └── 07_agent.py         agent with tools, memory and a guardrail
├── requirements.txt
└── chroma_db/              generated by Steps 3 and 5 (not in git)
```

## Limitations

- **Small test set.** 20 synthetic questions on 5 short documents show that the method works
  and that changes can be measured, not how it performs on large real collections.
- **One small model.** llama3.2 (3B) varies between runs and struggles with longer agent
  conversations. A larger model would likely fix the follow-up problem; only the `llm =` line changes.
- **Simple answer check.** The evaluation looks for key words, not whether every sentence is
  correct, and doesn't check citations. The agent doesn't always cite [1], [2].
- **No UI.** The steps are scripts; paper-rag has the Streamlit interface.

## License

[MIT](LICENSE)

<div align="center">
<sub>Built step by step to learn what a framework does, after building it without one first.</sub>
</div>
