"""Step 4: retrieve and answer, connected into one chain with |.

    question ──▶ retriever ──▶ format excerpts ──▶ prompt ──▶ model ──▶ text

Every part is a "Runnable": it has .invoke(input) -> output. The | operator connects
Runnables so each one's output is the next one's input, and the whole chain is a
Runnable too. This is LCEL, the LangChain Expression Language.

Run:  python steps/04_chain.py          (Ollama must be running)
"""

import importlib

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

store_step = importlib.import_module("03_store")

TOP_K = 4

# 1. Retriever: the vector store, wrapped as a Runnable. question -> list of Documents
# .as_retriever() wraps the Chroma store as a Runnable. 
# It takes the question and returns the 4 closest chunks as Documents.
retriever = store_step.get_store().as_retriever(search_kwargs={"k": TOP_K})


# 2. Turn the Documents into numbered excerpts the model can cite as [1], [2], ...
# turns the Documents into numbered <excerpt index="1" ...> blocks, 
# so the model can cite them as [1], [2]. 
# Its numbering matches the [1], [2] numbering in your product RAG.
def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f'<excerpt index="{i}" source="{d.metadata["source"]}" '
        f'section="{d.metadata.get("section", "")}">\n{d.page_content}\n</excerpt>'
        for i, d in enumerate(docs, start=1)
    )


# 3. Prompt: a template with two blanks, {context} and {question}.
#    The rules are the same as paper-rag's generator.py.
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a medical information assistant. Answer questions using ONLY the reference "
     "excerpts provided in the user's message.\n\n"
     "Rules:\n"
     "- Base every statement on the excerpts. Cite them inline like [1], [2].\n"
     "- If the excerpts do not contain the answer, say clearly that the documents do not "
     "cover it. Do not fill gaps from general knowledge.\n"
     "- Be concise and precise with numbers, units, and names."),
    ("human", "<excerpts>\n{context}\n</excerpts>\n\nQuestion: {question}"),
])

# 4. The model: llama3.2 through Ollama, with the same settings as paper-rag
llm = ChatOllama(model="llama3.2", temperature=0.2, num_ctx=8192, num_predict=1000)

# 5. The chain. The first part is a dictionary: both entries get the question.
#    "context":  question -> retriever -> format_docs -> the excerpts text
#    "question": RunnablePassthrough() passes the question through unchanged
# RunnablePassthrough() returns its input unchanged, so the question is passed along as it is.
# When you use | with a function, LangChain wraps it in a RunnableLambda automatically.
chain = (
    # LangChain turns this dict into a RunnableParallel. 
    # Both entries receive the same input (the question), and the result is a dict
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt               # fills the two blanks -> chat messages
    | llm                  # the model answers -> an AIMessage
    | StrOutputParser()    # AIMessage -> plain text
                           # extracts the plain text from the model's AIMessage.
)

# A Runnable is just something you can call with one input and get one output back.
#  It's like a function, with one extra feature: you can connect Runnables with |.
# Runnable	        Input	                    Output
# retriever	        question (str)	            list of Documents
#format_docs        list of Documents	        excerpts text (str)
# prompt	        dict {context, question}	chat messages
# llm	            chat messages           	AIMessage
# StrOutputParser()	AIMessage	                text (str)
# Each one is run the same way: .invoke(input).

# without |
# docs     = retriever.invoke(question)
# context  = format_docs(docs)
# messages = prompt.invoke({"context": context, "question": question})
# reply    = llm.invoke(messages)
# answer   = StrOutputParser().invoke(reply)

# With |, you connect them once and LangChain passes each output to the next part for you
# | is a shortcut for "take this output and feed it into the next part".


if __name__ == "__main__":
    question = "Which antibiotics increase the INR in patients on warfarin?"

    # Each part works on its own too: that's the best way to understand a chain
    # .invoke() fills {...} and returns chat messages (system + human).
    docs = retriever.invoke(question)
    print("1. retriever.invoke() ->", [f"{d.metadata['source']} > {d.metadata.get('section')}" for d in docs])
    messages = prompt.invoke({"context": "(excerpts here)", "question": question}).to_messages()
    print("3. prompt.invoke()    ->", [type(m).__name__ for m in messages])

    # The whole chain in one call
    print(f"\nQuestion: {question}\n")
    print(chain.invoke(question))
