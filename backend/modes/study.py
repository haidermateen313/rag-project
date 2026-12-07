"""Study Studio mode: LangChain LCEL chain for page-cited Q&A from study PDFs."""

from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from backend.rag_engine import SQLiteVectorRetriever, extract_llm_text, get_llm

STUDY_SYSTEM_PROMPT = """You are an academic Study Assistant.
Answer the student's question STRICTLY using ONLY the provided PDF excerpts below.
Rules:
1. Do NOT use outside knowledge. If the answer is not in the excerpts, clearly say: "I could not find this information in your uploaded study PDFs."
2. Cite your sources inline using [filename, Page X].
3. Structure your explanation clearly with concise bullet points or step-by-step reasoning when helpful."""

STUDY_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", STUDY_SYSTEM_PROMPT),
        ("human", "STUDY EXCERPTS:\n{context}\n\nSTUDENT QUESTION:\n{question}"),
    ]
)


def ask_study(question: str) -> dict[str, Any]:
    """Retrieve relevant study Documents and run the LangChain Study QA chain."""
    retriever = SQLiteVectorRetriever(mode="study", top_k=8)
    docs = retriever.invoke(question)
    if not docs:
        return {
            "answer": "No study PDFs are indexed yet. Please upload at least one PDF first.",
            "citations": [],
        }

    context = "\n\n---\n\n".join(
        f"[Source: {d.metadata['filename']} | Page {d.metadata['page_num']}]\n{d.page_content}"
        for d in docs
    )

    chain = STUDY_PROMPT | get_llm(temperature=0.15) | RunnableLambda(extract_llm_text)
    answer = chain.invoke({"context": context, "question": question})

    citations = [
        {
            "filename": d.metadata["filename"],
            "page_num": d.metadata["page_num"],
            "score": d.metadata["score"],
            "excerpt": d.page_content[:220] + ("..." if len(d.page_content) > 220 else ""),
        }
        for d in docs[:5]
    ]
    return {"answer": answer, "citations": citations}
