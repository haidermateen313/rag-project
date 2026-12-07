"""Knowledge Vault mode: LangChain LCEL chain for multi-document domain Q&A."""

from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from backend.rag_engine import SQLiteVectorRetriever, extract_llm_text, get_llm

KNOWLEDGE_SYSTEM_PROMPT = """You are a Domain Knowledge Architect.
Answer the user's question STRICTLY based on the provided documentation excerpts.
Rules:
1. Only state facts supported by the provided excerpts. If the documentation does not contain the answer, state: "The provided documentation does not contain enough information to answer this."
2. Attribute facts to their source documents using [filename, Page X].
3. Provide a clear, well-structured, professional response."""

KNOWLEDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", KNOWLEDGE_SYSTEM_PROMPT),
        ("human", "DOCUMENTATION EXCERPTS:\n{context}\n\nQUESTION:\n{question}"),
    ]
)


def ask_knowledge(question: str) -> dict[str, Any]:
    """Retrieve relevant documentation chunks and run the LangChain Knowledge QA chain."""
    retriever = SQLiteVectorRetriever(mode="knowledge", top_k=10)
    docs = retriever.invoke(question)
    if not docs:
        return {
            "answer": "No documentation PDFs are indexed yet. Please upload your domain documents first.",
            "citations": [],
        }

    context = "\n\n---\n\n".join(
        f"[Document: {d.metadata['filename']} | Page {d.metadata['page_num']}]\n{d.page_content}"
        for d in docs
    )

    chain = KNOWLEDGE_PROMPT | get_llm(temperature=0.15) | RunnableLambda(extract_llm_text)
    answer = chain.invoke({"context": context, "question": question})

    citations = [
        {
            "filename": d.metadata["filename"],
            "page_num": d.metadata["page_num"],
            "score": d.metadata["score"],
            "excerpt": d.page_content[:220] + ("..." if len(d.page_content) > 220 else ""),
        }
        for d in docs[:6]
    ]
    return {"answer": answer, "citations": citations}
