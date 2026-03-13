"""
langchain_setup.py — CS 311 Project 2: Amazon Prime FAQ Chatbot
Sets up the RAG (Retrieval-Augmented Generation) pipeline using LangChain.

Architecture:
  1. OpenAI Embeddings converts FAQ documents → vector representations
  2. FAISS stores vectors in an in-memory vector database
  3. A retriever fetches the top-3 most relevant FAQ entries for each query
  4. A prompt template structures the retrieved context + user question
  5. ChatOpenAI (GPT-3.5-turbo) generates the final answer
  6. StrOutputParser returns the answer as a plain string
"""

import os
from typing import List, Tuple

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful and friendly customer service assistant for Amazon Prime. \
Your job is to answer customer questions accurately using the FAQ information provided below.

Guidelines:
- Answer ONLY based on the provided FAQ context.
- If the customer's question is not covered in the FAQs, say: \
"I don't have specific information about that. Please visit amazon.com/help or contact Amazon support."
- Be concise, polite, and helpful.
- Do not make up pricing, dates, or features not mentioned in the FAQs.

FAQ Context:
{context}
"""

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human",  "{question}"),
])


# ---------------------------------------------------------------------------
# Helper: format retrieved docs into a single string
# ---------------------------------------------------------------------------

def _format_docs(docs: List[Document]) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ---------------------------------------------------------------------------
# Build the RAG chain
# ---------------------------------------------------------------------------

def build_rag_chain(documents: List[Document], api_key: str):
    """
    Create the full RAG chain.

    Parameters
    ----------
    documents : List[Document]  — FAQ documents from data_prep
    api_key   : str             — OpenAI API key

    Returns
    -------
    chain      — LCEL runnable, call with chain.invoke({"question": "..."})
    retriever  — FAISS retriever (exposed for debugging / logging)
    """
    # 1. Embed FAQ documents → FAISS vector store
    print("[langchain] Embedding FAQ documents with OpenAI text-embedding-3-small …")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=api_key,
    )
    vectorstore = FAISS.from_documents(documents, embeddings)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )
    print("[langchain] Vector store ready.")

    # 2. LLM
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        openai_api_key=api_key,
        temperature=0.0,      # deterministic answers for FAQ use-case
        max_tokens=512,
    )

    # 3. Assemble chain using LCEL (LangChain Expression Language)
    chain = (
        {
            "context":  retriever | RunnableLambda(_format_docs),
            "question": RunnablePassthrough(),
        }
        | PROMPT_TEMPLATE
        | llm
        | StrOutputParser()
    )

    return chain, retriever


# ---------------------------------------------------------------------------
# Retrieve context for a query (for logging / evidence screenshots)
# ---------------------------------------------------------------------------

def retrieve_context(retriever, query: str) -> List[Tuple[str, float]]:
    """Return the top retrieved FAQ entries and their similarity scores."""
    results = retriever.vectorstore.similarity_search_with_score(query, k=3)
    return [(doc.page_content, score) for doc, score in results]


# ---------------------------------------------------------------------------
# Self-test (requires OPENAI_API_KEY in environment)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from data_prep import load_faq_documents

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Set OPENAI_API_KEY environment variable to run this test.")
        sys.exit(1)

    docs = load_faq_documents()
    chain, retriever = build_rag_chain(docs, api_key)
    answer = chain.invoke("How much does Prime cost?")
    print(f"\nAnswer: {answer}")
