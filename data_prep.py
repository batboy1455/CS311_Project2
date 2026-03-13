"""
data_prep.py — CS 311 Project 2: Amazon Prime FAQ Chatbot
Loads FAQ data from CSV and converts it into LangChain Document objects.
"""

import os
import csv
from typing import List

try:
    from langchain_core.documents import Document
except ImportError:
    # Fallback for older langchain versions
    from langchain.schema import Document

FAQ_PATH = os.path.join(os.path.dirname(__file__), "faq_data.csv")


def load_faq_documents(path: str = FAQ_PATH) -> List[Document]:
    """
    Load FAQ pairs from CSV and wrap each in a LangChain Document.

    Each Document's page_content is formatted as:
        Q: <question>
        A: <answer>

    Metadata stores the raw question for debugging / logging.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"FAQ data file not found: '{path}'\n"
            "Make sure 'faq_data.csv' is in the same folder as this script."
        )

    documents = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            question = row["Question"].strip()
            answer   = row["Answer"].strip()
            content  = f"Q: {question}\nA: {answer}"
            doc = Document(
                page_content=content,
                metadata={"question": question},
            )
            documents.append(doc)

    print(f"[data_prep] Loaded {len(documents)} FAQ documents from '{path}'")
    return documents


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    docs = load_faq_documents()
    print(f"\nSample document:\n{docs[0].page_content}\n")
    print(f"Metadata: {docs[0].metadata}")
