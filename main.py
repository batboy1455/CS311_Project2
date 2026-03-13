"""
main.py — CS 311 Project 2: Amazon Prime FAQ Chatbot
CLI chatbot entry point. Loads FAQ data, builds RAG chain, then starts
an interactive question-answer loop.

Run:
    python main.py

Requires:
    OPENAI_API_KEY set in .env or as an environment variable.
"""

import os
import sys

from dotenv import load_dotenv

from data_prep import load_faq_documents
from langchain_setup import build_rag_chain, retrieve_context

load_dotenv()  # Load OPENAI_API_KEY from .env file

# ---------------------------------------------------------------------------
# Banner / helpers
# ---------------------------------------------------------------------------

BANNER = """
╔══════════════════════════════════════════════════════╗
║      Amazon Prime FAQ Chatbot  —  CS 311 Project 2  ║
║      Powered by LangChain + RAG + OpenAI GPT-3.5   ║
╠══════════════════════════════════════════════════════╣
║  Commands:                                          ║
║    Type any question about Amazon Prime             ║
║    Type 'context'  to see retrieved FAQ entries     ║
║    Type 'quit' or 'exit' to end the session        ║
╚══════════════════════════════════════════════════════╝
"""

DIVIDER = "─" * 56


def check_api_key() -> str:
    """Return the OpenAI API key or exit with a clear error message."""
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        print("\n[ERROR] OPENAI_API_KEY is not set.")
        print("  1. Copy .env.example to .env")
        print("  2. Add your key:  OPENAI_API_KEY=sk-...")
        print("  3. Re-run: python main.py\n")
        sys.exit(1)
    return key


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------

def run_chatbot():
    print(BANNER)

    api_key = check_api_key()

    print("[main] Loading FAQ documents …")
    documents = load_faq_documents()

    print("[main] Building RAG chain …")
    chain, retriever = build_rag_chain(documents, api_key)

    print(f"\n{DIVIDER}")
    print("Chatbot is ready!  Ask me anything about Amazon Prime.")
    print(DIVIDER)

    # Keep track of last query for 'context' command
    last_query = None

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n[Chatbot] Session ended. Goodbye!")
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        # --- Exit ---
        if cmd in {"quit", "exit", "bye", "q"}:
            print("\n[Chatbot] Thank you for using the Amazon Prime FAQ Chatbot. Goodbye!")
            break

        # --- Show retrieved context for debugging ---
        if cmd == "context":
            if last_query is None:
                print("[Chatbot] No question asked yet — nothing to show.")
                continue
            print(f"\n[RAG Context] Top-3 retrieved FAQs for: '{last_query}'\n")
            results = retrieve_context(retriever, last_query)
            for i, (content, score) in enumerate(results, 1):
                print(f"  [{i}] Score: {score:.4f}")
                print(f"      {content[:200]} …\n")
            continue

        # --- Regular question ---
        last_query = user_input
        print("\n[Chatbot] Thinking …")
        try:
            answer = chain.invoke(user_input)
            print(f"\n[Chatbot] {answer}")
        except Exception as exc:
            print(f"\n[ERROR] Could not generate a response: {exc}")
            print("  Check your API key and internet connection.")

        print(DIVIDER)


# ---------------------------------------------------------------------------
# Test mode — run without interactive loop (for evidence screenshots)
# ---------------------------------------------------------------------------

def run_test_queries():
    """
    Run a predefined set of in-scope and out-of-scope questions.
    Useful for generating evidence output without interactive input.
    """
    test_questions = [
        # In-scope questions
        ("IN-SCOPE",  "How much does Amazon Prime cost per year?"),
        ("IN-SCOPE",  "Can I share my Prime account with my family?"),
        ("IN-SCOPE",  "What devices can I use for Prime Video?"),
        ("IN-SCOPE",  "Is there a student discount for Amazon Prime?"),
        ("IN-SCOPE",  "How do I cancel my Prime membership?"),
        # Out-of-scope questions
        ("OUT-SCOPE", "What is the weather in New York today?"),
        ("OUT-SCOPE", "Can you recommend a good laptop on Amazon?"),
    ]

    api_key = check_api_key()
    documents = load_faq_documents()
    chain, retriever = build_rag_chain(documents, api_key)

    print("\n" + "=" * 60)
    print("  TEST RUN — Predefined Q&A (Evidence Output)")
    print("=" * 60)

    for scope, question in test_questions:
        print(f"\n[{scope}] Q: {question}")
        try:
            answer = chain.invoke(question)
            print(f"         A: {answer}")
        except Exception as exc:
            print(f"         ERROR: {exc}")
        print(DIVIDER)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Pass --test flag to run predefined test queries instead of interactive mode
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_test_queries()
    else:
        run_chatbot()
