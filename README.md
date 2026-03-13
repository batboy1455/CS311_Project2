# CS 311 Project 2 — Amazon Prime FAQ Chatbot (LangChain + RAG)

## Overview
A CLI chatbot that answers customer questions about **Amazon Prime** using
**Retrieval-Augmented Generation (RAG)**. The system:

1. Loads 15 Amazon Prime FAQ entries from `faq_data.csv`
2. Embeds them into a **FAISS** vector database using OpenAI embeddings
3. For each user question, retrieves the 3 most relevant FAQs by cosine similarity
4. Sends the retrieved context + user question to **GPT-3.5-turbo** for a grounded answer

## RAG Architecture

```
User Question
    │
    ▼
OpenAI text-embedding-3-small  ──►  FAISS Vector DB
                                        │
                                  Top-3 FAQ chunks
                                        │
                                        ▼
                              [System Prompt + Context + Question]
                                        │
                                  GPT-3.5-turbo
                                        │
                                        ▼
                                   Final Answer
```

## Prerequisites
- Python 3.9 or later
- An **OpenAI API key** — get one at https://platform.openai.com/api-keys

## Installation

```bash
cd CS311_Project2
pip install -r requirements.txt
```

## Configuration

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your OpenAI key:
#   OPENAI_API_KEY=sk-...
```

## Running the Chatbot

### Interactive mode
```bash
python main.py
```

### Test mode (predefined questions for screenshots/evidence)
```bash
python main.py --test
```

## Example Session

```
You: How much does Amazon Prime cost?
[Chatbot] Amazon Prime costs $14.99 per month or $139 per year in the United States.
          A student plan is available for $7.49 per month or $69 per year.

You: What is the weather today?
[Chatbot] I don't have specific information about that. Please visit amazon.com/help
          or contact Amazon support.

You: context
[RAG Context] Top-3 retrieved FAQs for: 'What is the weather today?'
  [1] Score: 0.8120  Q: What is Amazon Prime Day? ...
  [2] Score: 0.8240  Q: Does Amazon Prime offer a free trial? ...
```

## Commands

| Command | Action |
|---------|--------|
| Any question | Get an answer from the chatbot |
| `context` | Show the top-3 FAQ entries retrieved for the last question |
| `quit` / `exit` | End the session |
| `python main.py --test` | Run 7 predefined test questions (5 in-scope + 2 out-of-scope) |

## File Structure

```
CS311_Project2/
├── main.py             # Chatbot entry point (interactive + test modes)
├── data_prep.py        # Load FAQ CSV → LangChain Documents
├── langchain_setup.py  # RAG chain: embeddings + FAISS + GPT-3.5-turbo
├── faq_data.csv        # 15 Amazon Prime Q&A pairs
├── .env.example        # Template for API key config
├── .env                # YOUR key goes here (never commit)
├── requirements.txt
└── README.md
```

## Prompt Engineering

The system prompt instructs the LLM to:
- Answer **only** from the provided FAQ context (grounding)
- Acknowledge when a question is out of scope (instead of hallucinating)
- Maintain a polite, customer-service tone
- Avoid making up prices, dates, or features

This eliminates hallucination on in-scope topics while gracefully handling out-of-scope queries.
