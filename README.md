# RAG Customer Support Agent

## Overview

This project builds a policy-aware customer-support agent for an online store. It combines semantic product retrieval, structured catalog filtering, customer authentication, policy lookup, and safe arithmetic in a raw OpenAI tool-calling loop.

The project originated as LLM Development coursework and was reorganized for portfolio presentation.

## Problem Statement

Customer questions mix semantic needs with hard constraints and business rules. A useful answer may need to find products by meaning, check prices and availability, authenticate an account, apply a discount, enforce privacy rules, and perform exact arithmetic without inventing information.

The agent must answer from local data sources rather than relying on model memory.

## Key Concepts Covered

- Retrieval-Augmented Generation (RAG)
- Sentence-transformer embeddings
- Vector search with ChromaDB
- Structured filtering with pandas
- Raw OpenAI function calling
- Tool routing and result grounding
- Authentication and data minimization
- Prompt-based policy enforcement
- Safe AST-based arithmetic

## Approach

The agent uses two complementary product-retrieval paths:

- `search_products` performs semantic search over product names and descriptions.
- `filter_products` applies exact constraints such as price, brand, category, availability, and name.

Additional tools authenticate customers, retrieve appropriately limited customer data, read store policies, and calculate prices or thresholds. The system prompt tells the model when to combine these tools and enforces the store's privacy and recommendation policies.

## Implementation Details

- Product data is loaded lazily from `product_data.csv`.
- The RAG index uses `all-MiniLM-L6-v2` embeddings and an in-memory ChromaDB collection.
- Each vector document combines the product name and description; metadata carries price, brand, category, and availability.
- Customer records are exposed through an in-memory MongoDB-compatible `mongomock` collection.
- Passwords are excluded from customer lookup results and are handled only by `authenticate`.
- The tool-calling loop is capped at 15 LLM calls and 15 tool calls.
- Tool failures are returned to the model as structured errors so it can recover.
- The public `answer_question(question: str) -> str` interface is import-safe and builds expensive resources lazily.

The full system prompt, tool descriptions, and design rationale are documented in [AGENT_DESIGN.md](./AGENT_DESIGN.md).

## Technologies and Libraries

- Python 3.10+
- OpenAI Python SDK and Azure OpenAI GPT-4.1 mini
- ChromaDB
- Sentence Transformers (`all-MiniLM-L6-v2`)
- pandas
- mongomock / PyMongo-style queries
- KaggleHub for regenerating the public product sample

## Project Structure

```text
.
├── rag_customer_support_agent.py  # Agent, tools, prompt, and public interface
├── AGENT_DESIGN.md                # Prompt and architecture documentation
├── customer_store.py              # In-memory customer collection loader
├── customers.json                 # Sample customer records
├── product_data.csv               # Sample product catalog
├── policies.txt                   # Store policies
├── example_queries.txt            # Example questions
├── fetch_product_data.py          # Catalog regeneration utility
└── requirements.txt
```

## How to Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export AZURE_OPENAI_API_KEY="your-key"
python rag_customer_support_agent.py
```

The first semantic search may download the sentence-transformer model. On Windows PowerShell, set the key with `$env:AZURE_OPENAI_API_KEY="your-key"`.

To use the agent from another Python module:

```python
from rag_customer_support_agent import answer_question

answer = answer_question(
    "What scales under $100 can display both pounds and kilograms?"
)
print(answer)
```

## Example Usage

The sample questions cover semantic product search, exact product comparison, authenticated account requests, premier discounts, gift recommendations, availability, and the store's no-match policy.

## Key Takeaways

- RAG is effective for intent-based requests that keyword matching misses.
- Semantic retrieval and structured filters solve different parts of the same query.
- Privacy controls are strongest when enforced both in prompts and at the data-access layer.
- Tool descriptions and system prompts act as the agent's routing and policy layer.
- Lazy initialization keeps a data-heavy agent import-safe and practical to reuse.
