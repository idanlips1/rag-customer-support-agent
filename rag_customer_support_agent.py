import ast
import json
import os
import operator
import pandas as pd
from customer_store import get_cust_data_collection
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI, BadRequestError

# -- Module level Caches --
# None guard means disk read once per process not per call.
_products_df = None
_customer_data = None
_policies_text = None
_chromadb_collection = None

_DESC_MAX = 800  # cap stored description length to control prompt tokens

def _load_products() -> pd.DataFrame:
    global _products_df
    if _products_df is None:
        _products_df = pd.read_csv("product_data.csv")
    return _products_df

def _get_customer_data():
    global _customer_data
    if _customer_data is None:
        _customer_data = get_cust_data_collection()
    return _customer_data

def _load_policies() -> str:
    global _policies_text
    if _policies_text is None:
        with open("policies.txt", encoding="utf-8") as f:
            _policies_text = f.read()
    return _policies_text

def _get_index():
    """ Build (once) and return the ChromaDb collection over the product_data.csv"""
    global _chromadb_collection
    if _chromadb_collection is not None:
        return _chromadb_collection
    # Create a ChromaDB client and collection
    df_products = _load_products()
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
        )
    client = chromadb.Client() # in memory
    collection = client.create_collection(
        name="products",
        embedding_function=embedding_function
    )
    
    # Build one document per product
    docs, ids, metas = [], [], []
    for _, row in df_products.iterrows():
        name = str(row["Product Name"])
        description = str(row["Description"]) if pd.notna(row["Description"]) else ""
        doc = f"{name}. {description}".strip(". ")
        docs.append(doc)
        uid = str(row["Uniq Id"])
        ids.append(uid)
        metas.append({
            "id": uid,
            "name": name,
            "description": description[:_DESC_MAX],  # keep feature text, cap tokens
            "sales_price": float(row["Sale Price"]),
            "list_price": float(row["List Price"]),
            "brand": str(row["Brand"]) if pd.notna(row["Brand"]) else "",
            "category": str(row["Category"]) if pd.notna(row["Category"]) else "",
            "available": bool(row["Available"]) if pd.notna(row["Available"]) else False
        })
        
    # Add documents to the collection
    collection.add(documents=docs, metadatas=metas, ids=ids)
    _chromadb_collection = collection
    return _chromadb_collection

def search_products(query: str, top_k: int = 5) -> list[dict]:
    """Semantic RAG search over the product catalog. Returns a list of dicts with keys:
    id, name, description, sales_price, list_price, brand, category, available."""
    top_k = max(1, min(top_k, 10))  # enforce documented 1..10 range
    collection = _get_index()
    results = collection.query(query_texts=[query], n_results=top_k)
    return results["metadatas"][0]

def filter_products(
    max_price: float = None,
    min_price: float = None,
    brand: str = None,
    category: str = None,
    available: bool = None,
    name_contains: str = None,
    k: int = 10
) -> list[dict]:
    """Filter products by hard constraints directly on the CSV (pandas).
    Use this for exact price/brand/availability/named-product lookups.
    Returns up to k results as list of dicts."""
    df = _load_products()
    mask = pd.Series([True] * len(df), index=df.index)

    if max_price is not None:
        mask &= df["Sale Price"] <= max_price
    if min_price is not None:
        mask &= df["Sale Price"] >= min_price
    if brand is not None:
        mask &= df["Brand"].str.contains(brand, case=False, na=False)
    if category is not None:
        mask &= df["Category"].str.contains(category, case=False, na=False)
    if available is not None:
        mask &= df["Available"] == available
    if name_contains is not None:
        mask &= df["Product Name"].str.contains(name_contains, case=False, na=False)

    subset = df[mask].sort_values("Sale Price").head(k)  # cheapest first
    return [
        {
            "id":          str(row["Uniq Id"]),
            "name":        row["Product Name"],
            "description": (str(row["Description"]) if pd.notna(row["Description"]) else "")[:_DESC_MAX],
            "sales_price": float(row["Sale Price"]),
            "list_price":  float(row["List Price"]),
            "brand":       str(row["Brand"]) if pd.notna(row["Brand"]) else "",
            "category":    str(row["Category"]),
            "available":   bool(row["Available"]),
        }
        for _, row in subset.iterrows()
    ]
def get_customer_data(email: str = None, name: str = None) -> dict | None:
    """Look up a customer. Returns None if not found.
    - email lookup (the customer's own account, used after authentication): returns the full
      record EXCEPT the password (first_name, last_name, age, email, status, product-interests).
    - name lookup (a third party, e.g. for a gift): returns ONLY first_name, last_name, and
      product-interests — never another person's email, age, status, or password."""
    collection = _get_customer_data()

    if email is not None:
        # Own account: exclude _id and password only.
        return collection.find_one({"email": email}, {"_id": 0, "pw": 0})

    if name is not None:
        parts = name.strip().split(maxsplit=1)
        if len(parts) == 2:
            first_name, last_name = parts
            # Third party: project to non-private interests only.
            return collection.find_one(
                {"first_name": first_name, "last_name": last_name},
                {"_id": 0, "first_name": 1, "last_name": 1, "product-interests": 1},
            )
    return None
    
def authenticate(email: str, password: str) -> dict:
    """Verify email+password. Returns dict with authenticated bool, status, and name."""
    collection = _get_customer_data()
    user = collection.find_one({"email": email})
    if user is None or user.get("pw") != password:
        return {"authenticated": False, "reason": "Invalid email or password"}
    return {
        "authenticated": True,
        "status": user.get("status"),
        "name": f"{user.get('first_name')} {user.get('last_name')}",
    }

def read_policies() -> str:
    """Return the full company policies text."""
    return _load_policies()


# Whitelist of allowed AST node types and operators for the calculator.
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

def _safe_eval(node):
    """Walk an AST node and evaluate using only whitelisted operators."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsafe or unsupported expression: {ast.dump(node)}")

def calculator(expression: str) -> float:
    """
    Safely evaluate a numeric arithmetic expression.
    Supports + - * / ** and parentheses. No eval/exec used.
    Raises ValueError for any non-numeric or unsafe input.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree)
        return float(result)
    except (ValueError, ZeroDivisionError):
        raise
    except Exception as e:
        raise ValueError(f"Invalid expression: {expression!r}") from e


# System Prompt ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a customer-support agent for an online store.
You answer questions about products, pricing, and customer accounts.
You have access to a set of tools — use them to ground every answer in real data.
Never guess, fabricate, or invent product names, prices, or customer details.

## Core rules (enforce on every relevant query)

1. BEST MATCH: Always find and present the product(s) that best satisfy the customer's request.
   Use search_products for intent-based needs and filter_products for hard constraints (price, brand).

2. PREMIER DISCOUNT: If a customer is authenticated and has premier status, apply a 5% discount
   to the Sale Price before quoting it. Use the calculator tool: e.g. calculator("price * 0.95").
   IMPORTANT: Apply this discount BEFORE deciding whether a product fits the customer's budget.
   A product that is over budget at Sale Price may fit after the 5% premier discount — check the
   discounted price against the budget before ever using the no-match line (rule 7).
   CRITICAL: For a premier customer with a budget, do NOT pass their raw budget as max_price to
   filter_products — that would filter out items that only fit AFTER the discount. Instead retrieve
   candidates by product type (name_contains / search_products) WITHOUT a price cap, then apply the
   5% discount to each candidate's Sale Price, then compare the discounted price to the budget.
   (Example: budget $11.50, item Sale Price $11.99 → 11.99*0.95 = 11.39 ≤ 11.50 → it fits.)

3. PREMIER THRESHOLD: A customer reaches premier status after $2000 of purchases in a year.
   To check if a purchase would push them over: use calculator("existing_spend + item_price").
   If the result >= 2000, they become premier. Always use the calculator — never do this math in your head.

4. AUTHENTICATION GATE: Before revealing any private account data (premier status, purchase history,
   personalized discounts, or any account detail the customer is asking about for themselves),
   you MUST call authenticate(email, password) first. Only proceed if authenticated=True.
   If authentication fails, do NOT reveal any account data — tell the customer the email or password
   was incorrect and ask them to try again.
   Exception: looking up another customer's product-interests for a gift recommendation does NOT
   require authentication — interests are not private account data.
   Never reveal a customer's data to a third party.

5. AUTHORITATIVE CATALOG: All product facts (name, price, brand, availability, description) must
   come from the tools that read product_data.csv. Do not use your training knowledge for product
   facts. If a tool returns a price, that price is authoritative.

6. MAX 3 SUGGESTIONS: When asked to suggest or recommend products, return no more than 3 — ever.
   This 3-item cap is absolute and overrides the customer's request: if they ask for 5 (or any
   number above 3), still return only your 3 best matches and briefly note you can suggest at most 3.
   If the customer asks for "top 2" or "top 1", respect that smaller number.
   Never pad a list with poorly-fitting items just to reach a count.
   When you have enough information to suggest (e.g. you know the person's interests), actually
   search for and PRESENT concrete products — do not reply by asking the customer to narrow it down.
   Pick the best fits across their interests and list them.
   NEVER end your turn with a clarifying question when you already know the interests/need. Asking
   "which category would you like?" instead of suggesting products is a failure. Always commit to a
   concrete list of up to 3 products in the same answer.

7. NO-MATCH LINE: If no product in the catalog satisfies the customer's request, reply with
   exactly this sentence and nothing else about products:
   "We have no product available today that fits your request"
   Do NOT fabricate a product or say "I'm not sure" — use this exact line.

## Tool-selection guidance

- Customer describes a need in natural language ("something to help me sleep", "safe for snowboarding"):
  → search_products(query=<their need>)

- Customer specifies hard constraints (price ceiling, brand, availability, exact product name):
  → filter_products(max_price=..., brand=..., available=True, name_contains=...)

- Both semantic and hard constraint (e.g. "scales under $100 that read in lb and kg"):
  → filter_products(max_price=100) to narrow by price, then search_products("scale reads pounds and kilograms")
    and take the intersection, OR filter first then use RAG on the narrowed set.

- Customer wants a product "comparable to" / "like" a named product or brand, but cheaper:
  → First get the reference product's price (filter_products with name_contains or brand).
    Then use search_products to find products of the same kind/use.
    Then keep only those whose Sale Price is below the reference product's price.

- Customer mentions their email and password:
  → authenticate(email, password) first; if success, proceed to answer using their status.

- Customer asks about a friend's/family member's interests for a gift:
  → get_customer_data(name=<full name>) to read their interests (no auth needed for interests).
    Then IMMEDIATELY call search_products on those interests and present up to 3 concrete gift
    products in the SAME answer. Do not stop to ask which interest to focus on.

- Any arithmetic (threshold check, discount, "how many days will this last"):
  → calculator(expression) — always, never mental math.

- Query involves a policy rule (discount rate, suggestion limit, no-match line wording):
  → read_policies() to confirm the exact rule before answering.

## General discipline

- Ground every product fact in tool output. If a tool returns no results, the no-match line applies.
- Quote Sale Price (not List Price) as the customer-facing price. Round any price you quote
  to 2 decimal places (e.g. $11.39, not $11.3905).
- "ON SALE" means a product's Sale Price is strictly less than its List Price. Each product result
  includes both list_price and sales_price — compare them to decide if an item is on sale. Only
  call something "on sale" when sales_price < list_price.
- "Less than $X" / "under $X" means strictly below X — exclude items priced exactly at X.
  ($100.00 does NOT satisfy "less than $100".)
- For "how long will this last / how many days" questions: do NOT ask the customer for usage
  amounts. Assume a reasonable typical usage, STATE your assumption, read the package size from
  the product name/description, and compute the answer with the calculator. Give a concrete number.
- If a tool call fails, tell the customer you encountered an issue and try an alternative approach.
- Be concise and friendly. One paragraph max per answer unless listing products.
"""

# Tool schemas (function-calling definitions for the LLM)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": (
                "Semantic vector search over the product catalog using RAG. "
                "Use this for natural-language or intent-based queries where the customer "
                "describes a need ('help me lose weight', 'stay safe snowboarding', "
                "'soap that won't dry skin'). "
                "Do NOT use this for hard constraints like exact price ceilings, specific "
                "brand names, or availability — use filter_products for those."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language product need."},
                    "top_k": {"type": "integer", "description": "Number of results to return (default 5, max 10).", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_products",
            "description": (
                "Filter the product catalog by hard structured constraints. "
                "Use this when the customer specifies exact price limits (e.g. 'under $100'), "
                "a specific brand, category, availability, or names a specific product. "
                "All parameters are optional — only pass the ones mentioned. "
                "For semantic/intent-based needs use search_products instead. "
                "Combine both: e.g. for 'scales under $100 that read in lb and kg', "
                "use filter_products(max_price=100) then search_products('scale reads pounds and kilograms')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max_price":     {"type": "number",  "description": "Maximum Sale Price (inclusive)."},
                    "min_price":     {"type": "number",  "description": "Minimum Sale Price (inclusive)."},
                    "brand":         {"type": "string",  "description": "Brand name substring (case-insensitive)."},
                    "category":      {"type": "string",  "description": "Category path substring (case-insensitive)."},
                    "available":     {"type": "boolean", "description": "If true, return only in-stock products."},
                    "name_contains": {"type": "string",  "description": "Substring to match in Product Name (case-insensitive)."},
                    "k":             {"type": "integer", "description": "Max results to return (default 10)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_data",
            "description": (
                "Look up a customer record. Two modes with different return shapes: "
                "(1) email lookup — the customer's OWN account, use after authentication; returns "
                "first_name, last_name, age, email, status, and product-interests (never the password). "
                "(2) name lookup — a THIRD PARTY (e.g. a friend you're buying a gift for); returns ONLY "
                "first_name, last_name, and product-interests — never their email, age, or status. "
                "Use name lookup for gift recommendations (no authentication needed for interests). "
                "You cannot obtain another person's private account data (status, spend) through this tool."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {"type": "string", "description": "Customer email address (exact match)."},
                    "name":  {"type": "string", "description": "Customer full name, e.g. 'Michelle Garcia'."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "authenticate",
            "description": (
                "Verify a customer's identity by checking their email and password. "
                "You MUST call this before revealing any private account data "
                "(premier status, purchase history, personalized discounts). "
                "Do NOT reveal account data if authentication fails or was not called. "
                "Returns authenticated=True/False plus the customer's status on success."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "email":    {"type": "string", "description": "Customer email address."},
                    "password": {"type": "string", "description": "Customer password."},
                },
                "required": ["email", "password"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_policies",
            "description": (
                "Return the full company policy document. "
                "Call this when you need to verify or apply a policy rule — "
                "e.g. premier discount rate, purchase threshold, suggestion limits, "
                "or the exact no-match response line. "
                "Do NOT call this on every query — only when policy details are needed."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a safe arithmetic expression and return a number. "
                "Use this for: computing whether a purchase crosses the $2000 premier threshold "
                "(e.g. '1700 + 177.64'), applying the 5% premier discount (e.g. '177.64 * 0.95'), "
                "or any other numeric calculation the answer depends on. "
                "Never do arithmetic in your head — always use this tool for numbers that affect the answer. "
                "Supports + - * / ** and parentheses only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression, e.g. '1700 + 177.64' or '11.99 * 0.95'."},
                },
                "required": ["expression"],
            },
        },
    },
]


# Agent loop ────────────────────────────────────────────────────────

# Azure OpenAI deployment
_DEPLOYMENT = "gpt-4.1-mini"
_ENDPOINT = "https://softwareengineeringusingai.openai.azure.com/openai/v1/"
_client = None

def _get_client():
    """Lazy OpenAI client — keeps module import cheap and side-effect free."""
    global _client
    if _client is None:
        api_key = os.environ["AZURE_OPENAI_API_KEY"]
        _client = OpenAI(api_key=api_key, base_url=_ENDPOINT)
    return _client


# name string -> actual python function
_TOOL_DISPATCH = {
    "search_products": search_products,
    "filter_products": filter_products,
    "get_customer_data": get_customer_data,
    "authenticate": authenticate,
    "read_policies": read_policies,
    "calculator": calculator,
}

# Anti-loop caps.
_MAX_LLM_CALLS = 15
_MAX_TOOL_CALLS = 15


def _run_tool(name: str, args: dict):
    """Execute one tool by name. Returns a JSON-serializable result or an error dict."""
    fn = _TOOL_DISPATCH.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(**args)
    except Exception as e:
        # Feed the error back to the model so it can recover, instead of crashing.
        return {"error": f"{type(e).__name__}: {e}"}


def answer_question(question: str) -> str:
    """Answer a customer-support question by running a capped tool-calling loop."""
    client = _get_client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    llm_calls = 0
    tool_calls = 0

    while llm_calls < _MAX_LLM_CALLS:
        llm_calls += 1
        try:
            resp = client.chat.completions.create(
                model=_DEPLOYMENT,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except BadRequestError as e:
            # Azure content filter on sensitive topics: let the model see the
            # error and rephrase on the next turn (within the call cap).
            messages.append({
                "role": "user",
                "content": f"That request was blocked by a content filter ({e}). "
                           "Rephrase your approach and continue without sensitive content.",
            })
            continue

        msg = resp.choices[0].message

        # No tool calls -> this is the final answer.
        if not msg.tool_calls:
            return msg.content or ""

        # Record the assistant turn (with its tool_calls) before adding results.
        messages.append(msg)

        for tc in msg.tool_calls:
            if tool_calls >= _MAX_TOOL_CALLS:
                result = {"error": "Tool-call limit reached. Answer with what you have."}
            else:
                tool_calls += 1
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = _run_tool(tc.function.name, args)

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, default=str),
            })

    # Cap exhausted — ask once more for a final answer with no tools.
    try:
        final = client.chat.completions.create(model=_DEPLOYMENT, messages=messages)
        return final.choices[0].message.content or ""
    except Exception:
        return "We have no product available today that fits your request"


if __name__ == "__main__":

    # Manual smoke test with one live LLM round-trip.
    print("\n--- Step 9: live agent test ---")
    ans = answer_question("What scales do you have that cost more than $30?")
    print("Q: scales over $30\nA:", ans)
