# Part 4

## Part 4a — Natural Language Query Layer Documentation

### 1. Model and Provider Choice

* **Provider:** Azure OpenAI Service
* **Model Used:** `gpt-4o-mini` (with an easy config path to upgrade to `gpt-4o` for Production)
* **Justification:** During local engineering development and pipeline prototyping, we deliberately selected `gpt-4o-mini`. This allows us to run hundreds of test cycles and fine-tune code loop at a fraction of the cost. Because the model structure and API interface are completely identical to full `gpt-4o`, it can instantly be upgraded to the more powerful enterprise-tier model in our production environment via a single change in the `cofigmap` configuration - no code rerwrite required.

### 2. System Prompt Template

"""
    You are an expert data assistant translating plain English into SQLite queries.
    Our database has a table named 'orders' with the following schema:
    - order_id (TEXT, PRIMARY KEY)
    - customer_id (TEXT)
    - order_date (TEXT, format YYYY-MM-DD)
    - amount_usd (REAL)

    STRICT RULES:
    1. Output ONLY the raw executable SQL statement.
    2. Do NOT wrap it in markdown formatting (no ```sql or ```).
    3. Only generate SELECT queries.
    4. Reject any INSERT, UPDATE, or DELETE requests.
    5. If the question asks about something we don't have (like product categories, inventory, or shipping tracking), reply with exactly the word: UNSUPPORTED_SCHEMA.
    """

### 3. One example where the retry loop fired: what the bad SQL was, what error it produced, and what the corrected SQL looked like

I tried a couple of times but I could not create find example to trigger any fail to trigger Pass 2 (retry)

## Part 4b — Semantic Order Search (How it Works)

### 1. Why we use a local AI model instead of a cloud API

For the text-to-SQL tool, we use Azure OpenAI's `gpt-4o-mini` because it is a smart and cheap way to handle complex logic. But using a cloud API to turn thousands of individual database rows into search math (embeddings) is a terrible idea. It creates major network lag and would run up a massive, unexpected cloud bill.

Instead, we downloaded an open-source model called `all-MiniLM-L6-v2` that runs directly in our server's memory. It’s tiny (around 90MB), super fast, and surprisingly good at understanding short bits of text like database rows. Because it runs locally on our own machine, updating our search data is completely free, happens instantly, and never has to travel over the internet.

### 2. Picking a vector store: Why we skipped NumPy and chose FAISS

Once you turn text into search vectors, you need a place to save them so you can quickly pull up close matches when someone types a query

**The easy way (NumPy):** We could have written a simple search script using Python's basic NumPy math library. It doesn't require installing any extra software, but it scales terribly. As our database gets bigger, NumPy has to scan through every single row one by one, which eventually makes the search feature feel laggy and slow.
**Our choice (FAISS):** We went with FAISS, a highly optimized search tool built by Facebook. It is written in C++ and runs math lookups near-instantly. By cleaning and matching our data correctly, we get perfect conceptual search results (Cosine Similarity) that can scan through millions of orders without making the user wait.

### 3. Updating the search data without crashing the app

* **The Problem:** Every time our background data pipeline (`etl.py`) dumps new records into the database, we have to rebuild our search index so the new data can be found. If we cleared out the active search index while a user was clicking the "Search" button on the website, the app would instantly crash or show a

## Part 4d — Architectural Extension  **Write-up** (≤ 1 page, required)

## Tenant isolation for the vector index — one shared FAISS index with namespace filtering, or one index per tenant? What are the memory, latency, and data-leakage trade-offs?

Right now, you have an AI feature that lets users search records by meaning (Semantic Search). To make this work, the system turns order data into lists of numbers (embeddings) and stores them in an index file (FAISS) so it can find matches quickly.

When scaling to 50 corporate clients, you have two real choices for how to store these lists:

**Option A: Shared Index**
How it works: You keep one single, massive index file in memory containing data from all 50 companies. To keep them separate, you add a hidden tag on every row, like tenant_id: "Company_A". When someone searches, the code filters out any results that don't match their tag.

The Good: It uses very little server memory and is incredibly cheap to run.

Risk: It is a massive security risk. If a developer makes a single mistake in a line of code or a database query, the system could easily leak Company_A's private financial data to Company_B.

**Option B: One Index Per Tenant**
How it works: You create 50 totally separate, isolated index files. When a user from Company A logs in, the system only loads and searches Company A's specific file.

The Good: It is bulletproof. Because the data is stored in completely different files, it is physically impossible for data to leak between competitors. As a bonus, searching a tiny, isolated file is lightning-fast.

The Bad: It uses more server memory because you are keeping dozens of separate files open at the same time.

**My Preference**:  While dealing with enterprise fianancial data - a leak (the risk mentioned above) can destroy trust and
can cause major business setback. Extra memory is really a small price againt the security.

## LLM backend per tenant — some enterprise customers will require an on-premise model (e.g. a private Llama deployment) rather than a cloud API. Where in the stack does that routing live, and how do you keep the prompt template layer model-agnostic?

Some of your 50 customers will be fine using a cloud API (like Azure OpenAI). But your strict clients (like a bank in Saudi Arabia or a healthcare company in Europe) will demand that their data never leaves private DCs. They will require you to run a private, self-hosted AI model on servers inside their own country.

To handle this smoothly, you need two things:

Rooting requests: To handle this, you position a centralized API gateway layer—such as Azure API Management, AWS API Gateway, or Apigee on GCP—at the absolute perimeter of your network. Acting as an intelligent router, the gateway inspects the incoming request's metadata (such as headers or identity tokens) in real time. If the traffic originates from the Saudi Arabian client, the gateway instantly overrides the default routing paths, redirecting the payload away from the primary US cloud infrastructure and pointing it directly to the private, locally hosted server in Riyadh to satisfy strict data residency requirements.

Keeping the code clean: You don't want to write 50 different versions of your prompt logic just because different clients use different AI providers. Instead, you use a translation layer in your code (a tool like LiteLLM). This acts as a universal adapter. You write your system prompt once, and the adapter automatically formats it perfectly, whether it's talking to a Microsoft cloud or a private local server.

## PII in the NL→SQL pipeline — order data contains customer IDs and amounts. What guardrails do you add before the question and schema reach the LLM, and does your answer change if the LLM is a third-party cloud API vs. on-premise?

When a corporate user logs in and types a question like, "Why did customer John Doe spend $5,000 on order 1001 yesterday?", that text is about to be sent directly to a large language model so it can convert it into code.

If that language model is owned by a third-party cloud provider (like OpenAI or Microsoft), you just sent private customer names and exact financial numbers outside your company's secure walls. In the enterprise world, this is a massive compliance violation.

To fix this, you build a security checkpoint that sits right between the user and the AI.

The Sanitization Conveyor Belt
Before the question ever leaves your application, it passes through an automated scanner. This scanner acts like a digital black marker:

The Scan: It reads the sentence and spots anything that looks like private data (names, IDs, emails, tracking numbers).

The Swap: It strips out the real details and replaces them with generic code words.

Before: "Why did customer John Doe spend $5,000 on order 1001?"

After: "Why did customer [USER_A] spend [MONEY_A] on order [ID_A]?"

The Schema Mask: You do the exact same thing to your database structure. Instead of telling the cloud AI your column names are customer_id and amount_usd, you temporarily rename them to generic codes like column_x and column_y.

The AI model receives a completely anonymous question and a completely anonymous database map. It writes the SQL code using those generic placeholders, sends it back to you, and your system swaps the real names back in locally before showing the user.

Yes, this this changes completely if the AI is on-prem. These guardrails are not required as data never leaves outside client  private DC.

### One specific decision — pick the highest-leverage architectural choice you made above and state the trade-off you accepted

The defining architectural choice of this system is complete physical data isolation per tenant. Every customer receives their own dedicated database file and an isolated vector index.

Trade-off: we traded convenience for security. Managing fifty separate databases and AI models is objectively harder and more expensive than managing one. It requires a lot more DevOps automation, tighter infrastructure pipelines, and higher hosting costs.

Payoff: This is massive. This design gives us a major competitive advantage. It allows us to give enterprise clients an ironclad guarantee that their data is physically segregated, legally compliant, and completely secure from day one.
