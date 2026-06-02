from datetime import datetime, timedelta
import os
import sys
from typing import Dict, List, Any
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from numpy import int64
from pydantic import BaseModel
import sqlite3
import logging
from openai import AzureOpenAI
from sentence_transformers import SentenceTransformer
import tiktoken
import numpy as np
import faiss
from contextlib import asynccontextmanager

load_dotenv()
DB_PATH = os.getenv('DATABASE_PATH')
DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
# Initialize the embedding model and vector index for semantic search
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
VECTOR_INDEX: faiss.IndexFlatIP = None
METADATA_STORE: List[Dict[str, Any]] = []

class AskRequest(BaseModel):
    ask:str
    
class AskResponse(BaseModel):
    answer: str
    sql_query: str
    rows: List[Dict[str, Any]]
    
class OrderResponse(BaseModel):
    order_id:str
    customer_id:str
    order_date:str
    amount_usd:float

class OrderStatsResponse(BaseModel):
    total_revenue:float
    avg_order_value:float
    orders_per_day:dict[str, int]
    
class SemanticOrderSearchResponse(BaseModel):
    order_id: str
    customer_id: str
    amount_usd: float
    order_date: str
    score: float
    
# Setup production logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger("api_service")
# Ensure our module logger will emit INFO messages and has a stream handler
logger.setLevel(logging.INFO)
if not logger.handlers:
    stream_hdl = logging.StreamHandler(sys.stdout)
    stream_hdl.setFormatter(logging.Formatter('%(asctime)s - [%(levelname)s] - %(message)s'))
    logger.addHandler(stream_hdl)
logger.propagate = False


ai_client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-05-01-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)
token_encoder = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text: str) -> int:
    """Utility function to count tokens in a given text using the model's tokenizer."""
    return len(token_encoder.encode(text))

def rebuild_vector_index():
    global VECTOR_INDEX, METADATA_STORE # Declare as global to allow reassignment later when the new index is ready
    logger.info("Initiating vector index build sequence...")
    try:
        # Pull the fresh dataset
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT order_id, customer_id, order_date, amount_usd FROM orders")
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            logger.warning("Orders table is empty. Vector index is sitting idle.")
            return

        local_metadata = []
        text_records = []

        # Convert database items into clean, semantic descriptions for the encoder
        for row in rows:
            record_dict = dict(row)
            local_metadata.append(record_dict)
            # Create a human-readable text representation of the order for embedding 
            text_str = f"customer {record_dict['customer_id']}, ${record_dict['amount_usd']} USD, ordered on {record_dict['order_date']}"
            text_records.append(text_str)

        
        embeddings = embedding_model.encode(text_records, convert_to_numpy=True, show_progress_bar=False)
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        
        # Build a new FAISS index with the fresh embeddings. We use IndexFlatIP for cosine similarity search.
        new_index = faiss.IndexFlatIP(dimension)
        new_index.add(embeddings)

        # Swap the global index and metadata store with the new ones atomically to
        # ensure thread safety and zero downtime.
        VECTOR_INDEX = new_index
        METADATA_STORE = local_metadata
        logger.info(f"Vector index successfully swapped. Total records: {new_index.ntotal}")

    except Exception as e:
        logger.error(f"Error occured during vector index update: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing system indexes...")
    rebuild_vector_index()
    yield
    logger.info("application shutdown complete.")
    
app = FastAPI(
    title="Orders API",
    description="API for retrieving order information from the database",
    version="1.0.0",
    lifespan=lifespan
)

def get_db_connection() -> sqlite3.Connection:
    """Helper function to establish a connection to the SQLite database."""
    try:
        conn = sqlite3.connect(DB_PATH)
        # return dict-like rows for easier access
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error as exc:
        logger.error(f"Failed to bind to target database context: {exc}")
        raise HTTPException(status_code=500, detail="Database cluster unreachable.")
    
@app.get("/orders/semantic_search", response_model=List[SemanticOrderSearchResponse], tags=["AI Copilot"])
def semantic_order_search(q: str = Query(..., description="Semantic search query"), top_k: int = Query(5, ge=1)):
    global VECTOR_INDEX, METADATA_STORE
    
    # Lazy initialize if the background index hasn't run yet
    if VECTOR_INDEX is None or not METADATA_STORE:
        rebuild_vector_index()
        if VECTOR_INDEX is None:
            raise HTTPException(status_code=503, detail="Vector search engine is offline or building.")

    try:
        # Embed the user's incoming search phrase using the exact same local model weights
        query_vector = embedding_model.encode([q.strip()], convert_to_numpy=True)
        faiss.normalize_L2(query_vector)

        # Query our in-memory matrix for the closest cosine math neighbors
        scores, indices = VECTOR_INDEX.search(query_vector, top_k)
        
        search_payload = []
        for match_idx, similarity_score in zip(indices[0], scores[0]):
            if match_idx == -1:
                continue # FAISS uses -1 as padding if requested top_k is larger than database size
                
            record_metadata = METADATA_STORE[match_idx]
            search_payload.append(SemanticOrderSearchResponse(
                order_id=str(record_metadata["order_id"]),
                customer_id=str(record_metadata["customer_id"]),
                amount_usd=float(record_metadata["amount_usd"]),
                order_date=str(record_metadata["order_date"]),
                score=float(similarity_score)
            ))
            
        return search_payload
    except Exception as exc:
        logger.error(f"Semantic search operation failed: {exc}")
        raise HTTPException(status_code=500, detail="Matrix similarity processing encountered a system exception.")
    
@app.post("/orders/ask", response_model=AskResponse, tags=["AI Copilot"])
def ask_orders(request: AskRequest):
    user_question = request.ask.strip()
    logger.info(f"Received Natural Language Question: '{user_question}'")

    schema_context = """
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


   
    prompt_tokens = count_tokens(schema_context) + count_tokens(user_question)
    
    response = ai_client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": schema_context},
            {"role": "user", "content": user_question}
        ],
        temperature=0.0  # Keep it zero for strict, deterministic code generation
    )
    
    generated_output = response.choices[0].message.content.strip()
    completion_tokens = count_tokens(generated_output)
    
    logger.info(f"Pass 1 Token Usage Prompt: {prompt_tokens} | Completion: {completion_tokens}")
    logger.info(f"Pass 1 Raw Generated SQL: {generated_output}")

    if "UNSUPPORTED_SCHEMA" in generated_output:
        raise HTTPException(
            status_code=400,
            detail="This question cannot be answered using the available orders database schema."
        )

    # Clean up any accidental    uv run uvicorn app:app --reload --port 8000 markdown formatting if the model slipped up
    sql_query = generated_output.replace("```sql", "").replace("```", "").strip()

    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute(sql_query)
        rows = cursor.fetchall()
        conn.close()

        # If it succeeds, format the final response!
        results = [dict(row) for row in rows]
        natural_lang_answer = f"Total revenue: ${sum(r.get('amount_usd', 0) for r in results):,.2f} ({len(results)} orders)"
        
        return AskResponse(answer=natural_lang_answer, sql_query=sql_query, rows=results)

    except (sqlite3.Error, Exception) as db_error:
        # --- PASS 2: The Self-Healing Retry Loop ---
        logger.warning(f"SQL Execution failed: {db_error}. Launching self-healing loop...")

        retry_prompt = f"""
        {schema_context}

        CRITICAL ERROR: The SQL query you generated generated a runtime error.
        Attempted Query: {sql_query}
        Database Error Message: {str(db_error)}

        Task: Analyze the error message, correct your mistake, and output a corrected, valid SQLite query.
        """

        try:
            retry_prompt_tokens = count_tokens(retry_prompt) + count_tokens(user_question)
            
            retry_response = ai_client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": retry_prompt},
                    {"role": "user", "content": user_question}
                ],
                temperature=0.0
            )
            
            query_output = retry_response.choices[0].message.content.strip()
            retry_completion_tokens = count_tokens(query_output)
            
            logger.info(f"Pass 2 Token Usage -> Prompt: {retry_prompt_tokens} | Completion: {retry_completion_tokens}")
            
            fixed_query_output = query_output.replace("```", "").strip()
            logger.info(f"Self-Healed Fixed SQL: {fixed_query_output}")

            # Run the corrected SQL
            conn = get_db_connection()
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(fixed_query_output)
            rows = cursor.fetchall()
            conn.close()

            results = [dict(row) for row in rows]
            natural_lang_answer = f"Self-healing successful. Total revenue: ${sum(r.get('amount_usd', 0) for r in results):,.2f} ({len(results)} orders)"
            
            return AskResponse(answer=natural_lang_answer, sql_query=fixed_query_output, rows=results)

        except Exception as final_fault:
            logger.error(f"Self-healing failed completely: {final_fault}")
            raise HTTPException(
                status_code=400,
                detail=f"The AI generated an invalid query that could not be self-healed: {str(final_fault)}"
            )

@app.get("/orders/customer/{customer_id}", response_model=list[OrderResponse])
def get_orders_by_customer(customer_id: str):
    """Retrieve all orders for a specific customer."""
    print(f"Received request for customer_id: '{customer_id}'")  # Debug log to check incoming customer_id
    conn = get_db_connection()
    logger.info(f"Query request for customer_id={customer_id}")
    try:
        cursor = conn.cursor()
        customer_id = customer_id.strip() # remove leading/trailing whitespace
        cursor.execute("SELECT order_id, customer_id, order_date, amount_usd FROM orders WHERE customer_id = ?", (customer_id,))
        orders = cursor.fetchall()

        if orders:
            print(orders[0])

        return [OrderResponse(**order) for order in orders]
    except sqlite3.Error as exc:
        logger.error(f"Error occurred while fetching orders for customer {customer_id}: {exc}")
        raise HTTPException(status_code=500, detail="Failed to retrieve orders.")
    finally:
        conn.close()

@app.get("/orders/stats", response_model=OrderStatsResponse, tags=["Analytics"])
def get_order_aggregations():
    """Computes global operational metrics across all registered rows on demand."""
    logger.info("Computing global real-time aggregated metrics report.")
    
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        
        # Fetch total revenue and average order value
        cursor.execute("SELECT SUM(amount_usd) as total, AVG(amount_usd) as average FROM orders")
        base_stats = cursor.fetchone()
        
        total_revenue = base_stats["total"] if base_stats["total"] is not None else 0.0
        avg_order_value = base_stats["average"] if base_stats["average"] is not None else 0.0
        
        #fetch count of orders per day
        cursor.execute("SELECT order_date, COUNT(*) as record_count FROM orders GROUP BY order_date ORDER BY order_date DESC")
        daily_rows = cursor.fetchall()
        
        orders_per_day = {row["order_date"]: row["record_count"] for row in daily_rows}
        
        return OrderStatsResponse(
            total_revenue=round(total_revenue, 2),
            avg_order_value=round(avg_order_value, 2),
            orders_per_day=orders_per_day
        )
    finally:
        conn.close()
        

@app.get("/orders/recent", response_model=List[OrderResponse], tags=["Queries"])
def get_recent_orders(days: int = Query(default=1)):
    """
    Fetches last N days' worth of orders.
    """
    logger.info(f"Query request issued for recent orders. Rolling Window Lookback: Days={days}")
    
    # Target window parsing based on active datetime calculations
    current_date = datetime.now()
    windows_start_date = (current_date - timedelta(days=days)).strftime("%Y-%m-%d")
    
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT order_id, customer_id, order_date, amount_usd FROM orders WHERE order_date >= ? ORDER BY order_date DESC",
            (windows_start_date,)
        )
        rows = cursor.fetchall()
        return [OrderResponse(order_id=row["order_id"], customer_id=row["customer_id"], order_date=row["order_date"], amount_usd=row["amount_usd"]) for row in rows]
    finally:
        conn.close()

@app.get("/healthz", tags=["Health Check"])
def health_check():
    """Liveness probe required for automated service orchestration (Kubernetes, AWS ECS)."""
    #just check if  sqllite db file accessible or not
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=503, detail="Database storage node offline.")
    return {"status": "ok"}
