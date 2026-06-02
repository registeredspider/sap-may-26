import logging
import os
from dotenv import load_dotenv
import sqlite3
import sys
from typing import Any
import argparse
import pandas as pd
from dateutil import parser

from app import rebuild_vector_index

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)

DB_PATH = os.getenv('DATABASE_PATH')
EURO_TO_USD_RATE = 1.1

def drop_rows_with_invalid_order_or_customer_id(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with invalid order_id or customer_id values."""
    df = df.dropna(subset=["order_id", "customer_id"])
    df = df[df["order_id"].astype(str).str.strip() != ""]
    df["order_id"] = df["order_id"].astype(str).str.replace(r'\.0+$', '', regex=True).str.strip()  #remove trailing '.0' from order_id if it was originally numeric 
    df = df[df["customer_id"].astype(str).str.strip() != ""]
    print(df)
    return df

def normalize_date(date_str: Any) -> str | None:
    """Normalize a date string into ISO 8601 format (YYYY-MM-DD)."""
    if pd.isna(date_str):
        logger.warning("Invalid date string, returning None")
        return None

    try:
        date = parser.parse(str(date_str).strip())
        return date.strftime("%Y-%m-%d")
    except (ValueError, TypeError) as exc:
        
        logger.warning(
            "Could not parse date '%s': %s, trying to parse as 28 Feb",
            date_str,
            exc,
        )
        
        #there is an invalid date  which is 29 Feb for non-leap year,
        # see : error  message below
        # Could not parse date '2026-02-29': day is out of range for month: 2026-02-29
        # assuming setting it to 28 Feb of the same year should be acceptable for the purpose of this exercise
        if  "-02-29" in str(date_str) or  "/02/29" in str(date_str):
            date_str = str(date_str).replace("-02-29", "-02-28").replace("/02/29", "/02/28").strip()
            date = parser.parse(str(date_str))
            return date.strftime("%Y-%m-%d")
        else:
            logger.error(
                "Failed to parse date '%s' and it is not a 29 Feb case, returning None",
                date_str,
            )
        return None

def transform_currency_and_amount(row: pd.Series) -> pd.Series:
    """Normalize currency and amount values for a single row."""
    raw_currency = row['currency']
    raw_amount = row['amount']

    if pd.isna(raw_currency) or str(raw_currency).strip() == "":
        logger.warning("Missing currency")
        row['currency'] = 'USD'
    else:
        row['currency'] = str(raw_currency).strip().upper()

    if pd.isna(raw_amount) or str(raw_amount).strip() == "":
        logger.warning("Missing amount")
        row['amount'] = 0.0
    else:
        try:
            row['amount'] = float(raw_amount)
        except (ValueError, TypeError) as exc:
            logger.warning(
                "Invalid amount '%s', setting to 0.0: %s",
                raw_amount,
                exc,
            )
            row['amount'] = 0.0

    if row['currency'].upper() == 'EUR':
        row['amount'] = row['amount'] * EURO_TO_USD_RATE
        row["amount"] = round(row["amount"],2) #round to 2 decimal places after conversion
        row['currency'] = 'USD'
    elif row['currency'].upper() != 'USD':
        logger.warning(
            "Unknown currency '%s', treating as USD",
            row['currency'],
        )
        row['currency'] = 'USD'

    return row

def setup_db(conn: sqlite3.Connection):
    """Set up the database schema if it doesn't exist."""
    query = """
    CREATE TABLE IF NOT EXISTS orders (
        order_id TEXT PRIMARY KEY,
        customer_id TEXT NOT NULL,
        order_date TEXT NOT NULL,
        amount_usd REAL NOT NULL
    );
    """
    with conn:
        conn.execute(query)
    logger.info("Database schema validated and initialized.")
    
    
    
def run_etl(csv_path: str, db_path: str = DB_PATH) -> None:
    """Run the extract-transform-load process for the given CSV path."""
    
    logger.info("Starting ETL process")

    if not os.path.exists(csv_path):
        logger.error("CSV file not found at %s", csv_path)
        sys.exit(1)

    try:
        logger.info("Extracting data from %s", csv_path)
        df = pd.read_csv(csv_path)
        logger.info("Extracted %d records from CSV", len(df))
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        logger.error("Error occurred while extracting data: %s", exc)
        sys.exit(1)

    logger.info("Transforming data")

    initial_count = len(df)
    df = drop_rows_with_invalid_order_or_customer_id(df)
 
    how_many_dropped = initial_count - len(df)

    if how_many_dropped > 0:
        logger.info(
            "Dropped %d records due to missing order_id or customer_id",
            how_many_dropped,
        )

    #transform order_date column to datetime objects for better handling in the database
    df["normalized_date"] = df["order_date"].apply(normalize_date)
    #drop invalid dates after normalization to avoid loading bad data into the database
    df = df.dropna(subset=["normalized_date"])
    #transform currency and amount in one step to avoid multiple iterations over the DataFrame
    
    processed_df = df.apply(transform_currency_and_amount, axis=1)

    logger.info(f"transformation completed successfully, resulting in {len(processed_df)} valid records to load into the database")

    try:
        with sqlite3.connect(db_path) as conn:
            setup_db(conn)
            cursor = conn.cursor()
            upsert_data_query = """
            INSERT INTO orders (order_id, customer_id, order_date, amount_usd)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(order_id) DO UPDATE SET
                customer_id=excluded.customer_id,
                order_date=excluded.order_date,
                amount_usd=excluded.amount_usd;
            """
            db_ready_df = pd.DataFrame({
                'order_id': processed_df['order_id'].astype(str),
                'customer_id': processed_df['customer_id'].astype(str).fillna(''),
                'order_date': processed_df['normalized_date'].astype(str).fillna(''),
                'amount_usd': processed_df['amount'].astype(float).round(2)
            })
            print(db_ready_df)  # Debug log to check the final DataFrame before loading into DB
            records_to_load = db_ready_df.to_records(index=False)
            cursor.executemany(upsert_data_query, [tuple(r) for r in records_to_load])
            conn.commit()
            logger.info(f"Successfully committed and loaded {len(processed_df)} rows into SQLite table 'orders' [DB: {db_path}].")

            #rebuild vector index after loading new data into the database 
            # to make sure the search results are up to date with the latest data
            rebuild_vector_index()
    except sqlite3.Error as exc:
        logger.error("Error occurred while setting up database: %s", exc)
        sys.exit(1)

    logger.info("ETL process completed successfully")



if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="Run ETL process for orders data.")
    argparser.add_argument("action", choices=["load"], help="Action to perform.")
    argparser.add_argument(
        "csv_path",
        type=str,
        help="Path to the input CSV file containing orders data.",
    )
    args = argparser.parse_args()
    if args.action == "load":
        run_etl(args.csv_path)