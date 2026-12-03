"""Load supabase_docs.csv (questions + precomputed embeddings) into your Supabase table.

Usage:
    1. Run supabase_setup.sql in the Supabase SQL Editor.
    2. Fill SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env.
    3. python load_supabase.py            (add --replace to clear the table first)
"""
import ast
import csv
import json
import os
import sys

from dotenv import load_dotenv
from supabase import create_client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "supabase_docs.csv")
BATCH_SIZE = 50


def parse_obj(value: str):
    """Parse a dict/list stored as JSON or as a Python literal."""
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def main() -> None:
    load_dotenv(os.path.join(BASE_DIR, ".env"))
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    table = os.environ.get("SUPABASE_TABLE", "documents2")
    if not url or not key:
        sys.exit("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in .env")

    client = create_client(url, key)

    if "--replace" in sys.argv:
        client.table(table).delete().neq("id", -1).execute()
        print(f"Cleared table '{table}'.")

    csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = [
            {
                "content": row["content"],
                "metadata": parse_obj(row["metadata"]),
                "embedding": parse_obj(row["embedding"]),
            }
            for row in csv.DictReader(f)
        ]

    for i in range(0, len(rows), BATCH_SIZE):
        client.table(table).insert(rows[i : i + BATCH_SIZE]).execute()
        print(f"Inserted {min(i + BATCH_SIZE, len(rows))}/{len(rows)}")

    print(f"Done: {len(rows)} documents loaded into '{table}'.")


if __name__ == "__main__":
    main()
