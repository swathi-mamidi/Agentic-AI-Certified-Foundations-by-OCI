"""
=============================================================================
Oracle AI Vector Search Demo  (setup + ingestion + search, from the slides)
=============================================================================
What it does
  1. Loads a small embedding model locally (all-MiniLM-L6-v2 -> 384 numbers)
  2. Connects to an Oracle Database 23ai / Autonomous AI Database
  3. Creates a PRODUCTS table with a VECTOR(384, FLOAT32) column
  4. Turns each product description into an embedding and stores it
  5. Similarity search : natural-language query -> closest products
  6. Combined search   : semantic similarity + a normal SQL WHERE clause
  7. Lets you type your own queries

Prerequisites
  pip install oracledb sentence-transformers python-dotenv

.env file (same folder as this script)
  DB_USER=vector_user
  DB_PASSWORD=your-db-password
  DB_DSN=localhost:1521/FREEPDB1
      (for Autonomous DB use the full TLS connection string from the console)
=============================================================================
"""

import array
import os
import sys
from pathlib import Path

import oracledb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ─── Configuration ──────────────────────────────────────────────────────────
load_dotenv(Path(__file__).resolve().parent / ".env")

DB_USER = os.getenv("DB_USER", "vector_user")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_DSN = os.getenv("DB_DSN", "localhost:1521/FREEPDB1")

if not DB_PASSWORD:
    print("ERROR: Set DB_PASSWORD (and DB_DSN) in your .env file.")
    sys.exit(1)

# ─── 1. Load an embedding model locally ─────────────────────────────────────
# First run downloads ~90 MB. The model outputs 384-dimensional vectors,
# which is why the table column below is VECTOR(384, FLOAT32).
print("Loading embedding model (first run downloads it)...")
model = SentenceTransformer("all-MiniLM-L6-v2")


def to_vector(text: str) -> array.array:
    """Text -> embedding -> Python array('f') (the format python-oracledb needs)."""
    return array.array("f", model.encode(text).tolist())


# ─── 2. Connect to Oracle Database ──────────────────────────────────────────
print(f"Connecting to database as {DB_USER}...")
conn = oracledb.connect(user=DB_USER, password=DB_PASSWORD, dsn=DB_DSN)
print("Connected.\n")

# ─── 3. Create a table with a VECTOR column ─────────────────────────────────
with conn.cursor() as cur:
    try:
        cur.execute("DROP TABLE products PURGE")
    except oracledb.DatabaseError:
        pass  # Table doesn't exist yet - that's fine

    cur.execute("""
        CREATE TABLE products (
            id        NUMBER PRIMARY KEY,
            name      VARCHAR2(200),
            descr     VARCHAR2(4000),
            price     NUMBER,
            category  VARCHAR2(100),
            embedding VECTOR(384, FLOAT32)
        )
    """)

# ─── 4. Insert sample data with embeddings ──────────────────────────────────
products = [
    (1,  "Running Shoes",   "Lightweight trail running shoes with cushioned sole",   89.99,  "Footwear"),
    (2,  "Hiking Boots",    "Waterproof leather hiking boots for mountain terrain",  149.99, "Footwear"),
    (3,  "Tennis Racket",   "Professional carbon fiber tennis racket, 300g",         199.99, "Sports"),
    (4,  "Yoga Mat",        "Non-slip exercise yoga mat, 6mm thick, eco-friendly",   29.99,  "Fitness"),
    (5,  "Basketball",      "Official size indoor-outdoor composite basketball",     34.99,  "Sports"),
    (6,  "Climbing Harness","Adjustable rock climbing safety harness with gear loops", 79.99, "Outdoor"),
    (7,  "Swimming Goggles","Anti-fog UV protection competition swim goggles",       24.99,  "Aquatics"),
    (8,  "Cycling Helmet",  "Aerodynamic road bike helmet with ventilation",         69.99,  "Cycling"),
    (9,  "Camping Tent",    "Two-person waterproof dome tent for backpacking",       129.99, "Outdoor"),
    (10, "Fitness Tracker", "Wrist-worn heart rate and step counter smart band",     49.99,  "Electronics"),
]

with conn.cursor() as cur:
    for pid, name, descr, price, category in products:
        # Generate the embedding from the description text
        vec = to_vector(descr)
        cur.execute(
            "INSERT INTO products (id, name, descr, price, category, embedding) "
            "VALUES (:1, :2, :3, :4, :5, :6)",
            [pid, name, descr, price, category, vec],
        )
conn.commit()
print(f"Inserted {len(products)} products with embeddings.\n")


# ─── 5 & 6. Search helpers ──────────────────────────────────────────────────
def similarity_search(query: str, top_k: int = 3) -> None:
    """Exact similarity search: closest products to a natural-language query."""
    query_vec = to_vector(query)

    print("=" * 60)
    print("  SIMILARITY SEARCH")
    print(f"  Query: '{query}'")
    print("=" * 60)

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT name, descr, price,
                   VECTOR_DISTANCE(embedding, :qvec, COSINE) AS distance
            FROM   products
            ORDER BY VECTOR_DISTANCE(embedding, :qvec, COSINE)
            FETCH FIRST :top_k ROWS ONLY
            """,
            {"qvec": query_vec, "top_k": top_k},
        )
        for name, descr, price, dist in cur:
            print(f"\n  {name} (${price:.2f})")
            print(f"    {descr}")
            print(f"    Cosine Distance: {dist:.4f}")
    print()


def combined_search(query: str, max_price: float, top_k: int = 5) -> None:
    """Semantic search + a normal SQL WHERE clause (Oracle's superpower)."""
    query_vec = to_vector(query)

    print("=" * 60)
    print("  COMBINED VECTOR + RELATIONAL SEARCH")
    print(f"  Query: '{query}' WHERE price < {max_price}")
    print("=" * 60)

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT name, descr, price, category,
                   VECTOR_DISTANCE(embedding, :qvec, COSINE) AS distance
            FROM   products
            WHERE  price < :max_price
            ORDER BY VECTOR_DISTANCE(embedding, :qvec, COSINE)
            FETCH FIRST :top_k ROWS ONLY
            """,
            {"qvec": query_vec, "max_price": max_price, "top_k": top_k},
        )
        for name, descr, price, category, dist in cur:
            print(f"\n  {name} (${price:.2f}) [{category}]")
            print(f"    {descr}")
            print(f"    Cosine Distance: {dist:.4f}")
    print()


# ─── Run the demo queries from the slides ───────────────────────────────────
# Note: no product text contains these words - the match is by MEANING.
similarity_search("gear for exercising at home", top_k=3)
combined_search("protection for water sports", max_price=100, top_k=5)

# ─── Try your own queries ───────────────────────────────────────────────────
print("Try your own! Type a query (or press Enter to quit).")
while True:
    text = input("\nQuery> ").strip()
    if not text:
        break
    similarity_search(text, top_k=3)

conn.close()
print("Done.")