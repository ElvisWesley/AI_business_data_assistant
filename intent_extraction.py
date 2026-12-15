import json

import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline


TEXT_FILE = "data/Business_RAG.txt"

ALLOWED_TOOLS = ["top_products", "top_customers", "top_countries", "total_sales", "count_cancellations", "product_sales", "unsupported"]

def load_text_file(file_path):
    """Load text from a plain text file."""

    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()

def create_chunks(text):
    """
    Split a document into chunks, one per section.

    Sections in the document are separated by a blank line,
    so splitting on "\n\n" keeps each topic together in a single chunk.
    """
    chunks = [chunk.strip() for chunk in text.split("\n\n")]

    # Remove any empty chunks.
    return [chunk for chunk in chunks if chunk]

def create_vector_collection(chunks):
    """Generate embeddings and store the chunks in ChromaDB."""

    model = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")

    # Generate embeddings for all chunks.
    chunk_embeddings = model.encode(chunks).tolist()

    # Create an in-memory ChromaDB client.
    client = chromadb.Client()

    # Create a collection for the support document.
    collection = client.create_collection(name="rag_support_document")

    # Store chunks and their embeddings.
    collection.add(
        documents=chunks,
        embeddings=chunk_embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    return model, collection

def retrieve_chunks(model, collection, query, n_results=2):
    """Retrieve the most relevant chunks for a user query."""

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    return results

def build_intent_prompt(query, retrieved_chunks):
    """Combine context from RAG, query from user, and available tools into one prompt that asks for JSON."""

    context = "\n\n".join(retrieved_chunks)

    return f"""
You are an assistant for a retail sales database. Convert the question into one JSON object.

Available tools:
1. top_products - best selling products
2. top_customers - highest spending customer
3. top_countries - countries ranked by sales
4. total_sales - one total number (revenue, quantity or orders)
5. count_cancellations - number of cancellations, only when the question is about cancellations or returns
6. product_sales - sales of one named product
7. unsupported - anything the other tools cannot answer

JSON keys: tool, metric, limit, country, month, year, product_name
- metric: "quantity" (items sold, "sold the most"), "revenue" (money, turnover) or "orders" (number of orders). null for count_cancellations and unsupported.
- limit: the number in the question, otherwise null
- country: country name exactly as written in the dataset documentation, otherwise null
- month: number from 1 to 12, otherwise null
- year: only if the question names a year. Never guess the year, otherwise null
- product_name: only for product_sales, otherwise null
Use unsupported for profit, costs, forecasts, customer names, product categories, charts, changing data, or anything unrelated to the sales data.

Dataset documentation:
{context}

Examples:
Question: What are the 3 best selling products in Spain in May 2011?
{{"tool": "top_products", "metric": "quantity", "limit": 3, "country": "Spain", "month": 5, "year": 2011, "product_name": null}}

Question: What are the best selling products in Ireland in December?
{{"tool": "top_products", "metric": "quantity", "limit": null, "country": "EIRE", "month": 12, "year": null, "product_name": null}}

Question: How much revenue came from Iceland?
{{"tool": "total_sales", "metric": "revenue", "limit": null, "country": "Iceland", "month": null, "year": null, "product_name": null}}

Question: How many cancellations did we have in Italy in January?
{{"tool": "count_cancellations", "metric": null, "limit": null, "country": "Italy", "month": 1, "year": null, "product_name": null}}

Question: Will our sales increase next year?
{{"tool": "unsupported", "metric": null, "limit": null, "country": null, "month": null, "year": null, "product_name": null}}

Question: How many orders did England place in June?
{{"tool": "total_sales", "metric": "orders", "limit": null, "country": "United Kingdom", "month": 6, "year": null, "product_name": null}}

Question:
{query}

Respond with only the JSON object.
"""


def parse_json(text):
    """Get the JSON object out of the model output. Returns empty brackets if it is not valid JSON."""

    try:
        return json.loads(text[text.index("{"):text.index("}") + 1])
    except ValueError:
        return {}


def extract_intent(generator, model, collection, query):
    """Run RAG + the LLM on one question and return the intent as a dict without null values."""

    results = retrieve_chunks(model, collection, query, n_results=8)
    retrieved_chunks = results["documents"][0]
    prompt = build_intent_prompt(query, retrieved_chunks)
    response = generator(prompt, max_new_tokens=100, do_sample=False, return_full_text=False)
    output = response[0]["generated_text"].strip()

    intent = parse_json(output)
    return {key: value for key, value in intent.items() if value is not None}