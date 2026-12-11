from transformers import pipeline

from intent_extraction import (
    TEXT_FILE,
    load_text_file,
    create_chunks,
    create_vector_collection,
    extract_intent,
)
from query_tools import (
    top_products,
    top_customers,
    top_countries,
    total_sales,
    count_cancellations,
    product_sales,
)

REFUSAL = (
    "Sorry, I can only answer questions about sales, revenue, orders and cancellations "
    "in the online retail data. I cannot answer questions about profit, forecasts, "
    "customer names or product categories, and I cannot change the data. "
    "Try changing the wording or spelling if you believe i can answer the question."
)
NO_DATA = "I could not find any sales matching that question. Check the country, month, year or product name and try again."


def run_tool(intent):
    """Run the selected tool and return the result. Returns None for unsupported questions."""

    tool = intent.get("tool")
    metric = intent.get("metric")
    limit = intent.get("limit")
    country = intent.get("country")
    month = intent.get("month")
    year = intent.get("year")

    if tool == "top_products":
        return top_products(metric, limit, country, month, year)

    if tool == "top_customers":
        return top_customers(metric, limit, country, month, year)

    if tool == "top_countries":
        return top_countries(metric, limit, month, year)

    if tool == "total_sales":
        return total_sales(metric, country, month, year)

    if tool == "count_cancellations":
        return count_cancellations(country, month, year)

    if tool == "product_sales":
        return product_sales(metric, intent.get("product_name"), country, month, year)

    return None


def build_answer_prompt(query, intent, result):
    """Combine the question, the search that was used and the database result into one prompt."""

    return f"""
You are an assistant for a retail sales database. Write a short structured answer to the question using only the database result below. 
Use £ for revenue if relevant and do not add any information that is not in the result. 
For lists, each row is (name, value).

Question: {query}
Search used: {intent}
Database result: {result}

Answer:
"""


def write_answer(generator, query, intent, result):
    """Let the LLM write the final answer from the database result."""

    prompt = build_answer_prompt(query, intent, result)
    response = generator(prompt, max_new_tokens=500, do_sample=False, return_full_text=False)

    return response[0]["generated_text"].strip()


def answer_question(generator, model, collection, query):
    """Full flow: question -> intent -> database result -> written answer."""

    intent = extract_intent(generator, model, collection, query)

    result = run_tool(intent)

    if result is None:
        return REFUSAL

    if not result and intent.get("tool") != "count_cancellations":
        return NO_DATA

    return write_answer(generator, query, intent, result)


if __name__ == "__main__":
    # Load the model and build the vector database once
    generator = pipeline(
        "text-generation",
        model="Qwen/Qwen3-4B-Instruct-2507",
        device_map="auto"
    )
    text = load_text_file(TEXT_FILE)
    chunks = create_chunks(text)
    model, collection = create_vector_collection(chunks)

    print("Ask a question about the sales data. Type 'q' to exit.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        print(answer_question(generator, model, collection, question))