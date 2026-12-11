import sqlite3

DB_FILE = "data/online_retail.db"

# A sale has a positive quantity, a price above 0 and an invoice that does not start with C
SALE_FILTER = "Quantity > 0 AND UnitPrice > 0 AND InvoiceNo NOT LIKE 'C%'"

# Used when the question does not say how many results it wants
DEFAULT_LIMIT = 5


def run_query(sql, params):
    """Run a read-only query and return the rows as a list of tuples."""

    # mode=ro opens the database read-only, so nothing can be changed even by mistake
    conn = sqlite3.connect(f"file:{DB_FILE}?mode=ro", uri=True)
    rows = conn.execute(sql, params).fetchall()
    conn.close()

    return rows


def get_value_sql(metric):
    """Return the SQL expression for the chosen metric. Quantity is the default."""

    if metric == "revenue":
        return "ROUND(SUM(Quantity * UnitPrice), 2)"
    if metric == "orders":
        return "COUNT(DISTINCT InvoiceNo)"
    return "SUM(Quantity)"


def get_filters(country, month, year):
    """Return the WHERE conditions for the filters that are used"""

    conditions = ""
    params = []

    if country:
        conditions += " AND Country = ?"
        params.append(country)
    if month:
        conditions += " AND CAST(strftime('%m', InvoiceDate) AS INTEGER) = ?"
        params.append(month)
    if year:
        conditions += " AND CAST(strftime('%Y', InvoiceDate) AS INTEGER) = ?"
        params.append(year)

    return conditions, params


def top_products(metric, limit, country=None, month=None, year=None):
    """Best selling products ranked by quantity, revenue or orders."""

    limit = limit or DEFAULT_LIMIT

    value = get_value_sql(metric)
    conditions, params = get_filters(country, month, year)

    # Group by StockCode because some products have several descriptions
    sql = f"""
        SELECT MAX(Description_clean) AS name, {value} AS value
        FROM sales
        WHERE {SALE_FILTER}
        {conditions}
        GROUP BY StockCode
        ORDER BY value DESC
        LIMIT ?
    """
    return run_query(sql, params + [limit])


def top_customers(metric, limit, country=None, month=None, year=None):
    """Highest spending/most frequent customers. Rows without a CustomerID are left out."""

    metric = metric or "revenue"
    limit = limit or DEFAULT_LIMIT

    value = get_value_sql(metric)
    conditions, params = get_filters(country, month, year)

    sql = f"""
        SELECT CustomerID AS name, {value} AS value
        FROM sales
        WHERE {SALE_FILTER}
        AND CustomerID IS NOT NULL
        {conditions}
        GROUP BY CustomerID
        ORDER BY value DESC
        LIMIT ?
    """
    return run_query(sql, params + [limit])


def top_countries(metric, limit, month=None, year=None):
    """Countries ranked by quantity, revenue or orders."""

    metric = metric or "revenue"
    limit = limit or DEFAULT_LIMIT

    value = get_value_sql(metric)
    conditions, params = get_filters(None, month, year)

    sql = f"""
        SELECT Country AS name, {value} AS value
        FROM sales
        WHERE {SALE_FILTER}
        {conditions}
        GROUP BY Country
        ORDER BY value DESC
        LIMIT ?
    """
    return run_query(sql, params + [limit])


def total_sales(metric, country=None, month=None, year=None):
    """One total number of revenue, items sold or number of orders."""

    metric = metric or "revenue"

    value = get_value_sql(metric)
    conditions, params = get_filters(country, month, year)

    sql = f"""
        SELECT {value} AS value
        FROM sales
        WHERE {SALE_FILTER}
        {conditions}
    """
    result = run_query(sql, params)[0][0]

    # SUM returns NULL when no rows match
    return result or 0


def count_cancellations(country=None, month=None, year=None):
    """Number of cancelled invoices (InvoiceNo starting with C)."""

    conditions, params = get_filters(country, month, year)

    sql = f"""
        SELECT COUNT(DISTINCT InvoiceNo) AS value
        FROM sales
        WHERE InvoiceNo LIKE 'C%'
        {conditions}
    """
    return run_query(sql, params)[0][0]


def product_sales(metric, product_name, country=None, month=None, year=None):
    """Sales of one named product. Finds the stock code from the description, then sums all its rows."""

    value = get_value_sql(metric)
    conditions, params = get_filters(country, month, year)

    # A stock code can have several descriptions, so find the code first
    sql = f"""
        SELECT {value} AS value
        FROM sales
        WHERE {SALE_FILTER}
        AND StockCode IN (SELECT StockCode FROM sales WHERE UPPER(Description_clean) LIKE UPPER(?))
        {conditions}
    """
    result = run_query(sql, [f"%{product_name}%"] + params)[0][0]

    return result or 0