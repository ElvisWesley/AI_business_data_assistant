import pandas as pd
import sqlite3

df = pd.read_excel("data/Online Retail.xlsx")

#Settings to see all columns
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_rows", 200)
pd.set_option("display.float_format", "{:.2f}".format)

# INSPECT DATASET
print(df.head())
print(df.shape) # 541909 rows and 8 columns
print(df.info())
print(df.describe()) # negative values in quantity and unit price. invoice date range from 1. december 2010 to 9. december 2011. Abnormal vales in quantity and unitprice
print(df.isna().sum()) # 1454 missing descriptions, 135080 missing customerID

#Unique values
print("Unique invoices:", df["InvoiceNo"].nunique())
print("Unique products:", df["StockCode"].nunique())
print("Unique customers:", df["CustomerID"].nunique())
print("Unique countries:", df["Country"].nunique())
print(df["Country"].value_counts().head(38))

#Change to correct datatypes
df["InvoiceNo"] = df["InvoiceNo"].astype("string")
df["StockCode"] = df["StockCode"].astype("string")
df["Description"] = df["Description"].astype("string")
df["CustomerID"] = df["CustomerID"].astype("Int64")

print(df[df["CustomerID"].isna()].sample(20, random_state=22))
print(df[df["Description"].isna()].sample(20, random_state=22)) # looks like all missing description has missing customerID aswell

print("Proportion of missing description with missing customerID: ", df[df["Description"].isna()]["CustomerID"].isna().mean()) # 100% of the missing description rows also has missing customerID
print("Amount of cancellations: ",df["InvoiceNo"].str.startswith("C").sum()) # 9288 cancellations in total

print("Number of transactions with quantity below 0: ", (df["Quantity"] < 0).sum()) # 10624 transactions with negative quantity
print(df[df["Quantity"] < 0].head(10)) # looks like all negative quantities might be cancellations
print("Number of transactions with quantity at exactly 0: ", (df["Quantity"] == 0).sum()) # None
print("Proportion of cancellations with a quantity below 0: ", (df[df["InvoiceNo"].str.startswith("C")]["Quantity"] <= 0).mean()) # all cancellations have a negative quantity, likely because a cancellation puts the products back
print("Proportion of quantities below 0 with a cancellation: ", df[df["Quantity"] <= 0]["InvoiceNo"].str.startswith("C").mean()) # 87% of negative quantities are cancellations
print(df[(df["Quantity"] < 0) & ~df["InvoiceNo"].str.startswith("C", na=False)].sample(20)) #looks like it is stock updates based on descriptions and unit price of 0


print("Number of transactions with price below 0: ", (df["UnitPrice"] < 0).sum()) # Only 2
print(df[df["UnitPrice"] < 0].head()) # both are adjusting bad debt with invoiceNo including an A
print(df[df["InvoiceNo"].str.startswith("A", na=False)].head()) # A means adjust bad debt and the stockcode B means the same
#print(df[df["StockCode"] == "B"].head())
print("Number of transactions with price at exactly 0: ", (df["UnitPrice"] == 0).sum()) #2515
print(df[df["UnitPrice"] == 0].sample(10))
print("Proportion of cancellations with a price at or below 0: ", (df[df["InvoiceNo"].str.startswith("C")]["UnitPrice"] <= 0).mean()) # no cancellations have a price at or below 0

# DUPLICATE ROWS
print("Number of duplicate rows: ", df.duplicated().sum()) # 5268 duplicate rows
print(df[df.duplicated()].sample(20, random_state=22)) # no obvious pattern to the duplicate rows, ordinary transactions, but identical timestamps.
df = df.drop_duplicates() # drop duplicates to remove noise that might ruin the statistics from sql queries

# HANDLING MISSING VALUES
#Missing CustomerID might still be legit transactions. In a real situation I would have asked and figured out if the transactions are legit.
#Since I cannot do that I will assume that they are since they look legit. They also take up about 25% of the whole dataset, so removing them will remove a lot of real transactions.
#Since the customerID is a unique identifier, I won't impute any mean or median, instead I will keep the missingness as it is


#Count how many unique descriptions each product(stockcode) has
description_counts = (
    df.dropna(subset=["Description"])
    .groupby("StockCode")["Description"]
    .nunique()
)

print("Product codes with multiple descriptions:", (description_counts > 1).sum()) # 650 products (from earlier inspection, it looks like workers can write descriptions. An example is a transaction saying "damaged" with a negative quantity, indicating that they removed the products.)

print("Product codes with only one description:", (description_counts == 1).sum())

#the products with only 1 description will be used to fill missing values for those products
valid_codes = description_counts[description_counts == 1].index

# Build product-to-description mapping
description_mapping = (
    df[df["StockCode"].isin(valid_codes)]
    .dropna(subset=["Description"])
    .drop_duplicates("StockCode")
    .set_index("StockCode")["Description"]
)

# Create new column instead of overwriting original
df["Description_clean"] = df["Description"].fillna(df["StockCode"].map(description_mapping))

print("Remaining missing descriptions:", df["Description_clean"].isna().sum())

# Change missing descriptions to "Unknown"
df["Description_clean"] = df["Description_clean"].fillna("Unknown")
print(df.info())


# drop normal description column, only use clean one
df_sql = df.drop(columns=["Description"]).copy()

# Set up SQLite database
conn = sqlite3.connect("data/online_retail.db")
df_sql.to_sql("sales", conn, if_exists="replace", index=False)

# Check that it worked
print(pd.read_sql("SELECT COUNT(*) AS number_of_rows FROM sales", conn))
print(pd.read_sql("SELECT * FROM sales LIMIT 3", conn))
conn.close()