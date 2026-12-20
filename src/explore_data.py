"""Explore the customer churn CSV without changing it."""

from pathlib import Path

import pandas as pd


# Find the project folder relative to this script. This lets us run the
# script from any terminal folder.
project_folder = Path(__file__).resolve().parent.parent

# Use the shorter filename after renaming the dataset.
csv_path = project_folder / "data" / "telco_churn.csv"

# Until the rename succeeds, also support the original filename.
if not csv_path.exists():
    csv_path = project_folder / "data" / "telco_churn.csv.csv"

# A DataFrame is a table with rows and columns. Treat a single space as
# missing data too, because TotalCharges may contain blank spaces.
data = pd.read_csv(csv_path, na_values=[" "])

# head() shows the first five rows so we can see what the table looks like.
print("First five rows")
print(data.head().to_string(index=False))

# shape gives two numbers, the number of rows and the number of columns.
rows, columns = data.shape
print(f"\nNumber of rows: {rows}")
print(f"Number of columns: {columns}")

# A data type tells us what kind of value a column contains.
print("\nColumn names and data types")
print(data.dtypes.to_string())

# isna() marks missing values. sum() counts them in each column.
print("\nMissing values by column")
print(data.isna().sum().to_string())

# value_counts() counts how often each answer appears in the Churn column.
# Yes means the customer left; No means the customer stayed.
print("\nCustomer churn counts")
print(data["Churn"].value_counts(dropna=False).to_string())
