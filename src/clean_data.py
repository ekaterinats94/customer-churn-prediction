"""Clean the churn data and save a separate CSV file."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    # This optional setting checks an existing output without rewriting it.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()

    # Find the project folder using this script's location.
    project_folder = Path(__file__).resolve().parent.parent
    data_folder = project_folder / "data"

    # Prefer the shorter name. The original file may still have two extensions.
    original_path = data_folder / "telco_churn.csv"
    if not original_path.exists():
        original_path = data_folder / "telco_churn.csv.csv"
    cleaned_path = data_folder / "telco_churn_cleaned.csv"

    # A space in TotalCharges represents a missing value in this dataset.
    data = pd.read_csv(original_path, na_values=[" "])
    original_count = len(data)
    original_churn = data["Churn"].value_counts(dropna=False).sort_index()
    original_identity = data[["customerID", "gender", "SeniorCitizen"]].copy()

    # Remove surrounding spaces and convert charges to numbers.
    # errors="raise" stops the script if an unexpected value cannot be converted.
    charges = data["TotalCharges"].astype("string").str.strip()
    charges = charges.replace("", pd.NA)
    data["TotalCharges"] = pd.to_numeric(charges, errors="raise")

    # Working assumption. A customer with zero months of tenure and missing
    # total charges has not accumulated charges yet. Leave other gaps untouched.
    fill_mask = data["TotalCharges"].isna() & data["tenure"].eq(0)
    filled_count = int(fill_mask.sum())
    data.loc[fill_mask, "TotalCharges"] = 0

    # Check the data before saving. Stop if anything unexpected is found.
    if original_count != 7043 or len(data) != original_count:
        raise ValueError("Expected to preserve all 7,043 customer records.")
    if data.isna().any().any():
        raise ValueError("Missing values remain. Review them before saving.")
    if data.duplicated().any() or data["customerID"].duplicated().any():
        raise ValueError("Duplicate rows or customer IDs found.")
    if not data[["customerID", "gender", "SeniorCitizen"]].equals(original_identity):
        raise ValueError("Customer identity or demographic columns changed.")
    cleaned_churn = data["Churn"].value_counts(dropna=False).sort_index()
    if not cleaned_churn.equals(original_churn):
        raise ValueError("The churn distribution changed.")

    # Write a separate file. Mode "x" prevents overwriting an existing file.
    # index=False avoids adding pandas' row numbers as an extra CSV column.
    if not args.verify_existing:
        data.to_csv(cleaned_path, index=False, mode="x")

    # Read the saved file back to check that it contains the expected data.
    saved = pd.read_csv(cleaned_path)
    # Compare every saved value with the cleaned table. CSV files can change
    # the storage type of a column, so compare values without requiring it.
    pd.testing.assert_frame_equal(data, saved, check_dtype=False, check_exact=False)
    if len(saved) != original_count or list(saved.columns) != list(data.columns):
        raise ValueError("The saved file has an unexpected shape.")
    if saved.isna().any().any() or saved.duplicated().any():
        raise ValueError("The saved file contains missing values or duplicate rows.")
    if saved["customerID"].duplicated().any():
        raise ValueError("The saved file contains duplicate customer IDs.")
    if not saved[["customerID", "gender", "SeniorCitizen"]].equals(original_identity):
        raise ValueError("The saved customer columns changed.")
    if not saved["Churn"].value_counts(dropna=False).sort_index().equals(original_churn):
        raise ValueError("The saved churn distribution changed.")
    if not pd.api.types.is_numeric_dtype(saved["TotalCharges"]):
        raise ValueError("Saved TotalCharges is not numeric.")

    print(f"Source: {original_path}")
    print(f"Saved: {cleaned_path}")
    print(f"Missing charges filled for zero-tenure customers: {filled_count}")
    print(f"Rows: {len(saved)}")
    print(f"Columns: {len(saved.columns)}")
    print(f"Missing values: {int(saved.isna().sum().sum())}")
    print(f"Duplicate rows: {int(saved.duplicated().sum())}")
    print(f"Duplicate customer IDs: {int(saved['customerID'].duplicated().sum())}")
    print("Churn before and after cleaning")
    print(pd.DataFrame({"Before": original_churn, "After": cleaned_churn}))
    print("All checks passed.")


if __name__ == "__main__":
    main()
