# Dataset

This project uses the IBM Telco Customer Churn sample. The data contains
7,043 customer records and 21 columns, including the `Churn` target.

Download the [CSV from IBM's sample repository](https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
and save it as `data/telco_churn.csv`. The cleaning script also supports the
filename `telco_churn.csv.csv`.

The [IBM repository](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d)
lists Apache-2.0 for the repository. Review its [license](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/LICENSE) and any data-specific
notices, and check the terms of your chosen download before redistribution.
The CSV files are excluded from Git by default.

Run `src/clean_data.py` from the project folder to create
`data/telco_churn_cleaned.csv`. The original file is left unchanged.
