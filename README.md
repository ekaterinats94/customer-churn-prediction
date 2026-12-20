# Customer Churn Prediction & Business Insights

A beginner-friendly telecom analytics project that explores customer churn, trains a Logistic Regression classifier and presents results in a local Streamlit dashboard.

## Business problem

When customers leave a service, the business loses future revenue. This project explores which customer groups have higher observed churn and estimates the probability of churn for a customer profile. Retention ideas should be tested before acting on them. Associations do not establish causation.

## Dataset

The IBM Telco Customer Churn sample contains 7,043 customer records and 21 columns covering account details, services, billing and the `Churn` target. IBM describes the data in its [sample project](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d). The [CSV download](https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) is available from that project. A [Kaggle listing](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) also exists.

The IBM repository lists [Apache-2.0](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/LICENSE) for the repository. Review the license, any data-specific notices and the terms of the distribution you download before redistributing data. Raw and cleaned CSVs are excluded from Git by default.

For a fresh checkout, download the IBM CSV and save it as `data/telco_churn.csv`. The cleaning script also supports `data/telco_churn.csv.csv`. Do not replace an existing original file without checking it.

## Project architecture

```text
app.py                    Streamlit dashboard
data/README.md            Dataset instructions
data/telco_churn.csv       Original CSV, downloaded locally
data/telco_churn_cleaned.csv  Generated cleaned CSV
src/clean_data.py          Cleaning and validation
src/explore_data.py        Initial data inspection
src/visualize_data.py      EDA charts and summary
src/train_model.py         Training, evaluation and model export
src/prediction.py          Input validation and prediction
src/example_profiles.py    Editable dashboard examples
models/churn_model.joblib  Generated fitted pipeline
reports/                   Evaluation and EDA reports, figures
tests/                     Automated prediction checks
```

The CSVs and model are generated or downloaded locally. The dashboard loads the fitted pipeline and never trains it during a session.

## Installation

Use Python 3.12. From the project folder in PowerShell, create a local virtual environment and install the pinned direct dependencies

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The environment is a separate place for this project's libraries. The commands below use its Python directly, so activation is optional.

## Clean, explore and train

After placing the original CSV in `data/`, run

```powershell
.\.venv\Scripts\python.exe src/clean_data.py
.\.venv\Scripts\python.exe src/visualize_data.py
.\.venv\Scripts\python.exe src/train_model.py
```

Cleaning keeps all records and columns. Missing total charges are set to zero only when tenure is zero, based on the working assumption that no charges have accumulated. The script refuses to overwrite an existing cleaned CSV. To check an existing one, use

```powershell
.\.venv\Scripts\python.exe src/clean_data.py --verify-existing
```

Training excludes customer ID, gender and senior-citizen status from inputs. It uses an 80/20 stratified split with seed 42. A pipeline scales numeric inputs, encodes categories and fits Logistic Regression on training data only. Training writes the model and evaluation report and replaces previous generated outputs at those paths. EDA similarly regenerates the report and figures.

## Launch the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the local address printed in the terminal. Press Ctrl+C to stop. The dashboard looks for `models/churn_model.joblib` by default. To use a trusted model stored elsewhere, set `CHURN_MODEL_PATH` to its path in the same terminal before launching. Only load trusted joblib files.

The prediction page offers two editable example profiles. Their probabilities are calculated by the loaded pipeline. The performance page recreates the original test split from the cleaned dataset, so keep its row order unchanged.

## Evaluation results

The held-out test set contained 1,409 customers. Results from the fitted pipeline

| Metric | Logistic Regression | Majority baseline |
|---|---:|---:|
| Accuracy | 0.8020 | 0.7346 |
| Precision | 0.6498 | 0.0000 |
| Recall | 0.5508 | 0.0000 |
| F1-score | 0.5962 | 0.0000 |
| ROC-AUC | 0.8408 | 0.5000 |

The model identified 206 of 374 churners, missed 168 and flagged 111 customers who stayed. See [model evaluation](reports/model_evaluation.md) for the confusion matrices.

## Business findings

Overall, 1,869 of 7,043 customers churned, or 26.5%. Month-to-month customers had a 42.7% observed churn rate, compared with 2.8% for two-year contracts. Customers with 0–12 months of tenure had a 47.4% rate. Fiber optic customers had a 41.9% rate. These patterns can motivate tests of onboarding, service support or renewal conversations.

See [EDA summary](reports/eda_summary.md) for group counts and recommendations. Run the EDA script to generate its PNG figures locally.

## Limitations and future work

The results come from one random split of one sample dataset. The model misses some churners, and probability estimates are uncertain. Demographic exclusion does not guarantee fairness. The analysis does not prove that any feature causes churn. Future work could validate on newer data, examine calibration and fairness, and test retention actions in controlled experiments.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The saved-model integration check runs when a model is available. The other checks validate inputs without training a model.

## Codex assistance

Codex helped create and explain the Python scripts, dashboard, tests and documentation, and assisted with running checks. The project was developed in stages with user review. Review the code, data terms and results before sharing or using the project.
