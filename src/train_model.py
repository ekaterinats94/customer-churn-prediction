"""Train and evaluate a simple customer churn model."""

import argparse
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def evaluate(y_true, predictions, probabilities):
    """Measure predictions on the same held-out customers."""
    # Accuracy is the share of all predictions that are correct.
    # Precision is the share of predicted churners who actually churned.
    # Recall is the share of actual churners that we identified.
    # F1 balances precision and recall using their harmonic mean.
    # ROC-AUC measures how well probabilities rank churners above non-churners.
    # A value of 0.5 indicates chance-level ranking.
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1-score": f1_score(y_true, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
    }


def matrix_table(matrix):
    """Format the confusion matrix for a readable Markdown report."""
    tn, fp, fn, tp = matrix.ravel()
    return (
        "| Actual / predicted | Stayed (0) | Churned (1) |\n"
        "|---|---:|---:|\n"
        f"| Stayed (0) | {tn:,} | {fp:,} |\n"
        f"| Churned (1) | {fn:,} | {tp:,} |"
    )


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=project,
                        help="Folder containing models/ and reports/")
    args = parser.parse_args()

    # Check that both output folders can actually accept files before training.
    # A folder can be visible even when the current process cannot write to it.
    model_dir = args.output_root / "models"
    report_dir = args.output_root / "reports"
    try:
        for folder in (model_dir, report_dir):
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=folder) as test_file:
                test_file.write(b"write check")
    except OSError as exc:
        raise SystemExit(
            f"Cannot write to the output folder {args.output_root}: {exc}\n"
            "Choose a writable folder with --output-root, or run the script "
            "from a local project folder that your terminal can write to."
        ) from exc

    data = pd.read_csv(project / "data" / "telco_churn_cleaned.csv")
    # The target is the answer we want to predict. Yes becomes 1 and No becomes 0.
    y = data["Churn"].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Churn must contain only Yes or No.")

    # Features are the inputs used to predict the target. Exclude the answer,
    # the customer identifier and the two demographic columns from our inputs.
    # The source CSV remains unchanged.
    X = data.drop(columns=["Churn", "customerID", "gender", "SeniorCitizen"])
    if X.isna().any().any():
        raise ValueError("The model inputs contain missing values.")

    # Training data teaches the model. Testing data is kept aside for evaluation.
    # Stratification keeps the proportion of churners similar in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Identify numerical and categorical columns using the training table.
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = X_train.columns.difference(numeric, sort=False).tolist()

    # Scaling puts numerical features on a comparable scale using the training
    # mean and standard deviation. One-hot encoding creates a column per category.
    # Unknown categories in future data are safely ignored by the encoder.
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )

    # Logistic Regression estimates the probability of churn from the inputs.
    # A pipeline runs preprocessing and the model in the same order every time.
    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    # Fit only on training data. Learning from test data would be data leakage,
    # which can make evaluation results look better than they really are.
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # The baseline always predicts the most common training class. It gives us
    # a simple reference point for judging whether the model adds value.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    baseline_probabilities = baseline.predict_proba(X_test)[:, 1]

    model_scores = evaluate(y_test, predictions, probabilities)
    baseline_scores = evaluate(y_test, baseline_predictions, baseline_probabilities)
    model_matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    baseline_matrix = confusion_matrix(y_test, baseline_predictions, labels=[0, 1])

    # Save the whole pipeline so future predictions use the same preprocessing.
    model_path = model_dir / "churn_model.joblib"
    joblib.dump(pipeline, model_path, compress=3)

    # Load our own saved file and check that it gives the same predictions.
    reloaded = joblib.load(model_path)
    if not np.array_equal(reloaded.predict(X_test), predictions):
        raise ValueError("Reloaded pipeline predictions differ.")
    if not np.allclose(reloaded.predict_proba(X_test)[:, 1], probabilities):
        raise ValueError("Reloaded pipeline probabilities differ.")

    score_rows = [
        f"| {name} | {model_scores[name]:.4f} | {baseline_scores[name]:.4f} |"
        for name in model_scores
    ]
    report = [
        "# Logistic Regression evaluation",
        f"Training customers {len(X_train):,}. Testing customers {len(X_test):,}. "
        "The split uses random_state=42 and stratification by Churn.",
        "## Test-set metrics",
        "| Metric | Logistic Regression | Majority baseline |\n"
        "|---|---:|---:|\n" + "\n".join(score_rows),
        "Accuracy is the share of all predictions that are correct. Precision "
        "is the share of predicted churners who actually churned. Recall is the "
        "share of actual churners identified. F1-score balances precision and "
        "recall. ROC-AUC measures ranking across thresholds, with 0.5 indicating "
        "chance-level ranking. Undefined precision or F1 is reported as zero.",
        "## Confusion matrices",
        "A confusion matrix counts correct and incorrect predictions. The "
        "top-right cell is a false alarm and the bottom-left cell is a missed churner.",
        "### Logistic Regression",
        matrix_table(model_matrix),
        "### Majority baseline",
        matrix_table(baseline_matrix),
        "## Method",
        "Churn was mapped from Yes/No to 1/0. customerID, gender and SeniorCitizen "
        "were excluded from inputs. Numerical inputs were scaled and categorical "
        "inputs were one-hot encoded. The pipeline learned both transformations "
        "and Logistic Regression from training data only. The baseline always "
        "predicts the most frequent training class.",
        f"Numerical features {', '.join(numeric)}.\n\n"
        f"Categorical features {', '.join(categorical)}.",
        "## Limitations",
        "This is one random holdout from one dataset. Results may change on newer "
        "customers or in another market. The default classification threshold "
        "is used. Accuracy alone can hide missed churners. No tuning was performed. "
        "Excluding demographic inputs does not guarantee fairness because other "
        "features may be correlated with them. Validate performance and fairness "
        "on appropriate independent data before using this model in practice.",
        f"Software versions: scikit-learn {sklearn.__version__}, "
        f"pandas {pd.__version__}, joblib {joblib.__version__}.",
    ]
    (report_dir / "model_evaluation.md").write_text(
        "\n\n".join(report) + "\n", encoding="utf-8"
    )
    print(f"Training: {len(X_train):,}; testing: {len(X_test):,}")
    print("| Metric | Logistic Regression | Majority baseline |")
    print("|---|---:|---:|")
    print("\n".join(score_rows))
    print("Logistic Regression confusion matrix [rows actual, columns predicted]")
    print(model_matrix)
    print("Majority baseline confusion matrix")
    print(baseline_matrix)
    print(f"Saved and verified pipeline: {model_path}")
    print(f"Saved report: {report_dir / 'model_evaluation.md'}")


if __name__ == "__main__":
    main()
