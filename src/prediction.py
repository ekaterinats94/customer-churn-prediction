"""Helpers for validating customer inputs and using the fitted pipeline."""

import numpy as np
import pandas as pd


def feature_schema(pipeline):
    """Read feature names and categories from the fitted training pipeline."""
    names = list(pipeline.feature_names_in_)
    preprocessing = pipeline.named_steps["preprocessing"]
    columns = {name: list(cols) for name, _, cols in preprocessing.transformers_
               if name in ("numeric", "categorical")}
    categorical = columns["categorical"]
    encoder = preprocessing.named_transformers_["categorical"]
    options = dict(zip(categorical, [list(values) for values in encoder.categories_]))
    return names, columns["numeric"], options


def validate_customer(customer, pipeline):
    """Return one row in training-column order, or explain invalid inputs."""
    names, numeric, categories = feature_schema(pipeline)
    if set(customer) != set(names):
        raise ValueError("Provide exactly the features required by the model.")

    values = dict(customer)
    for name in numeric:
        try:
            value = float(values[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number.") from None
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite, non-negative number.")
        if name == "tenure" and not value.is_integer():
            raise ValueError("Tenure must be a whole number of months.")
        values[name] = int(value) if name == "tenure" else value

    for name, choices in categories.items():
        if values[name] not in choices:
            raise ValueError(f"Choose a known category for {name}.")

    # Service-dependent fields must agree with the selected service.
    if "PhoneService" in values and "MultipleLines" in values:
        no_phone = values["PhoneService"] == "No"
        if no_phone != (values["MultipleLines"] == "No phone service"):
            raise ValueError("Multiple lines must match the phone service selection.")
    if "InternetService" in values:
        no_internet = values["InternetService"] == "No"
        for name in ("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport", "StreamingTV", "StreamingMovies"):
            if name in values and no_internet != (values[name] == "No internet service"):
                raise ValueError(f"{name} must match the internet service selection.")

    return pd.DataFrame([values], columns=names)


def predict_customer(customer, pipeline):
    """Return the fitted model's churn probability and predicted class."""
    row = validate_customer(customer, pipeline)
    classes = list(pipeline.classes_)
    if set(classes) != {0, 1}:
        raise ValueError("The pipeline must have classes 0 and 1.")
    # Select the probability column for class 1, which means churn.
    probability = float(pipeline.predict_proba(row)[0, classes.index(1)])
    prediction = int(pipeline.predict(row)[0])
    return probability, prediction
