"""Editable demonstration inputs for the dashboard.

These illustrative profiles use feature values from the sample data. The
dashboard always asks the fitted pipeline for their predictions.
"""

EXAMPLE_PROFILES = {
    "Higher-risk customer": {
        "Partner": "No",
        "Dependents": "No",
        "tenure": 9,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 83.85,
        "TotalCharges": 790.15,
    },
    "Lower-risk customer": {
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 33,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 19.8,
        "TotalCharges": 641.35,
    },
}
