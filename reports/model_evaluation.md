# Logistic Regression evaluation

Training customers 5,634. Testing customers 1,409. The split uses random_state=42 and stratification by Churn.

## Test-set metrics

| Metric | Logistic Regression | Majority baseline |
|---|---:|---:|
| Accuracy | 0.8020 | 0.7346 |
| Precision | 0.6498 | 0.0000 |
| Recall | 0.5508 | 0.0000 |
| F1-score | 0.5962 | 0.0000 |
| ROC-AUC | 0.8408 | 0.5000 |

Accuracy is the share of all predictions that are correct. Precision is the share of predicted churners who actually churned. Recall is the share of actual churners identified. F1-score balances precision and recall. ROC-AUC measures ranking across thresholds, with 0.5 indicating chance-level ranking. Undefined precision or F1 is reported as zero.

## Confusion matrices

A confusion matrix counts correct and incorrect predictions. The top-right cell is a false alarm and the bottom-left cell is a missed churner.

### Logistic Regression

| Actual / predicted | Stayed (0) | Churned (1) |
|---|---:|---:|
| Stayed (0) | 924 | 111 |
| Churned (1) | 168 | 206 |

### Majority baseline

| Actual / predicted | Stayed (0) | Churned (1) |
|---|---:|---:|
| Stayed (0) | 1,035 | 0 |
| Churned (1) | 374 | 0 |

## Method

Churn was mapped from Yes/No to 1/0. customerID, gender and SeniorCitizen were excluded from inputs. Numerical inputs were scaled and categorical inputs were one-hot encoded. The pipeline learned both transformations and Logistic Regression from training data only. The baseline always predicts the most frequent training class.

Numerical features tenure, MonthlyCharges, TotalCharges.

Categorical features Partner, Dependents, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod.

## Limitations

This is one random holdout from one dataset. Results may change on newer customers or in another market. The default classification threshold is used. Accuracy alone can hide missed churners. No tuning was performed. Excluding demographic inputs does not guarantee fairness because other features may be correlated with them. Validate performance and fairness on appropriate independent data before using this model in practice.

Software versions: scikit-learn 1.10.0, pandas 3.1.2, joblib 1.6.0.
