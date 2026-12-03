import pandas as pd
import numpy as np
import joblib

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix
)

# Load dataset
data = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

data["Month"] = pd.to_datetime(data["Month"])

# Create target
data["Activity"] = (
    data["Target_Next_Month"] > 0
).astype(int)

# Features
features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

# Chronological test split
train_data = data[data["Month"] < "2006-09-01"].copy()
test_data = data[data["Month"] >= "2006-09-01"].copy()

# Create validation split from training period
validation_start = (
    train_data["Month"].max() - pd.DateOffset(months=120)
)

training = train_data[
    train_data["Month"] < validation_start
]

validation = train_data[
    train_data["Month"] >= validation_start
]

# Prepare validation data
X_train = training[features]
y_train = training["Activity"]

X_val = validation[features]
y_val = validation["Activity"]

# Calculate class weight using training data only
negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

class_weight = negative / positive

# Train model
model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=class_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Validation probabilities
val_probabilities = model.predict_proba(X_val)[:, 1]

# Find best threshold using validation F1
best_threshold = 0.5
best_f1 = 0

for threshold in np.arange(0.10, 0.91, 0.01):

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    score = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("\nVALIDATION RESULTS")
print("----------------------------------------")
print("Best Threshold:", round(best_threshold, 2))
print("Best Validation F1:", round(best_f1, 4))

# Retrain using all historical training data
negative = (train_data["Activity"] == 0).sum()
positive = (train_data["Activity"] == 1).sum()

final_weight = negative / positive

final_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=final_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

final_model.fit(
    train_data[features],
    train_data["Activity"]
)

# Final test predictions
X_test = test_data[features]
y_test = test_data["Activity"]

test_probabilities = final_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# Evaluation
print("\nFINAL TEST RESULTS")
print("----------------------------------------")

print("Accuracy:",
      round(accuracy_score(y_test, test_predictions), 4))

print("Precision:",
      round(precision_score(y_test, test_predictions, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, test_predictions, zero_division=0), 4))

print("F1 Score:",
      round(f1_score(y_test, test_predictions, zero_division=0), 4))

print("Average Precision:",
      round(average_precision_score(y_test, test_probabilities), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, test_probabilities), 4))

print("Balanced Accuracy:",
      round(balanced_accuracy_score(y_test, test_predictions), 4))

print("MCC:",
      round(matthews_corrcoef(y_test, test_predictions), 4))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, test_predictions))

# Save final model
joblib.dump(
    final_model,
    "models/final_xgboost_model.pkl"
)

print("\nFinal XGBoost Model Saved Successfully!")