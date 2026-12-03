import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# Load corrected dataset
data = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

data["Month"] = pd.to_datetime(data["Month"])

# Features
features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

# Binary activity target
data["Activity"] = (
    data["Target_Next_Month"] > 0
).astype(int)

months = sorted(data["Month"].unique())

actual_all = []
predicted_all = []
probability_all = []

print("RANDOM FOREST ACTIVITY CLASSIFICATION")
print("----------------------------------------")

# Walk-forward validation
for start in range(480, len(months), 12):

    test_months = months[start:start + 12]

    train = data[data["Month"] < test_months[0]]
    test = data[data["Month"].isin(test_months)]

    X_train = train[features]
    y_train = train["Activity"]

    X_test = test[features]
    y_test = test["Activity"]

    # Handle class imbalance
    positive = (y_train == 1).sum()
    negative = (y_train == 0).sum()

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    actual_all.extend(y_test)
    predicted_all.extend(predictions)
    probability_all.extend(probabilities)

# Convert results into arrays
actual_all = np.array(actual_all)
predicted_all = np.array(predicted_all)
probability_all = np.array(probability_all)

# Evaluation
print("\nCLASSIFICATION RESULTS")
print("----------------------------------------")

print("Testing Records:", len(actual_all))

print("Accuracy:", round(
    accuracy_score(actual_all, predicted_all), 4
))

print("Precision:", round(
    precision_score(actual_all, predicted_all, zero_division=0), 4
))

print("Recall:", round(
    recall_score(actual_all, predicted_all, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(actual_all, predicted_all, zero_division=0), 4
))

print("Average Precision:", round(
    average_precision_score(actual_all, probability_all), 4
))

print("ROC-AUC:", round(
    roc_auc_score(actual_all, probability_all), 4
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(actual_all, predicted_all))

print("\nRandom Forest Classification Completed!")
