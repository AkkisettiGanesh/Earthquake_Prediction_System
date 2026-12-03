import os
import numpy as np
import pandas as pd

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

# Chronological split
train_data = data[
    data["Month"] < "2006-09-01"
].copy()

test_data = data[
    data["Month"] >= "2006-09-01"
].copy()

# Validation split
validation_start = (
    train_data["Month"].max()
    - pd.DateOffset(months=120)
)

training = train_data[
    train_data["Month"] < validation_start
]

validation = train_data[
    train_data["Month"] >= validation_start
]

X_train = training[features]
y_train = training["Activity"]

X_val = validation[features]
y_val = validation["Activity"]

X_test = test_data[features]
y_test = test_data["Activity"]

# Calculate class weight from initial training data
negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

base_weight = negative / positive

# Model configurations
models = {
    "Standard XGBoost": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "weight_factor": 1.0
    },

    "Class Imbalance XGBoost": {
        "n_estimators": 200,
        "max_depth": 3,
        "learning_rate": 0.05,
        "weight_factor": 2.0
    }
}

results = []

for model_name, params in models.items():

    print("\nTraining:", model_name)

    class_weight = (
        base_weight * params["weight_factor"]
    )

    # Step 1: Train using initial training period
    validation_model = XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        scale_pos_weight=class_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    validation_model.fit(X_train, y_train)

    # Step 2: Select threshold using validation data
    val_probabilities = validation_model.predict_proba(X_val)[:, 1]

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

    print("Best Validation Threshold:", round(best_threshold, 2))
    print("Best Validation F1:", round(best_f1, 4))

    # Step 3: Recalculate class weight using full training data
    full_negative = (
        train_data["Activity"] == 0
    ).sum()

    full_positive = (
        train_data["Activity"] == 1
    ).sum()

    final_weight = (
        full_negative / full_positive
    ) * params["weight_factor"]

    # Step 4: Retrain using complete historical training data
    final_model = XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        scale_pos_weight=final_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    final_model.fit(
        train_data[features],
        train_data["Activity"]
    )

    # Step 5: Predict future test period
    test_probabilities = final_model.predict_proba(X_test)[:, 1]

    # Evaluate both thresholds
    for threshold in [0.5, best_threshold]:

        predictions = (
            test_probabilities >= threshold
        ).astype(int)

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        results.append({
            "Model": model_name,
            "Threshold": round(threshold, 2),
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "Average Precision": average_precision_score(
                y_test, test_probabilities
            ),
            "ROC-AUC": roc_auc_score(
                y_test, test_probabilities
            ),
            "Balanced Accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "MCC": matthews_corrcoef(
                y_test, predictions
            ),
            "TN": matrix[0, 0],
            "FP": matrix[0, 1],
            "FN": matrix[1, 0],
            "TP": matrix[1, 1]
        })

    print("Final model evaluated successfully!")


# Majority-class baseline
majority_predictions = np.zeros(
    len(y_test),
    dtype=int
)

results.append({
    "Model": "Majority Class Baseline",
    "Threshold": "-",
    "Accuracy": accuracy_score(
        y_test, majority_predictions
    ),
    "Precision": 0,
    "Recall": 0,
    "F1": 0,
    "Average Precision": y_test.mean(),
    "ROC-AUC": 0.5,
    "Balanced Accuracy": balanced_accuracy_score(
        y_test, majority_predictions
    ),
    "MCC": 0,
    "TN": int((y_test == 0).sum()),
    "FP": 0,
    "FN": int((y_test == 1).sum()),
    "TP": 0
})

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Create comparison DataFrame
results_df = pd.DataFrame(results)

# Save report
results_df.to_csv(
    "reports/final_model_comparison_corrected.csv",
    index=False
)

# Display results
print("\nFINAL CORRECTED MODEL COMPARISON")
print("----------------------------------------")

print(
    results_df.round(4).to_string(index=False)
)

print("\nReport saved:")
print("reports/final_model_comparison_corrected.csv")

print("\nCOMPARISON COMPLETED SUCCESSFULLY!")