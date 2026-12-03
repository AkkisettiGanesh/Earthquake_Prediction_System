import pandas as pd
import numpy as np

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

# Load corrected dataset
data = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

data["Month"] = pd.to_datetime(data["Month"])

# Create classification target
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

X = data[features]
y = data["Activity"]

# Chronological training and testing split
train_data = data[data["Month"] < "2006-09-01"].copy()
test_data = data[data["Month"] >= "2006-09-01"].copy()

# Split training data into training and validation
validation_start = train_data["Month"].max() - pd.DateOffset(months=120)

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

# Calculate class imbalance
negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

base_weight = negative / positive

print("\nCLASS DISTRIBUTION")
print("----------------------------------------")
print("Negative Samples:", negative)
print("Positive Samples:", positive)
print("Base Class Weight:", round(base_weight, 2))

# Parameter combinations
estimators_list = [200, 300]
depth_list = [3, 4, 5]
learning_rates = [0.05, 0.1]
weight_factors = [0.5, 1.0, 1.5, 2.0]

best_ap = 0
best_parameters = None

print("\nSTARTING CLASS IMBALANCE OPTIMIZATION")
print("----------------------------------------")

for estimators in estimators_list:

    for depth in depth_list:

        for learning_rate in learning_rates:

            for weight_factor in weight_factors:

                class_weight = base_weight * weight_factor

                model = XGBClassifier(
                    n_estimators=estimators,
                    max_depth=depth,
                    learning_rate=learning_rate,
                    scale_pos_weight=class_weight,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1
                )

                model.fit(X_train, y_train)

                # Validation predictions
                val_probabilities = model.predict_proba(X_val)[:, 1]

                validation_ap = average_precision_score(
                    y_val,
                    val_probabilities
                )

                print(
                    f"Estimators: {estimators} | "
                    f"Depth: {depth} | "
                    f"Learning Rate: {learning_rate} | "
                    f"Weight Factor: {weight_factor} | "
                    f"Validation AP: {validation_ap:.4f}"
                )

                if validation_ap > best_ap:

                    best_ap = validation_ap

                    best_parameters = {
                        "n_estimators": estimators,
                        "max_depth": depth,
                        "learning_rate": learning_rate,
                        "weight_factor": weight_factor,
                        "scale_pos_weight": class_weight
                    }


# Display best parameters
print("\nBEST PARAMETERS")
print("----------------------------------------")
print(best_parameters)

print("\nBEST VALIDATION AP:", round(best_ap, 4))


# Train final model using selected parameters
final_model = XGBClassifier(
    n_estimators=best_parameters["n_estimators"],
    max_depth=best_parameters["max_depth"],
    learning_rate=best_parameters["learning_rate"],
    scale_pos_weight=best_parameters["scale_pos_weight"],
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

final_model.fit(
    train_data[features],
    train_data["Activity"]
)

# Test predictions
test_probabilities = final_model.predict_proba(X_test)[:, 1]

# Default threshold
threshold = 0.5

test_predictions = (
    test_probabilities >= threshold
).astype(int)

# Evaluation
accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

average_precision = average_precision_score(
    y_test,
    test_probabilities
)

matrix = confusion_matrix(
    y_test,
    test_predictions
)

print("\nFINAL TEST RESULTS")
print("----------------------------------------")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("Average Precision:", round(average_precision, 4))

print("\nCONFUSION MATRIX")
print(matrix)


# Save model
import joblib

joblib.dump(
    final_model,
    "models/class_imbalance_optimized_model.pkl"
)

print("\nOptimized Model Saved Successfully!")