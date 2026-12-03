import pandas as pd
import numpy as np
import joblib
import os

from itertools import product
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

# ------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------

data = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

data["Month"] = pd.to_datetime(data["Month"])

data = data.sort_values(
    ["Month", "Lat_Grid", "Lon_Grid"]
).reset_index(drop=True)

print("\nDATASET INFORMATION")
print("----------------------------------------")

print("Total Records:", len(data))
print("Unique Months:", data["Month"].nunique())
print("Unique Grids:", data.groupby(
    ["Lat_Grid", "Lon_Grid"]
).ngroups)


# ------------------------------------------
# 2. FEATURES AND TARGET
# ------------------------------------------

features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

data["Activity"] = (
    data["Target_Next_Month"] > 0
).astype(int)

months = sorted(data["Month"].unique())


# ------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# ------------------------------------------

# First 420 months: Training
# Next 60 months: Validation
# Remaining months: Final Testing

train_months = months[:420]
validation_months = months[420:480]
test_months = months[480:]

train_data = data[
    data["Month"].isin(train_months)
]

validation_data = data[
    data["Month"].isin(validation_months)
]

test_data = data[
    data["Month"].isin(test_months)
]

X_train = train_data[features]
y_train = train_data["Activity"]

X_val = validation_data[features]
y_val = validation_data["Activity"]

X_test = test_data[features]
y_test = test_data["Activity"]

print("\nDATA SPLIT")
print("----------------------------------------")

print("Training Records:", len(train_data))
print("Validation Records:", len(validation_data))
print("Testing Records:", len(test_data))


# ------------------------------------------
# 4. HYPERPARAMETER OPTIMIZATION
# ------------------------------------------

print("\nSTARTING HYPERPARAMETER OPTIMIZATION")
print("----------------------------------------")

positive = (y_train == 1).sum()
negative = (y_train == 0).sum()

class_ratio = negative / positive

best_model = None
best_ap = -1
best_parameters = None

parameter_combinations = product(
    [200, 300],
    [3, 4, 5],
    [0.03, 0.05],
    [0.5, 1.0]
)

for n_estimators, max_depth, learning_rate, weight_factor in parameter_combinations:

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        scale_pos_weight=class_ratio * weight_factor,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    ap = average_precision_score(
        y_val, probabilities
    )

    print(
        "Estimators:", n_estimators,
        "| Depth:", max_depth,
        "| Learning Rate:", learning_rate,
        "| Weight Factor:", weight_factor,
        "| Validation AP:", round(ap, 4)
    )

    if ap > best_ap:

        best_ap = ap
        best_model = model

        best_parameters = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "weight_factor": weight_factor
        }


# ------------------------------------------
# 5. VALIDATION THRESHOLD OPTIMIZATION
# ------------------------------------------

print("\nBEST PARAMETERS")
print("----------------------------------------")

print(best_parameters)

print("Best Validation Average Precision:", round(best_ap, 4))

validation_probabilities = (
    best_model.predict_proba(X_val)[:, 1]
)

best_threshold = 0.5
best_f1 = -1

for threshold in np.arange(0.05, 0.96, 0.05):

    predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    score = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    if score > best_f1:

        best_f1 = score
        best_threshold = threshold

print("\nBEST VALIDATION THRESHOLD")
print("----------------------------------------")

print("Threshold:", round(best_threshold, 2))
print("Validation F1:", round(best_f1, 4))


# ------------------------------------------
# 6. TRAIN FINAL MODEL
# ------------------------------------------

print("\nTRAINING FINAL MODEL")
print("----------------------------------------")

final_train_data = data[
    data["Month"] < test_months[0]
]

X_final_train = final_train_data[features]
y_final_train = final_train_data["Activity"]

final_positive = (y_final_train == 1).sum()
final_negative = (y_final_train == 0).sum()

final_class_ratio = final_negative / final_positive

final_model = XGBClassifier(
    n_estimators=best_parameters["n_estimators"],
    max_depth=best_parameters["max_depth"],
    learning_rate=best_parameters["learning_rate"],
    scale_pos_weight=(
        final_class_ratio * best_parameters["weight_factor"]
    ),
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

final_model.fit(
    X_final_train,
    y_final_train
)


# ------------------------------------------
# 7. FINAL TEST EVALUATION
# ------------------------------------------

test_probabilities = (
    final_model.predict_proba(X_test)[:, 1]
)

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nOPTIMIZED XGBOOST FINAL RESULTS")
print("----------------------------------------")

print("Testing Records:", len(y_test))

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Precision:",
    round(
        precision_score(
            y_test, test_predictions, zero_division=0
        ), 4
    )
)

print(
    "Recall:",
    round(
        recall_score(
            y_test, test_predictions, zero_division=0
        ), 4
    )
)

print(
    "F1 Score:",
    round(
        f1_score(
            y_test, test_predictions, zero_division=0
        ), 4
    )
)

print(
    "Average Precision:",
    round(
        average_precision_score(
            y_test, test_probabilities
        ), 4
    )
)

print(
    "ROC-AUC:",
    round(
        roc_auc_score(
            y_test, test_probabilities
        ), 4
    )
)

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(y_test, test_predictions)
)


# ------------------------------------------
# 8. SAVE OPTIMIZED MODEL
# ------------------------------------------

os.makedirs("models", exist_ok=True)

model_package = {
    "model": final_model,
    "threshold": best_threshold,
    "features": features,
    "parameters": best_parameters
}

joblib.dump(
    model_package,
    "models/optimized_xgboost_classifier.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY!")
print(
    "models/optimized_xgboost_classifier.pkl"
)

print("\nEXPERIMENT 1 COMPLETED!")