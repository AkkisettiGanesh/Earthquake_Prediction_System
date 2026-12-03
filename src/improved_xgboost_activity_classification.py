import pandas as pd
import numpy as np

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
    ["Lat_Grid", "Lon_Grid", "Month"]
).reset_index(drop=True)


# ------------------------------------------
# 2. DATASET VERIFICATION
# ------------------------------------------

print("\nDATASET VERIFICATION")
print("----------------------------------------")

print("Total Records:", len(data))
print("Unique Months:", data["Month"].nunique())

print(
    "Unique Grids:",
    data.groupby(["Lat_Grid", "Lon_Grid"]).ngroups
)

print(
    "Minimum Months Per Grid:",
    data.groupby(["Lat_Grid", "Lon_Grid"])["Month"].nunique().min()
)

print(
    "Maximum Months Per Grid:",
    data.groupby(["Lat_Grid", "Lon_Grid"])["Month"].nunique().max()
)

print(
    "Duplicate Grid-Month Records:",
    data.duplicated(
        ["Lat_Grid", "Lon_Grid", "Month"]
    ).sum()
)


# ------------------------------------------
# 3. SEASONAL FEATURES
# ------------------------------------------

data["Month_Number"] = data["Month"].dt.month

data["Month_Sin"] = np.sin(
    2 * np.pi * data["Month_Number"] / 12
)

data["Month_Cos"] = np.cos(
    2 * np.pi * data["Month_Number"] / 12
)


# ------------------------------------------
# 4. HISTORICAL FEATURES
# ------------------------------------------

group_columns = ["Lat_Grid", "Lon_Grid"]

grouped = data.groupby(group_columns)["Earthquake_Count"]

# Previous month's earthquake count
previous_count = grouped.shift(1)

# Rolling 3-month average
data["Rolling_3_Month"] = (
    data.groupby(group_columns)["Earthquake_Count"]
    .transform(
        lambda x: x.shift(1).rolling(
            3, min_periods=1
        ).mean()
    )
)

# Rolling 6-month average
data["Rolling_6_Month"] = (
    data.groupby(group_columns)["Earthquake_Count"]
    .transform(
        lambda x: x.shift(1).rolling(
            6, min_periods=1
        ).mean()
    )
)

# Rolling 12-month average
data["Rolling_12_Month"] = (
    data.groupby(group_columns)["Earthquake_Count"]
    .transform(
        lambda x: x.shift(1).rolling(
            12, min_periods=1
        ).mean()
    )
)

# Historical activity rate
data["Historical_Activity_Rate"] = (
    data.groupby(group_columns)["Earthquake_Count"]
    .transform(
        lambda x: x.shift(1).gt(0).expanding().mean()
    )
)

# Fill initial missing values
new_features = [
    "Rolling_3_Month",
    "Rolling_6_Month",
    "Rolling_12_Month",
    "Historical_Activity_Rate"
]

data[new_features] = data[new_features].fillna(0)


# ------------------------------------------
# 5. TARGET AND FEATURES
# ------------------------------------------

data["Activity"] = (
    data["Target_Next_Month"] > 0
).astype(int)

features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago",
    "Month_Sin",
    "Month_Cos",
    "Rolling_3_Month",
    "Rolling_6_Month",
    "Rolling_12_Month",
    "Historical_Activity_Rate"
]


# ------------------------------------------
# 6. WALK-FORWARD VALIDATION
# ------------------------------------------

months = sorted(data["Month"].unique())

actual_all = []
predicted_all = []
probability_all = []

print("\nIMPROVED XGBOOST ACTIVITY CLASSIFICATION")
print("----------------------------------------")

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

    if positive == 0 or len(test) == 0:
        continue

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=negative / positive,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    actual_all.extend(y_test)
    predicted_all.extend(predictions)
    probability_all.extend(probabilities)


# ------------------------------------------
# 7. MODEL EVALUATION
# ------------------------------------------

actual_all = np.array(actual_all)
predicted_all = np.array(predicted_all)
probability_all = np.array(probability_all)

print("\nCLASSIFICATION RESULTS")
print("----------------------------------------")

print("Testing Records:", len(actual_all))

print(
    "Accuracy:",
    round(accuracy_score(actual_all, predicted_all), 4)
)

print(
    "Precision:",
    round(
        precision_score(
            actual_all, predicted_all, zero_division=0
        ), 4
    )
)

print(
    "Recall:",
    round(
        recall_score(
            actual_all, predicted_all, zero_division=0
        ), 4
    )
)

print(
    "F1 Score:",
    round(
        f1_score(
            actual_all, predicted_all, zero_division=0
        ), 4
    )
)

print(
    "Average Precision:",
    round(
        average_precision_score(
            actual_all, probability_all
        ), 4
    )
)

print(
    "ROC-AUC:",
    round(
        roc_auc_score(
            actual_all, probability_all
        ), 4
    )
)

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(actual_all, predicted_all)
)

print("\nImproved XGBoost Classification Completed!")