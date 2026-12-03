import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

# Load corrected dataset
data = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

data["Month"] = pd.to_datetime(data["Month"])

features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

target = "Target_Next_Month"

months = sorted(data["Month"].unique())

predictions_list = []

# Walk-forward prediction
for start in range(480, len(months), 12):

    test_months = months[start:start + 12]

    train = data[data["Month"] < test_months[0]]
    test = data[data["Month"].isin(test_months)].copy()

    model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        objective="count:poisson",
        random_state=42,
        n_jobs=-1
    )

    model.fit(train[features], train[target])

    test["Actual"] = test[target]
    test["Predicted"] = model.predict(test[features])

    predictions_list.append(
        test[["Actual", "Predicted"]]
    )

results = pd.concat(predictions_list, ignore_index=True)

# Save predictions
results.to_csv(
    "reports/actual_vs_predicted_results.csv",
    index=False
)

# Calculate metrics
mae = mean_absolute_error(
    results["Actual"], results["Predicted"]
)

print("ACTUAL VS PREDICTED ANALYSIS")
print("----------------------------------------")
print("Total Records:", len(results))
print("MAE:", round(mae, 4))
print("Actual Mean:", round(results["Actual"].mean(), 4))
print("Predicted Mean:", round(results["Predicted"].mean(), 4))

# Scatter plot
plt.figure(figsize=(8, 6))

plt.scatter(
    results["Actual"],
    results["Predicted"],
    alpha=0.4
)

maximum = max(
    results["Actual"].max(),
    results["Predicted"].max()
)

plt.plot([0, maximum], [0, maximum], linestyle="--")

plt.xlabel("Actual Earthquake Count")
plt.ylabel("Predicted Earthquake Count")
plt.title("Actual vs Predicted Earthquake Counts")

plt.tight_layout()
plt.savefig(
    "visualizations/actual_vs_predicted_scatter.png"
)

plt.show()

print("\nAnalysis completed successfully!")