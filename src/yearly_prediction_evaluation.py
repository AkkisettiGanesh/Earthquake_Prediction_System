import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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

all_results = []

# Initial training period: 40 years
initial_train_months = 480

# Walk-forward evaluation
for start in range(initial_train_months, len(months), 12):

    test_months = months[start:start + 12]

    train_data = data[data["Month"] < test_months[0]]
    test_data = data[data["Month"].isin(test_months)].copy()

    model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        objective="count:poisson",
        random_state=42,
        n_jobs=-1
    )

    model.fit(train_data[features], train_data[target])

    test_data["Actual"] = test_data[target]
    test_data["Predicted"] = model.predict(test_data[features])

    # Target represents the following month's count
    test_data["Forecast_Year"] = (
        test_data["Month"] + pd.DateOffset(months=1)
    ).dt.year

    all_results.append(
        test_data[["Forecast_Year", "Actual", "Predicted"]]
    )

# Combine predictions
results = pd.concat(all_results, ignore_index=True)

# Calculate yearly performance
print("YEARLY PREDICTION PERFORMANCE")
print("----------------------------------------")

yearly_results = []

for year, group in results.groupby("Forecast_Year"):

    mae = mean_absolute_error(
        group["Actual"], group["Predicted"]
    )

    rmse = np.sqrt(
        mean_squared_error(group["Actual"], group["Predicted"])
    )

    r2 = r2_score(
        group["Actual"], group["Predicted"]
    )

    yearly_results.append({
        "Year": year,
        "Records": len(group),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4)
    })

yearly_df = pd.DataFrame(yearly_results)

print(yearly_df.to_string(index=False))

# Save results
yearly_df.to_csv(
    "reports/yearly_prediction_results.csv",
    index=False
)

print("\nYearly results saved successfully!")