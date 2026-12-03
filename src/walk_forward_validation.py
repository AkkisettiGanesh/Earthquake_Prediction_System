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

# Get unique months in chronological order
months = sorted(data["Month"].unique())

# Use the first 40 years for initial training
initial_train_months = 480

all_actual = []
all_predictions = []

print("WALK-FORWARD VALIDATION")
print("----------------------------------------")

# Test in blocks of 12 months
for start in range(initial_train_months, len(months), 12):

    test_months = months[start:start + 12]

    if len(test_months) == 0:
        break

    train_data = data[data["Month"] < test_months[0]]
    test_data = data[data["Month"].isin(test_months)]

    model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        objective="count:poisson",
        random_state=42,
        n_jobs=-1
    )

    model.fit(train_data[features], train_data[target])

    predictions = model.predict(test_data[features])

    all_actual.extend(test_data[target])
    all_predictions.extend(predictions)

    print(
        f"Testing: {test_months[0]} to {test_months[-1]} "
        f"| Records: {len(test_data)}"
    )

# Overall evaluation
mae = mean_absolute_error(all_actual, all_predictions)
rmse = np.sqrt(mean_squared_error(all_actual, all_predictions))
r2 = r2_score(all_actual, all_predictions)

print("\nFINAL WALK-FORWARD RESULTS")
print("----------------------------------------")
print("Total Testing Records:", len(all_actual))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))