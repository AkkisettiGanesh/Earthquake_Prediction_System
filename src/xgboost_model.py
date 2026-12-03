import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load corrected dataset
df = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

df["Month"] = pd.to_datetime(df["Month"])

# Sort data
df = df.sort_values(
    ["Month", "Lat_Grid", "Lon_Grid"]
)

# Features
features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

X = df[features]
y = df["Target_Next_Month"]

# Chronological train-test split
train_mask = df["Month"] < "2006-09-01"
test_mask = df["Month"] >= "2006-09-01"

X_train = X[train_mask]
y_train = y[train_mask]

X_test = X[test_mask]
y_test = y[test_mask]

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# Create XGBoost model
model = XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    objective="count:poisson",
    random_state=42,
    n_jobs=-1
)

# Train
print("\nTraining XGBoost Model...")

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nCORRECTED XGBOOST RESULTS")
print("-" * 40)

print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Save model
joblib.dump(model, "models/xgboost_model.pkl")

print("\nXGBoost Model Saved Successfully!")