import pandas as pd
import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor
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

# Select features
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

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nCORRECTED RANDOM FOREST RESULTS")
print("-" * 40)

print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Save model
joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("\nRandom Forest Model Saved Successfully!")