import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load improved datasets
train = pd.read_csv(
    "dataset/processed/improved_train_data.csv"
)

test = pd.read_csv(
    "dataset/processed/improved_test_data.csv"
)

# Select features
features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago",
    "Current_Month_Count",
    "Rolling_Mean_3",
    "Rolling_Mean_6",
    "Rolling_Mean_12",
    "Month_Number",
    "Month_Sin",
    "Month_Cos"
]

# Prepare training data
X_train = train[features]
y_train = train["Target_Next_Month"]

# Prepare testing data
X_test = test[features]
y_test = test["Target_Next_Month"]

# Create XGBoost model
model = XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    objective="count:poisson",
    random_state=42,
    n_jobs=-1
)

# Train model
print("Training Improved XGBoost Model...")

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\nIMPROVED XGBOOST RESULTS")
print("-" * 40)

print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Save model
joblib.dump(
    model,
    "models/improved_xgboost_model.pkl"
)

print("\nImproved XGBoost Model Saved Successfully!")