import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load original datasets
train = pd.read_csv("dataset/processed/train_data.csv")
test = pd.read_csv("dataset/processed/test_data.csv")

features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

X_train = train[features]
y_train = train["Target_Next_Month"]

X_test = test[features]
y_test = test["Target_Next_Month"]

# Tuned XGBoost model
model = XGBRegressor(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    objective="count:poisson",
    random_state=42,
    n_jobs=-1
)

print("Training Tuned XGBoost Model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nTUNED XGBOOST RESULTS")
print("-" * 40)

print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

joblib.dump(model, "models/tuned_xgboost_model.pkl")

print("\nTuned XGBoost Model Saved Successfully!")