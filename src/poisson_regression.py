import pandas as pd
import numpy as np

from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load corrected dataset
df = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

df["Month"] = pd.to_datetime(df["Month"])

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

# Chronological split
train_mask = df["Month"] < "2006-09-01"
test_mask = df["Month"] >= "2006-09-01"

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]

# Train Poisson Regression
model = PoissonRegressor(max_iter=1000)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nPOISSON REGRESSION RESULTS")
print("-" * 40)

print("Testing Records:", len(X_test))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))