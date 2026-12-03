import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load corrected dataset
df = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

df["Month"] = pd.to_datetime(df["Month"])

# Same chronological test split as XGBoost
test = df[df["Month"] >= "2006-09-01"].copy()

# Actual values
actual = test["Target_Next_Month"]

# Persistence baseline
predicted = test["Count_Last_Month"]

# Evaluation
mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(mean_squared_error(actual, predicted))

r2 = r2_score(actual, predicted)

print("\nCORRECTED BASELINE MODEL RESULTS")
print("-" * 40)

print("Testing Records:", len(test))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))