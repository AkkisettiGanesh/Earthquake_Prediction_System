import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import mean_absolute_error

# Load test data
test = pd.read_csv("dataset/processed/test_data.csv")

# Select features
features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

X_test = test[features]
y_test = test["Target_Next_Month"]

# Load original XGBoost model
model = joblib.load("models/xgboost_model.pkl")

# Predictions
predictions = model.predict(X_test)

# Calculate residuals
residuals = y_test - predictions

print("\nRESIDUAL ERROR ANALYSIS")
print("-" * 40)

print("Mean Residual:", round(residuals.mean(), 4))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, predictions), 4))
print("Maximum Error:", round(residuals.abs().max(), 4))

# Residual distribution
plt.figure(figsize=(9, 5))
plt.hist(residuals, bins=30, edgecolor="black")
plt.title("XGBoost Residual Error Distribution")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig("visualizations/residual_distribution.png")
plt.show()

# Actual vs predicted
plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions, alpha=0.5)
plt.xlabel("Actual Earthquake Count")
plt.ylabel("Predicted Earthquake Count")
plt.title("Actual vs Predicted Earthquake Activity")
plt.tight_layout()

plt.savefig("visualizations/actual_vs_predicted.png")
plt.show()

print("\nResidual analysis completed successfully!")