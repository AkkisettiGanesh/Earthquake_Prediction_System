import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Load trained XGBoost model
model = joblib.load("models/xgboost_model.pkl")

# Feature names
features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

# Get feature importance
importance = model.feature_importances_

# Create dataframe
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nXGBOOST FEATURE IMPORTANCE")
print("-" * 40)

print(importance_df)

# Plot graph
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.title("XGBoost Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig("visualizations/feature_importance.png")

plt.show()

print("\nFeature importance analysis completed!")