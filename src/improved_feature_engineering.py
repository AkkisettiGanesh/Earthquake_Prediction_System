import pandas as pd
import numpy as np

# Load existing monthly ML dataset
df = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml.csv"
)

# Convert Month
df["Month"] = pd.to_datetime(df["Month"])

# Sort records
df = df.sort_values(
    ["Lat_Grid", "Lon_Grid", "Month"]
).copy()

# Group by geographical region
grouped = df.groupby(["Lat_Grid", "Lon_Grid"])

# Current month's earthquake count
df["Current_Month_Count"] = df["Earthquake_Count"]

# Rolling averages (including current month)
df["Rolling_Mean_3"] = grouped["Earthquake_Count"].transform(
    lambda x: x.rolling(3).mean()
)

df["Rolling_Mean_6"] = grouped["Earthquake_Count"].transform(
    lambda x: x.rolling(6).mean()
)

df["Rolling_Mean_12"] = grouped["Earthquake_Count"].transform(
    lambda x: x.rolling(12).mean()
)

# Seasonal features
df["Month_Number"] = df["Month"].dt.month

df["Month_Sin"] = np.sin(
    2 * np.pi * df["Month_Number"] / 12
)

df["Month_Cos"] = np.cos(
    2 * np.pi * df["Month_Number"] / 12
)

# Remove missing values
df = df.dropna()

# Save improved dataset
df.to_csv(
    "dataset/processed/earthquake_ml_improved.csv",
    index=False
)

print("\nIMPROVED FEATURE ENGINEERING COMPLETED")
print("-" * 45)

print("Dataset Shape:", df.shape)

print("\nNew Features:")
print([
    "Current_Month_Count",
    "Rolling_Mean_3",
    "Rolling_Mean_6",
    "Rolling_Mean_12",
    "Month_Number",
    "Month_Sin",
    "Month_Cos"
])

print("\nFirst 5 Records:")
print(df.head())

print("\nSaved: dataset/processed/earthquake_ml_improved.csv")