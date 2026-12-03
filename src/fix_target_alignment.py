import pandas as pd

# Load monthly dataset
df = pd.read_csv("dataset/processed/monthly_earthquake_ml.csv")

# Convert Month
df["Month"] = pd.to_datetime(df["Month"])

# Sort records
df = df.sort_values(
    ["Lat_Grid", "Lon_Grid", "Month"]
)

# Calculate correct next-month target
expected = df.groupby(
    ["Lat_Grid", "Lon_Grid"]
)["Earthquake_Count"].shift(-1)

# Keep only records with valid next-month targets
df = df[expected.notna()].copy()

# Correct target values
df["Target_Next_Month"] = expected[expected.notna()]

# Save corrected dataset
df.to_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv",
    index=False
)

print("TARGET ALIGNMENT FIXED!")
print("Corrected dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())

print("\nSaved successfully!")