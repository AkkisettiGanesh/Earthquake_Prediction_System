import pandas as pd

# Load original dataset
original = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml.csv"
)

# Load corrected dataset
corrected = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

# Sort original dataset
original["Month"] = pd.to_datetime(original["Month"])

original = original.sort_values(
    ["Lat_Grid", "Lon_Grid", "Month"]
)

# Calculate expected next-month target
expected = original.groupby(
    ["Lat_Grid", "Lon_Grid"]
)["Earthquake_Count"].shift(-1)

# Remove rows without valid future targets
valid = expected.notna()

# Compare corrected targets with original expected targets
comparison = corrected["Target_Next_Month"].reset_index(drop=True)

expected_values = expected[valid].reset_index(drop=True)

errors = (comparison != expected_values).sum()

print("\nFINAL DATASET VERIFICATION")
print("-" * 40)

print("Corrected Records:", len(corrected))
print("Target Alignment Errors:", errors)
print("Missing Values:", corrected.isnull().sum().sum())
print("Duplicate Records:", corrected.duplicated().sum())

print("\nVerification Completed!")