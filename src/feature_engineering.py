import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Convert Date into datetime format
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Extract date-based features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfYear"] = df["Date"].dt.dayofyear

# Extract hour from Time
df["Hour"] = pd.to_datetime(
    df["Time"], format="%H:%M:%S", errors="coerce"
).dt.hour

# Select important ML features
features = [
    "Latitude",
    "Longitude",
    "Depth",
    "Year",
    "Month",
    "Day",
    "DayOfYear",
    "Hour",
    "Magnitude"
]

ml_data = df[features].copy()

# Remove rows with missing selected values
ml_data = ml_data.dropna()

# Save feature-engineered dataset
ml_data.to_csv(
    "dataset/processed/earthquake_features.csv",
    index=False
)

print("\nFEATURE ENGINEERING COMPLETED")
print("-" * 40)

print("Dataset Shape:", ml_data.shape)
print("\nSelected Features:")
print(ml_data.columns.tolist())

print("\nFirst 5 Records:")
print(ml_data.head())

print("\nSaved: dataset/processed/earthquake_features.csv")