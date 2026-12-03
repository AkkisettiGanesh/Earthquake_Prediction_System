import pandas as pd

# Load improved dataset
df = pd.read_csv(
    "dataset/processed/earthquake_ml_improved.csv"
)

# Convert Month
df["Month"] = pd.to_datetime(df["Month"])

# Sort chronologically
df = df.sort_values("Month")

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

target = "Target_Next_Month"

# Keep the same chronological cutoff as the original experiment
cutoff = pd.Timestamp("2006-08-01")

train_data = df[df["Month"] <= cutoff].copy()
test_data = df[df["Month"] > cutoff].copy()

# Prepare X and y
X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

# Save datasets
train_data.to_csv(
    "dataset/processed/improved_train_data.csv",
    index=False
)

test_data.to_csv(
    "dataset/processed/improved_test_data.csv",
    index=False
)

print("\nIMPROVED ML DATA PREPARATION")
print("-" * 40)

print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining period:")
print(train_data["Month"].min(), "to", train_data["Month"].max())

print("\nTesting period:")
print(test_data["Month"].min(), "to", test_data["Month"].max())

print("\nNumber of features:", len(features))

print("\nImproved training and testing datasets saved!")