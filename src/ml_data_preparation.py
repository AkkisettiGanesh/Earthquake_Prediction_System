import pandas as pd

# Load dataset
df = pd.read_csv("dataset/processed/monthly_earthquake_ml.csv")

df["Month"] = pd.to_datetime(df["Month"])

# Sort by month
df = df.sort_values("Month")

# Select input features
features = [
    "Lat_Grid",
    "Lon_Grid",
    "Count_Last_Month",
    "Count_3_Months_Ago",
    "Count_6_Months_Ago",
    "Count_12_Months_Ago"
]

target = "Target_Next_Month"

# Split by unique months
months = sorted(df["Month"].unique())

split_index = int(len(months) * 0.80)

train_months = months[:split_index]
test_months = months[split_index:]

train_data = df[df["Month"].isin(train_months)].copy()
test_data = df[df["Month"].isin(test_months)].copy()

# Prepare X and y
X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

# Save datasets
train_data.to_csv(
    "dataset/processed/train_data.csv", index=False
)

test_data.to_csv(
    "dataset/processed/test_data.csv", index=False
)

print("\nML DATA PREPARATION COMPLETED")
print("-" * 40)

print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining period:")
print(train_months[0], "to", train_months[-1])

print("\nTesting period:")
print(test_months[0], "to", test_months[-1])

print("\nTraining and testing datasets saved successfully!")