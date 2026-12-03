import pandas as pd

# Load cleaned earthquake dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Convert date
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date", "Latitude", "Longitude"])

# Create monthly periods
df["Month"] = df["Date"].dt.to_period("M")

# Create 5-degree geographical grid
df["Lat_Grid"] = ((df["Latitude"] + 90) // 5).astype(int)
df["Lon_Grid"] = ((df["Longitude"] + 180) // 5).astype(int)

# Count earthquakes in each region per month
monthly = (
    df.groupby(["Lat_Grid", "Lon_Grid", "Month"])
    .size()
    .reset_index(name="Earthquake_Count")
)

# Create complete monthly records for each observed region
all_months = pd.period_range(
    monthly["Month"].min(),
    monthly["Month"].max(),
    freq="M"
)

regions = monthly[["Lat_Grid", "Lon_Grid"]].drop_duplicates()

full_index = pd.MultiIndex.from_product(
    [
        regions.index,
        all_months
    ],
    names=["Region_Index", "Month"]
)

region_list = regions.reset_index(drop=True)

panel = full_index.to_frame(index=False)

panel["Lat_Grid"] = panel["Region_Index"].map(region_list["Lat_Grid"])
panel["Lon_Grid"] = panel["Region_Index"].map(region_list["Lon_Grid"])

panel = panel.drop(columns=["Region_Index"])

# Merge earthquake counts
panel = panel.merge(
    monthly,
    on=["Lat_Grid", "Lon_Grid", "Month"],
    how="left"
)

panel["Earthquake_Count"] = panel["Earthquake_Count"].fillna(0)

# Sort records
panel = panel.sort_values(
    ["Lat_Grid", "Lon_Grid", "Month"]
)

# Create historical features
group = panel.groupby(["Lat_Grid", "Lon_Grid"])["Earthquake_Count"]

panel["Count_Last_Month"] = group.shift(1)
panel["Count_3_Months_Ago"] = group.shift(3)
panel["Count_6_Months_Ago"] = group.shift(6)
panel["Count_12_Months_Ago"] = group.shift(12)

# Target: earthquake count in the following month
panel["Target_Next_Month"] = group.shift(-1)

# Remove rows without sufficient history or target
panel = panel.dropna()

# Convert month into timestamp
panel["Month"] = panel["Month"].astype(str)

# Save dataset
panel.to_csv(
    "dataset/processed/monthly_earthquake_ml.csv",
    index=False
)

print("\nMONTHLY ML DATASET CREATED")
print("-" * 40)
print("Dataset Shape:", panel.shape)
print("\nColumns:")
print(panel.columns.tolist())
print("\nFirst 5 Records:")
print(panel.head())

print("\nSaved: dataset/processed/monthly_earthquake_ml.csv")