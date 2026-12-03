import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Create geographical grid regions (10-degree intervals)
df["Latitude_Zone"] = (df["Latitude"] // 10) * 10
df["Longitude_Zone"] = (df["Longitude"] // 10) * 10

# Count earthquakes in each region
regional_data = df.groupby(
    ["Latitude_Zone", "Longitude_Zone"]
).agg(
    Total_Earthquakes=("Magnitude", "count"),
    Average_Magnitude=("Magnitude", "mean"),
    Maximum_Magnitude=("Magnitude", "max")
).reset_index()

# Sort by earthquake count
regional_data = regional_data.sort_values(
    by="Total_Earthquakes",
    ascending=False
)

# Display top 10 regions
print("\nTOP 10 EARTHQUAKE-ACTIVE GEOGRAPHICAL REGIONS")
print(regional_data.head(10).to_string(index=False))

# Save results
regional_data.to_csv(
    "visualizations/regional_earthquake_analysis.csv",
    index=False
)

print("\nRegional analysis completed successfully!")