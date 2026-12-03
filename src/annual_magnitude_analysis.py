import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df = df.dropna(subset=["Date", "Magnitude"])

df["Year"] = df["Date"].dt.year

annual_data = df.groupby("Year").agg(
    Total_Earthquakes=("Magnitude", "count"),
    Average_Magnitude=("Magnitude", "mean"),
    Maximum_Magnitude=("Magnitude", "max")
)

print(annual_data.tail(10).round(2).to_string())

plt.figure(figsize=(12, 6))

plt.plot(
    annual_data.index,
    annual_data["Average_Magnitude"],
    marker="o"
)

plt.title("Average Earthquake Magnitude by Year")
plt.xlabel("Year")
plt.ylabel("Average Magnitude")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "visualizations/annual_magnitude_trend.png",
    dpi=300
)

plt.show()

print("Annual magnitude analysis completed!")