import pandas as pd
import matplotlib.pyplot as plt

# Load regional analysis
df = pd.read_csv("visualizations/regional_earthquake_analysis.csv")

# Select top 10 regions
top10 = df.nlargest(10, "Total_Earthquakes").copy()

# Create region labels
top10["Region"] = top10.apply(
    lambda row: f"Lat {row['Latitude_Zone']}, Lon {row['Longitude_Zone']}",
    axis=1
)

# Sort regions
top10 = top10.sort_values("Total_Earthquakes")

# Create horizontal chart
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    top10["Region"],
    top10["Total_Earthquakes"]
)

# Add values to bars
for bar in bars:
    width = bar.get_width()
    ax.text(
        width + 15,
        bar.get_y() + bar.get_height() / 2,
        f"{int(width)}",
        va="center"
    )

ax.set_title(
    "Top 10 Earthquake-Active Regions",
    fontsize=14,
    pad=15
)

ax.set_xlabel("Total Number of Earthquakes")
ax.set_ylabel("Geographical Regions")

# Provide enough space for values
ax.set_xlim(0, top10["Total_Earthquakes"].max() * 1.30)

plt.tight_layout()

# Save high-quality chart
plt.savefig(
    "visualizations/top_10_earthquake_regions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Regional chart created successfully!")