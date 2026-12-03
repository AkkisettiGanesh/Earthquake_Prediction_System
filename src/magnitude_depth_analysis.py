import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Remove negative depth values for this analysis
df = df[df["Depth"] >= 0].copy()

# Display statistics
print("Magnitude and Depth Analysis")
print("--------------------------------")
print("Total valid records:", len(df))
print("Average magnitude:", round(df["Magnitude"].mean(), 2))
print("Average depth:", round(df["Depth"].mean(), 2))
print("Maximum magnitude:", df["Magnitude"].max())
print("Maximum depth:", df["Depth"].max())

# Create scatter plot
plt.figure(figsize=(10, 6))

plt.scatter(
    df["Depth"],
    df["Magnitude"],
    alpha=0.4
)

plt.title("Earthquake Magnitude vs Depth")
plt.xlabel("Depth (km)")
plt.ylabel("Magnitude")
plt.grid(alpha=0.3)
plt.tight_layout()

# Save chart
plt.savefig(
    "visualizations/magnitude_vs_depth_analysis.png",
    dpi=300
)

plt.show()

print("Magnitude vs Depth analysis completed!")