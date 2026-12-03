import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Create magnitude categories
bins = [0, 5, 6, 7, 8, float("inf")]

labels = [
    "Below 5.0",
    "5.0 - 5.9",
    "6.0 - 6.9",
    "7.0 - 7.9",
    "8.0 and above"
]

df["Magnitude_Category"] = pd.cut(
    df["Magnitude"],
    bins=bins,
    labels=labels,
    right=False
)

# Count earthquakes
category_counts = df["Magnitude_Category"].value_counts().sort_index()

print("\nEARTHQUAKE MAGNITUDE CATEGORY ANALYSIS")
print(category_counts)

# Create bar chart
plt.figure(figsize=(10, 6))

category_counts.plot(kind="bar")

for i, value in enumerate(category_counts):
    plt.text(i, value + 100, str(value), ha="center")

plt.title("Earthquake Distribution by Magnitude Category")
plt.xlabel("Magnitude Category")
plt.ylabel("Number of Earthquakes")
plt.xticks(rotation=30)
plt.tight_layout()

# Save chart
plt.savefig(
    "visualizations/magnitude_category_analysis.png",
    dpi=300
)

plt.show()

print("\nMagnitude category analysis completed!")