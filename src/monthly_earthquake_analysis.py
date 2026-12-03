import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Convert Date
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df = df.dropna(subset=["Date"])

# Extract month
df["Month"] = df["Date"].dt.month

# Calculate monthly frequency
monthly_counts = df["Month"].value_counts().sort_index()

# Month names
month_names = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

monthly_counts.index = month_names

print("\nMONTHLY EARTHQUAKE FREQUENCY")
print(monthly_counts.to_string())

# Plot
plt.figure(figsize=(11, 6))

bars = plt.bar(monthly_counts.index, monthly_counts.values)

plt.title("Earthquake Frequency by Month")
plt.xlabel("Month")
plt.ylabel("Number of Earthquakes")

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 10,
        int(bar.get_height()),
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "visualizations/monthly_earthquake_analysis.png",
    dpi=300
)

plt.show()

print("\nMonthly earthquake analysis completed!")