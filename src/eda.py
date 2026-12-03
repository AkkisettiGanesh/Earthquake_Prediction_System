import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'])

# Display basic information
print("Total Earthquakes:", len(df))

print("\nMagnitude Statistics:")
print(df['Magnitude'].describe())

print("\nDepth Statistics:")
print(df['Depth'].describe())

# Set visualization style
sns.set_style("whitegrid")

# Magnitude Distribution
plt.figure(figsize=(10, 5))

sns.histplot(df['Magnitude'], bins=30, kde=True)

plt.title("Earthquake Magnitude Distribution")
plt.xlabel("Magnitude")
plt.ylabel("Frequency")

plt.savefig("visualizations/magnitude_distribution.png")
plt.show()


# Year-wise Earthquake Analysis

df['Year'] = df['Date'].dt.year

yearly_earthquakes = df.groupby('Year').size()

print("\nYear-wise Earthquake Frequency:")
print(yearly_earthquakes)

# Create line chart
plt.figure(figsize=(12, 6))

yearly_earthquakes.plot(kind='line', marker='o')

plt.title("Year-wise Earthquake Frequency")
plt.xlabel("Year")
plt.ylabel("Number of Earthquakes")
plt.grid(True)

plt.savefig("visualizations/yearly_earthquake_trend.png")

plt.show()


# Monthly Earthquake Analysis

df['Month'] = df['Date'].dt.month

monthly_earthquakes = df.groupby('Month').size()

print("\nMonthly Earthquake Frequency:")
print(monthly_earthquakes)

# Create Bar Chart
plt.figure(figsize=(10, 5))

monthly_earthquakes.plot(kind='bar')

plt.title("Monthly Earthquake Frequency")
plt.xlabel("Month")
plt.ylabel("Number of Earthquakes")

plt.xticks(rotation=0)

plt.savefig("visualizations/monthly_earthquake_frequency.png")

plt.show()


# Magnitude vs Depth Analysis

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x='Depth',
    y='Magnitude',
    alpha=0.5
)

plt.title("Earthquake Magnitude vs Depth")
plt.xlabel("Depth (km)")
plt.ylabel("Magnitude")

plt.savefig("visualizations/magnitude_vs_depth.png")

plt.show()


# Correlation Analysis

print("\n========== CORRELATION ANALYSIS ==========")

correlation = df[['Magnitude', 'Depth', 'Latitude', 'Longitude']].corr()

print(correlation)

# Create correlation heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Earthquake Feature Correlation")

plt.savefig("visualizations/correlation_heatmap.png")

plt.show()
