import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Columns for outlier analysis
columns = ["Magnitude", "Depth"]

print("\nEARTHQUAKE OUTLIER ANALYSIS")
print("-" * 40)

# Calculate outliers using IQR
for column in columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    print(f"\nColumn: {column}")
    print("Lower Limit:", round(lower_limit, 2))
    print("Upper Limit:", round(upper_limit, 2))
    print("Number of Outliers:", len(outliers))

# Create boxplots
plt.figure(figsize=(10, 5))

for i, column in enumerate(columns, 1):
    plt.subplot(1, 2, i)
    plt.boxplot(df[column].dropna())
    plt.title(f"{column} Outlier Analysis")
    plt.ylabel(column)

plt.tight_layout()

# Save visualization
plt.savefig("visualizations/outlier_analysis.png")

plt.show()

print("\nOutlier analysis completed successfully!")