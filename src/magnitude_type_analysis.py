import pandas as pd

df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

print("\nMAGNITUDE TYPE ANALYSIS")

print("\nMagnitude Type Counts:")
print(df["Magnitude Type"].value_counts(dropna=False))

print("\nAverage Magnitude by Type:")
print(
    df.groupby("Magnitude Type")["Magnitude"]
    .agg(["count", "mean", "min", "max"])
    .round(2)
)

print("\nMissing Magnitude Types:")
print(df["Magnitude Type"].isna().sum())