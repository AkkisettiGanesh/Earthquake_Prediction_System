import pandas as pd

df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nNUMERICAL DATA SUMMARY")
print(df.describe().round(2))

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nINVALID COORDINATES")
print("Latitude:", ((df["Latitude"] < -90) | (df["Latitude"] > 90)).sum())
print("Longitude:", ((df["Longitude"] < -180) | (df["Longitude"] > 180)).sum())