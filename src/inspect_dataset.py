import pandas as pd
import glob
import os

# Dataset location
files = glob.glob("dataset/*.csv")

if not files:
    print("No CSV file found in dataset folder!")
    exit()

file_path = files[0]

# Load dataset
df = pd.read_csv(file_path)

# Display dataset information
print("\n--- EARTHQUAKE DATASET ---")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())



# Dataset Quality Analysis

print("\n========== DATASET QUALITY ANALYSIS ==========")

# Total records and columns
print("\nTotal Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# Column data types
print("\nColumn Data Types:")
print(df.dtypes.to_string())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum().to_string())

# Duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Percentage of missing values
print("\nMissing Value Percentage:")
print((df.isnull().mean() * 100).round(2).to_string())