import pandas as pd
import glob
import os

# Load dataset
files = glob.glob("dataset/*.csv")
df = pd.read_csv(files[0])

print("Original Dataset Shape:", df.shape)

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Convert Time column
df['Time'] = pd.to_datetime(
    df['Time'], format='%H:%M:%S', errors='coerce'
).dt.time

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with invalid coordinates
df = df[
    df['Latitude'].between(-90, 90) &
    df['Longitude'].between(-180, 180)
]

# Remove missing essential values
df = df.dropna(subset=['Date', 'Latitude', 'Longitude', 'Magnitude'])

# Save cleaned dataset
os.makedirs("dataset/processed", exist_ok=True)

df.to_csv(
    "dataset/processed/earthquake_cleaned.csv",
    index=False
)

print("\nData Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)
print("\nRemaining Missing Values:")
print(df.isnull().sum())
print("\nCleaned dataset saved successfully!")