import pandas as pd

df = pd.read_csv("dataset/processed/monthly_earthquake_ml.csv")

df["Month"] = pd.to_datetime(df["Month"])

df = df.sort_values(["Lat_Grid", "Lon_Grid", "Month"])

expected = df.groupby(
    ["Lat_Grid", "Lon_Grid"]
)["Earthquake_Count"].shift(-1)

errors = df[df["Target_Next_Month"] != expected]

print("\nINCORRECT TARGET RECORDS")

print(errors[[
    "Month",
    "Lat_Grid",
    "Lon_Grid",
    "Earthquake_Count",
    "Target_Next_Month"
]].to_string(index=False))

print("\nERROR COUNT:", len(errors))