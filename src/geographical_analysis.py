import pandas as pd
import folium

# Load cleaned dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Remove invalid coordinates
df = df[
    df['Latitude'].between(-90, 90) &
    df['Longitude'].between(-180, 180)
]

# Create world map
earthquake_map = folium.Map(
    location=[20, 0],
    zoom_start=2
)

# Display earthquake locations
for _, row in df.head(2000).iterrows():

    folium.CircleMarker(
        location=[row['Latitude'], row['Longitude']],
        radius=3,
        popup=f"Magnitude: {row['Magnitude']}, Depth: {row['Depth']} km",
        color="red",
        fill=True
    ).add_to(earthquake_map)

# Save map
earthquake_map.save("visualizations/earthquake_map.html")

print("Earthquake geographical map created successfully!")
print("Total locations displayed:", min(len(df), 2000))