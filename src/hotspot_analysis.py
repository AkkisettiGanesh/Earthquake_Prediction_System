import pandas as pd
import folium
from folium.plugins import HeatMap

# Load cleaned dataset
df = pd.read_csv("dataset/processed/earthquake_cleaned.csv")

# Remove invalid coordinates
df = df[
    df['Latitude'].between(-90, 90) &
    df['Longitude'].between(-180, 180)
]

# Create map without external tiles
hotspot_map = folium.Map(
    location=[20, 0],
    zoom_start=3,
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles © Esri"
)

# Add heatmap
heat_data = df[['Latitude', 'Longitude']].dropna().values.tolist()

HeatMap(
    heat_data,
    radius=5,
    blur=7,
    min_opacity=0.4
).add_to(hotspot_map)

# Save map
hotspot_map.save("visualizations/earthquake_hotspots.html")

print("Earthquake Hotspot Analysis Completed!")
print("Total earthquake records:", len(heat_data))
print("Hotspot map saved successfully!")