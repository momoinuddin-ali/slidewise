#!/usr/bin/env python3
"""
Step 2: Enrich the 13 NER Monitored Zones with REAL Elevation, Slope (deg), and Soil Composition.

APIs used (100% free, zero API keys):
1. Open-Meteo Elevation API (Copernicus DEM GLO-90, 90m resolution):
   https://api.open-meteo.com/v1/elevation
   -> Computes real terrain slope via 4-point central finite difference at +/- 90m (N, S, E, W).
2. ISRIC SoilGrids v2.0 REST API (250m resolution, 0-30cm depth):
   https://rest.isric.org/soilgrids/v2.0/properties/query
   -> Fetches real clay & sand % (g/100g). Clay retains pore-water pressure -> higher slide risk.

Usage:
    python scripts/02_enrich_zones_geo.py
"""

import math
import time
from pathlib import Path
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZONES_PATH = ROOT / "data" / "zones.csv"
ELEV_API = "https://api.open-meteo.com/v1/elevation"
SOIL_API = "https://rest.isric.org/soilgrids/v2.0/properties/query"


def compute_elevation_and_slope(lat: float, lon: float, step_m: float = 90.0) -> tuple[float, float]:
    """
    Query 5 points (Center, N, S, E, W) from Copernicus 90m DEM in a single HTTP call
    and compute terrain slope in degrees: slope = atan(sqrt((dz/dx)^2 + (dz/dy)^2)).
    """
    dlat = step_m / 111_320.0
    dlon = step_m / (111_320.0 * math.cos(math.radians(lat)))

    lats = [lat, lat + dlat, lat - dlat, lat, lat]
    lons = [lon, lon, lon, lon + dlon, lon - dlon]

    r = requests.get(
        ELEV_API,
        params={
            "latitude": ",".join(f"{x:.6f}" for x in lats),
            "longitude": ",".join(f"{x:.6f}" for x in lons),
        },
        timeout=30,
    )
    r.raise_for_status()
    elevs = r.json()["elevation"]
    z_c, z_n, z_s, z_e, z_w = elevs

    dz_dy = (z_n - z_s) / (2.0 * step_m)
    dz_dx = (z_e - z_w) / (2.0 * step_m)
    slope_deg = math.degrees(math.atan(math.sqrt(dz_dx**2 + dz_dy**2)))
    return round(float(z_c), 1), round(float(slope_deg), 2)


def fetch_soil_texture(lat: float, lon: float) -> tuple[float | None, float | None]:
    """
    Query ISRIC SoilGrids v2.0 for 0-5cm & 5-15cm mean clay and sand (converted from g/kg -> %).
    ISRIC rate-limits aggressively; sleep politely and retry on 429/5xx.
    """
    params = [
        ("lon", f"{lon:.5f}"),
        ("lat", f"{lat:.5f}"),
        ("property", "clay"),
        ("property", "sand"),
        ("depth", "5-15cm"),
        ("value", "mean"),
    ]
    for attempt in range(3):
        try:
            r = requests.get(SOIL_API, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            layers = r.json().get("properties", {}).get("layers", [])
            vals = {}
            for layer in layers:
                name = layer["name"]
                mean_val = layer["depths"][0]["values"].get("mean")
                if mean_val is not None:
                    # SoilGrids returns g/kg -> divide by 10 for %
                    vals[name] = round(mean_val / 10.0, 1)
            return vals.get("clay"), vals.get("sand")
        except Exception as e:
            if attempt == 2:
                print(f"  [WARN] SoilGrids failed for ({lat}, {lon}): {e}")
            time.sleep(2)
    return None, None


def main():
    df = pd.read_csv(ZONES_PATH)
    print(f"Enriching {len(df)} monitored NER zones from Copernicus DEM 90m + ISRIC SoilGrids...")

    for idx, row in df.iterrows():
        lat, lon = float(row["latitude"]), float(row["longitude"])
        elev, slope = compute_elevation_and_slope(lat, lon)
        clay, sand = fetch_soil_texture(lat, lon)

        df.at[idx, "elevation_m"] = elev
        df.at[idx, "slope_deg"] = slope
        if clay is not None:
            df.at[idx, "soil_clay_pct"] = clay
        if sand is not None:
            df.at[idx, "soil_sand_pct"] = sand

        print(f"  {row['zone_id']:18s} | elev={elev:6.1f}m | slope={slope:5.2f} deg | clay={clay}% | sand={sand}%")
        time.sleep(1.5)  # Respect ISRIC public API rate limit

    df.to_csv(ZONES_PATH, index=False)
    print(f"\n[DONE] Updated {ZONES_PATH} with real topographic & soil features.")


if __name__ == "__main__":
    main()
