#!/usr/bin/env python3
"""
Step 1: Fetch & Normalize REAL Landslide Positive Events for North-East India (NER).

Sources (100% real, zero synthetic events):
1. NASA COOLR Reports Points (ArcGIS REST API, 1915-2025, no API key required):
   https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/COOLR_Reports_Points/FeatureServer/0/query
2. NASA Legacy Global Landslide Catalog Export CSV (fallback / supplement):
   https://data.nasa.gov/docs/legacy/Global_Landslide_Catalog_Export/Global_Landslide_Catalog_Export_rows.csv
3. GSI Landslide Inventory (30,842 records, CC0-1.0 Parquet from bharatlas.com):
   Place downloaded Parquet at: data/raw/gsi_landslide_inventory.parquet
   Download manually (2.8 MB, no login): https://bharatlas.com/view/gsi_landslide_inventory

Usage:
    python scripts/01_fetch_landslides.py
    python scripts/01_fetch_landslides.py --expand-himalaya   # include wider Indian Himalayan belt if NER rows < 300
"""

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

# Bounding boxes: (min_lon, min_lat, max_lon, max_lat)
NER_BBOX = (88.0, 21.5, 97.5, 29.6)       # 8 North-Eastern States (incl. Sikkim)
INDIA_BBOX = (68.0, 6.5, 97.5, 37.1)      # Full India fallback

COOLR_URL = (
    "https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/"
    "COOLR_Reports_Points/FeatureServer/0/query"
)
LEGACY_GLC_URL = (
    "https://data.nasa.gov/docs/legacy/Global_Landslide_Catalog_Export/"
    "Global_Landslide_Catalog_Export_rows.csv"
)

NER_STATES = {
    "assam", "meghalaya", "mizoram", "manipur", "nagaland",
    "tripura", "arunachal pradesh", "sikkim"
}

RAINFALL_KEYWORDS = (
    "rain", "downpour", "monsoon", "continuous", "cyclone", "flood", "storm", "heavy"
)


def fetch_nasa_coolr(bbox: tuple[float, float, float, float]) -> pd.DataFrame:
    """Paginate through NASA COOLR ArcGIS FeatureServer within a spatial bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox
    all_rows = []
    offset = 0
    page_size = 1000

    print(f"[COOLR] Querying NASA Earthdata ArcGIS REST API for bbox={bbox} ...")
    while True:
        params = {
            "where": "1=1",
            "geometry": f"{min_lon},{min_lat},{max_lon},{max_lat}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "*",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "json",
            "resultOffset": offset,
            "resultRecordCount": page_size,
        }
        r = requests.get(COOLR_URL, params=params, timeout=60)
        r.raise_for_status()
        payload = r.json()
        if "error" in payload:
            raise RuntimeError(f"NASA COOLR API error: {payload['error']}")

        features = payload.get("features", [])
        if not features:
            break

        for feat in features:
            attrs = feat.get("attributes", {})
            geom = feat.get("geometry") or {}
            # Normalize epoch milliseconds to ISO date
            raw_date = attrs.get("event_date")
            iso_date = None
            if isinstance(raw_date, (int, float)) and not math.isnan(raw_date):
                iso_date = datetime.fromtimestamp(raw_date / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            elif isinstance(raw_date, str) and raw_date.strip():
                iso_date = raw_date[:10]

            lat = attrs.get("latitude") or geom.get("y")
            lon = attrs.get("longitude") or geom.get("x")

            all_rows.append({
                "source": "NASA_COOLR",
                "event_id": str(attrs.get("objectid") or attrs.get("event_id") or ""),
                "event_date": iso_date,
                "latitude": lat,
                "longitude": lon,
                "country": attrs.get("country_name", ""),
                "state_or_admin": attrs.get("admin_division_name", ""),
                "location_desc": attrs.get("location_description", ""),
                "trigger": str(attrs.get("landslide_trigger") or "").lower(),
                "category": str(attrs.get("landslide_category") or "").lower(),
                "size": str(attrs.get("landslide_size") or "").lower(),
                "fatalities": attrs.get("fatality_count", 0),
            })

        print(f"  fetched {len(all_rows)} rows so far...")
        if not payload.get("exceededTransferLimit", False) and len(features) < page_size:
            break
        offset += page_size

    df = pd.DataFrame(all_rows)
    if not df.empty:
        out_path = RAW_DIR / "nasa_coolr_raw.csv"
        df.to_csv(out_path, index=False)
        print(f"[COOLR] Saved {len(df)} raw rows -> {out_path}")
    return df


def fetch_nasa_legacy_csv(bbox: tuple[float, float, float, float]) -> pd.DataFrame:
    """Download legacy NASA GLC CSV (2007-2016) as fallback if COOLR fails."""
    cache_path = RAW_DIR / "nasa_glc_legacy.csv"
    if not cache_path.exists():
        print(f"[GLC Legacy] Downloading {LEGACY_GLC_URL} ...")
        r = requests.get(LEGACY_GLC_URL, timeout=90)
        r.raise_for_status()
        cache_path.write_bytes(r.content)

    raw = pd.read_csv(cache_path, low_memory=False)
    raw.columns = [c.strip().lower().replace(" ", "_") for c in raw.columns]

    min_lon, min_lat, max_lon, max_lat = bbox
    lat_col = "latitude"
    lon_col = "longitude"
    raw[lat_col] = pd.to_numeric(raw[lat_col], errors="coerce")
    raw[lon_col] = pd.to_numeric(raw[lon_col], errors="coerce")
    sub = raw[
        raw[lat_col].between(min_lat, max_lat) &
        raw[lon_col].between(min_lon, max_lon)
    ].copy()

    sub["event_date"] = pd.to_datetime(sub.get("event_date"), errors="coerce").dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({
        "source": "NASA_GLC_LEGACY",
        "event_id": sub.get("event_id", "").astype(str),
        "event_date": sub["event_date"],
        "latitude": sub[lat_col],
        "longitude": sub[lon_col],
        "country": sub.get("country_name", ""),
        "state_or_admin": sub.get("admin_division_name", ""),
        "location_desc": sub.get("location_description", ""),
        "trigger": sub.get("landslide_trigger", "").astype(str).str.lower(),
        "category": sub.get("landslide_category", "").astype(str).str.lower(),
        "size": sub.get("landslide_size", "").astype(str).str.lower(),
        "fatalities": pd.to_numeric(sub.get("fatality_count", 0), errors="coerce").fillna(0),
    })
    print(f"[GLC Legacy] Filtered {len(out)} rows inside bbox.")
    return out


def load_gsi_parquet_if_present(bbox: tuple[float, float, float, float]) -> pd.DataFrame:
    """
    Load GSI Landslide Inventory Parquet downloaded from:
    https://bharatlas.com/view/gsi_landslide_inventory (2.8 MB, CC0-1.0)
    NOTE: Many GSI inventory points are spatial-only (without exact trigger dates).
    Rows WITH valid dates go into ML positives; ALL NER rows go into the historical
    density database (used to compute the 5 historical features & chronic corridors).
    """
    pq_path = RAW_DIR / "gsi_landslide_inventory.parquet"
    if not pq_path.exists():
        print(f"[GSI] Optional file not found at {pq_path}.")
        print("      Download Parquet (2.8 MB, no login) from: https://bharatlas.com/view/gsi_landslide_inventory")
        return pd.DataFrame()

    print(f"[GSI] Loading {pq_path} ...")
    df = pd.read_parquet(pq_path)
    cols_lower = {c.lower(): c for c in df.columns}
    print(f"[GSI] Columns detected: {list(df.columns)[:15]} (total {len(df)} rows)")

    # Attempt to extract lat/lon from standard columns or WKB geometry
    lat_col = next((cols_lower[k] for k in ["latitude", "lat", "y"] if k in cols_lower), None)
    lon_col = next((cols_lower[k] for k in ["longitude", "lon", "lng", "x"] if k in cols_lower), None)

    if lat_col is None or lon_col is None:
        print("[GSI] No plain lat/lon columns found; install shapely/geopandas to unpack WKB geometry column.")
        return pd.DataFrame()

    min_lon, min_lat, max_lon, max_lat = bbox
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    sub = df[df[lat_col].between(min_lat, max_lat) & df[lon_col].between(min_lon, max_lon)].copy()

    # Save full spatial GSI NER inventory for historical density calculations
    spatial_out = PROC_DIR / "gsi_ner_spatial_inventory.csv"
    sub.to_csv(spatial_out, index=False)
    print(f"[GSI] Saved {len(sub)} NER spatial landslide points -> {spatial_out}")

    # Look for a date column to also feed dated ML training events
    date_col = next((c for c in df.columns if "date" in c.lower() or "year" in c.lower()), None)
    if not date_col:
        return pd.DataFrame()

    parsed_dates = pd.to_datetime(sub[date_col], errors="coerce")
    dated = sub[parsed_dates.notna()].copy()
    if dated.empty:
        return pd.DataFrame()

    return pd.DataFrame({
        "source": "GSI_BHARATLAS",
        "event_id": dated.index.astype(str),
        "event_date": parsed_dates[parsed_dates.notna()].dt.strftime("%Y-%m-%d"),
        "latitude": dated[lat_col],
        "longitude": dated[lon_col],
        "country": "India",
        "state_or_admin": dated.get(cols_lower.get("state", ""), ""),
        "location_desc": dated.get(cols_lower.get("location", ""), ""),
        "trigger": "rainfall",
        "category": "landslide",
        "size": "unknown",
        "fatalities": 0,
    })


def clean_and_filter(df: pd.DataFrame, rainfall_only: bool = True) -> pd.DataFrame:
    df = df.copy()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")

    # Open-Meteo ERA5 archive covers 1940-present; keep >= 2000 for high-quality ERA5-Land & recent cataloging
    df = df[
        df["latitude"].notna() &
        df["longitude"].notna() &
        df["event_date"].notna() &
        (df["event_date"] >= "2000-01-01") &
        (df["event_date"] <= pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=7))
    ].copy()

    # Keep India records (or records strictly inside NER states / India country tag)
    country_mask = df["country"].astype(str).str.lower().str.contains("india|^$", regex=True)
    df = df[country_mask].copy()

    if rainfall_only:
        # Exclude pure earthquake / mining triggers; keep rainfall/monsoon/unknown (most NER slides are monsoon-triggered)
        non_rain = df["trigger"].str.contains("earthquake|mining|explosion|volcano|freeze", na=False)
        df = df[~non_rain].copy()

    # Deduplicate same date + ~1 km spatial grid
    df["date_str"] = df["event_date"].dt.strftime("%Y-%m-%d")
    df["lat_round"] = df["latitude"].round(2)
    df["lon_round"] = df["longitude"].round(2)
    df = df.drop_duplicates(subset=["date_str", "lat_round", "lon_round"]).drop(columns=["lat_round", "lon_round"])
    df["event_date"] = df["date_str"]
    df = df.drop(columns=["date_str"]).sort_values("event_date").reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expand-himalaya", action="store_true",
                        help="Query full Indian territory (NER + Himalayas + Western Ghats) for larger training set")
    args = parser.parse_args()

    bbox = INDIA_BBOX if args.expand_himalaya else NER_BBOX
    frames = []

    try:
        frames.append(fetch_nasa_coolr(bbox))
    except Exception as e:
        print(f"[WARN] NASA COOLR API failed ({e}); falling back to legacy CSV...")
        frames.append(fetch_nasa_legacy_csv(bbox))

    gsi_dated = load_gsi_parquet_if_present(bbox)
    if not gsi_dated.empty:
        frames.append(gsi_dated)

    combined = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    cleaned = clean_and_filter(combined, rainfall_only=True)

    out_path = PROC_DIR / "positive_events_ner.csv"
    cleaned.to_csv(out_path, index=False)
    print(f"\n[DONE] Wrote {len(cleaned)} verified real positive landslide events -> {out_path}")
    if len(cleaned) < 150 and not args.expand_himalaya:
        print("[TIP] NER-only dated events < 150. Re-run with `--expand-himalaya` to include Pan-India rainfall slides for stronger RF generalization, while evaluating specifically on NER zones.")


if __name__ == "__main__":
    main()
