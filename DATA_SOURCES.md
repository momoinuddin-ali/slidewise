# Slidewise — Verified Real Data Sources & Direct Endpoints (SIH 2026)

Zero fake data. Every dataset below is publicly verifiable and directly callable from Python or downloadable without government portal friction.

## 1. Positive Landslide Events (Historical Ground Truth)
| Source | Coverage | Records | Direct Access / Endpoint | License / Citation |
| :--- | :--- | :--- | :--- | :--- |
| **NASA COOLR Reports API** *(Primary)* | Global / India (1915–May 2025) | ~14,750 dated reports | `https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/COOLR_Reports_Points/FeatureServer/0/query` (ArcGIS REST JSON, no key) | Public Domain — Cite Kirschbaum et al. (2010, 2015) & Juang et al. (2019) |
| **NASA Legacy GLC CSV** *(Backup)* | Global (2007–2016) | ~11,000+ rows | `https://data.nasa.gov/docs/legacy/Global_Landslide_Catalog_Export/Global_Landslide_Catalog_Export_rows.csv` | Public Domain (NASA Data.gov) |
| **NASA GLC Kaggle Mirrors** | Global (2007–2016) | ~11,000+ rows | `kaggle.com/datasets/nafayunnoor/global-landslide-catalog-glc-dataset` or `pratul007/global-landslide-catalog-export` | NASA GLC Export |
| **GSI Landslide Inventory (Bharatlas)** | Pan-India (Official GSI Extract) | 30,842 landslides | `https://bharatlas.com/view/gsi_landslide_inventory` -> Download **Parquet (2.8 MB)**, no sign-up | **CC0-1.0** (Source: Geological Survey of India) |
| **NASA Global Landslide Susceptibility** *(Bonus Raster)* | Global 1 km | Static raster | `https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/Global_Landslide_Susceptibility/ImageServer` | NASA Earthdata GIS |

## 2. Historical & Live Weather (Dynamic Trigger Features)
| Source | Purpose | Endpoint | Key Parameters | Limits |
| :--- | :--- | :--- | :--- | :--- |
| **Open-Meteo Archive (ERA5 / ERA5-Land)** | Training historical weather (1940–present) | `https://archive-api.open-meteo.com/v1/archive` | `daily=precipitation_sum,relative_humidity_2m_mean` (hourly also has `soil_moisture_0_to_7cm`) | Free non-commercial, no API key (~10k calls/day; script caches locally in SQLite) |
| **Open-Meteo Forecast API** | Live 48h rainfall forecast fallback | `https://api.open-meteo.com/v1/forecast` | `hourly=precipitation,relative_humidity_2m&past_days=7&forecast_days=2` | Free, no API key |
| **OpenWeatherMap API** | Live 30-min refresh (per SIH PPT) | `https://api.openweathermap.org/data/2.5/forecast` | Free tier: 60 calls/min, 5-day/3-hour forecast (covers 48h horizon) | Requires free API key |

## 3. Static Geology, Topography & Soil (Spatial Susceptibility Features)
| Source | Feature Extracted | Direct Endpoint | Resolution |
| :--- | :--- | :--- | :--- |
| **Open-Meteo Elevation API (Copernicus DEM)** | `elevation_m`, `slope_deg`, `relief_500m_m` | `https://api.open-meteo.com/v1/elevation` | **90 m** (Copernicus GLO-90, zero key) |
| **ISRIC SoilGrids v2.0 REST API** | `soil_clay_pct`, `soil_sand_pct` (5–15 cm) | `https://rest.isric.org/soilgrids/v2.0/properties/query` | **250 m** (free public REST, rate-limited) |
| **GSI NLSM 1:50,000 Maps** | Susceptibility class (High/Med/Low) | Official portal: `bhukosh.gsi.gov.in` / `bhusanket.gsi.gov.in` (Bharatlas Parquet provides direct spatial density proxy) | 1:50,000 |
