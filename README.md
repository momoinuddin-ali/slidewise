# Slidewise — Hyperlocal Landslide Risk Prediction (SIH 2026 | PS ID: SIH26206)

**Team Spartans** (Team ID: 185666 | College Code: C-16661 | SSTC Bhilai)
> *"GSI maps tell WHERE it can slide. Slidewise tells WHEN it will slide in the next 48 hours."*

## Quick Start (Fedora Linux / Python 3.11+)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Pull real NER landslide events from NASA COOLR API (optional: put GSI Parquet in data/raw/)
python scripts/01_fetch_landslides.py --expand-himalaya

# 2. Enrich the 13 monitored NER zones with real Copernicus 90m DEM slope + SoilGrids clay/sand
python scripts/02_enrich_zones_geo.py

# 3. Build the real 15-feature training CSV via Open-Meteo ERA5 Archive (SQLite-cached)
python scripts/03_build_training_dataset.py --max-positives 350

# 4. Train Random Forest v1 with strict temporal holdout + inspect Top-5 feature importances
python scripts/04_train_baseline_rf.py
```

## SIH 2026 Compliance & Audit Notes
- **Zero Synthetic / Fake Data**: Positive events come strictly from NASA COOLR & GSI inventories; weather comes strictly from Open-Meteo ERA5 reanalysis; elevation/slope come from Copernicus 90m DEM.
- **Zero Temporal Leakage**: Historical features (`prior_slides_*`, `days_since_last_slide`) are computed strictly prior to each sample's date, and model evaluation uses a chronological 80/20 split.
- **Git Discipline**: Commit incrementally per milestone (`data-fetch`, `geo-enrichment`, `dataset-v1`, `rf-v1`, `map-mvp`, `dbscan-mvp`) — never bulk-push right before the finale.
