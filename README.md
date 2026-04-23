# HYSPLIT-DASHBOARD
Interactive HYSPLIT back-trajectory dashboard with CWT analysis built with Streamlit
---
title: HYSPLIT Dashboard
emoji: 🌪️
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# HYSPLIT Back-Trajectory Dashboard

An interactive web dashboard for visualizing NOAA HYSPLIT back-trajectory analysis and Concentration Weighted Trajectory (CWT) mapping. Built as part of a broader air quality and atmospheric transport research portfolio.

## Live Demo
[Launch App](https://huggingface.co/spaces/AyomiT1st/HYSPLIT-DASHBOARD)

## What It Does

- Loads precomputed HYSPLIT trajectories from parquet files or raw tdump files
- Computes mean back-trajectory paths binned by altitude (3–10 bins)
- Renders publication-quality CWT maps weighted by RAINFALL
- Gaussian smoothing for clean plume appearance
- Filters by date, cluster, altitude range, and trajectory age
- Optional custom receptor lat/lon filter
- Precipitation metrics: APT, frequency, and intensity by cluster, month, or season
- Cluster summary statistics and mean altitude profiles
- PNG download for all maps

## Data

Precomputed 72-hour back trajectories from NASA ACTIVATE airborne campaign flight positions (2020–2021). Trajectories launched at 00, 06, 12, 18 UTC from THORNHILL instrument positions. Meteorological data: GDAS 1-degree weekly files.

## How to Use

**Parquet file:** Paste the file path or upload your own parquet file directly.

**Raw tdump files:** Upload one or more HYSPLIT tdump files directly. No preprocessing needed.

**Run locally:**
```bash
git clone https://github.com/AyomiT1st/hysplit-dashboard.git
cd hysplit-dashboard
pip install -r requirements.txt
streamlit run hysplit_dashboard.py
