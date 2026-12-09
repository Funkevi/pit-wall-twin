# Pit Wall Twin

**A geotechnical digital twin for open-pit slope monitoring, built on real terrain, satellite imagery and weather from the Bingham Canyon mine, Utah.**

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB) ![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E) ![three.js](https://img.shields.io/badge/3D-three.js-000000) ![tests](https://img.shields.io/badge/tests-14%20passing-2fa36b)  ![licence](https://img.shields.io/badge/licence-MIT-blue)

![Bingham Canyon open pit: USGS 2 m lidar hillshade blended with a Sentinel-2 summer-2024 composite](docs/bingham-lidar-sentinel2.jpg)

*Bingham Canyon open pit, rendered by this pipeline from USGS 3DEP 2 m lidar and Copernicus Sentinel-2. Every bench and haul road comes from the real survey.*

---

## Contents

1. [What it is for](#what-it-is-for)
2. [What it does](#what-it-does)
3. [What is real and what is modelled](#what-is-real-and-what-is-modelled)
4. [Results](#results)
5. [Quick start](#quick-start)
6. [Using the 3D twin](#using-the-3d-twin)
7. [How it works](#how-it-works)
8. [Adapting it to another site](#adapting-it-to-another-site)
9. [Project structure](#project-structure)
10. [Testing](#testing)
11. [Limitations](#limitations)
12. [Roadmap](#roadmap)
13. [Data sources and attribution](#data-sources-and-attribution)
14. [Licence](#licence)

---

## What it is for

Open-pit mines lose lives, equipment and production when slope walls fail. Most large failures, though, are preceded by days to months of measurable acceleration. Modern mines therefore watch their walls with two kinds of radar:

- **Satellite InSAR (e.g. Sentinel-1):** covers the whole pit every few days to millimetre precision. It loses fast-moving ground and steep faces.
- **Ground-based slope-stability radar (SSR):** scans one wall every few minutes. It is used to forecast the time of failure and to trigger evacuations.

Turning those readings into a safe decision means combining **geomechanics, remote sensing, machine learning and risk management**. Pit Wall Twin is an end-to-end, reproducible demonstration of that workflow:

| Who | What they can do with it |
|---|---|
| **Geotechnical engineers** | See how pore pressure from snowmelt and rain drives a weak wall towards failure, and how the inverse-velocity forecast behaves as it does. |
| **Remote-sensing analysts** | See which parts of a real pit Sentinel-1 can and cannot observe (shadow, layover, coherence, phase aliasing), and what atmospheric correction buys. |
| **Data scientists** | Train and validate a failure-warning model without leakage, and read its lead time and false-alarm rate rather than only its AUC. |
| **Mine operators and managers** | Replay two years of monitoring, watch trigger levels change and see the actions a risk matrix calls for. |
| **Students and recruiters** | Look at one complete, documented system that links field data, physics, satellite processing, ML and a 3D product. |

It is a **demonstrator and research sandbox, not a certified monitoring system**. See [Limitations](#limitations).

## What it does

- **Ingests real data with no account needed:** USGS 3DEP lidar, a Sentinel-2 L2A composite and ERA5-based daily weather. It uses windowed cloud-optimised GeoTIFF reads, so only the pit area is downloaded.
- **Models slope behaviour:**
  - Degree-day snowpack and groundwater drive the pore pressure.
  - The factor of safety is computed on the real inter-ramp angles.
  - Creep strain-softens, and a weak wall can accelerate to a progressive failure.
- **Simulates Sentinel-1 InSAR:**
  - Ascending and descending passes, using radar geometry from the real terrain.
  - Coherence loss, stratified and turbulent atmosphere, and phase-aliasing limits.
  - The standard corrections, plus two-track decomposition into east-west and vertical motion.
- **Simulates slope-stability radar** with daily readings over the critical wall.
- **Trains a failure-warning model:**
  - 32 Monte Carlo realisations, each with a different weak zone.
  - A gradient-boosted classifier predicts whether a pixel fails within 60 days, using only what an operator could observe.
  - Validation holds out whole realisations, and the report includes warning lead time and false-alarm rate.
  - An Isolation Forest gives an unsupervised anomaly score.
- **Forecasts time of failure** with the Voight / Fukuzono inverse-velocity method and bootstrap uncertainty bands.
- **Supports decisions** with trigger-action response plan (TARP) levels, a 5 × 5 risk matrix and the actions each level calls for.
- **Publishes a 3D web twin** in three.js:
  - Nine data layers, a two-year timeline with the real weather, and point inspection with live forecasting.
  - Glass-style interface with light and dark modes.

## What is real and what is modelled

| Real (downloaded) | Modelled from the real data |
|---|---|
| Terrain: USGS 3DEP lidar bare-earth DTM, 2 m (Utah Central QL2, flown 2019) | Rock-mass strength and a structural weak zone on the north-east wall |
| Imagery: Copernicus Sentinel-2 L2A, median of clear summer-2024 scenes | Pore pressure, factor of safety, displacement and the failure |
| Weather: Open-Meteo historical archive (ERA5), daily, 2023–2024 | Sentinel-1 InSAR and slope-radar readings of that displacement |

No real deformation data is used. Free InSAR displacement products (NASA OPERA DISP-S1, the European Ground Motion Service) need an account. The observation model is isolated in `pwt/insar.py`, so a real time series can replace it. See the [Roadmap](#roadmap).

In the reference run, the record 2023 Utah snowpack pushes the weak wall to about 1 mm/day, after which it settles. The wet spring of 2024 then drives it into runaway acceleration. It fails on **2 April 2024 (3.3 ha) after 1.3 m of precursor movement**.

## Results

Reference run, 32 realisations, produced by `run_pipeline.py`:

**Failure-warning model** (gradient boosting, validated by holding out whole realisations)

| Metric | Value |
|---|---|
| ROC-AUC | 0.977 |
| PR-AUC | 0.63 (base rate 0.016, about 38× better than chance) |
| Brier score | 0.010 |
| Sustained warning on 6 held-out failures | 9 to 240 days (median ≈ 80) |
| Passes with a false alarm on stable walls | ≈ 20 % |
| Most informative features | 30-day recharge, depth in pit, loss of InSAR signal, 96-day velocity |

The model is a good **screen**: it ranks dangerous ground well and often warns months ahead. Its false-alarm rate, though, means it should not trigger evacuations by itself. In the reference run its warning does not hold continuously until failure.

**Slope-radar inverse-velocity forecast** (actual failure on day 457)

| Forecast made | Predicted day | 90 % band |
|---|---|---|
| 21 days before | 449.8 | 446.6 – 457.6 |
| 14 days before | 445.1 | 443.7 – 446.2 |
| 7 days before | 452.9 | 450.9 – 454.7 |
| 3 days before | 456.6 | 455.3 – 458.0 |

Like real inverse-velocity forecasts, it tends to predict failure early (the conservative side) and closes in on the true date in the final week.

## Quick start

### Requirements

- Python 3.11 or newer (developed on 3.13)
- About 1.5 GB of free disk space for the environment and caches
- An internet connection for the first run only (about 60 MB of downloads; no accounts or API keys)

### 1. Clone and set up

```powershell
git clone https://github.com/Funkevi/pit-wall-twin.git
cd pit-wall-twin
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` instead of `.venv\Scripts\python`.

### 2. Run the tests

```powershell
.venv\Scripts\python -m pytest -q tests
```

### 3. Open the twin with the included data

The repository ships with the exported twin data in `web/data/` (about 4 MB), so you can view it without running the pipeline:

```powershell
.venv\Scripts\python -m http.server 8000 -d web
```

Then open <http://localhost:8000>. The page must be served over HTTP; opening `index.html` directly from disk will not load the data.

### 4. Rebuild everything from the raw data (optional)

```powershell
.venv\Scripts\python run_pipeline.py            # full run: 32 realisations, ~10 minutes
.venv\Scripts\python run_pipeline.py --quick    # 8 realisations, ~3 minutes
```

The pipeline:

1. Downloads and caches lidar, Sentinel-2 and weather in `data/work/`. This takes 5–10 minutes the first time; later runs work offline.
2. Runs the hydrology and slope model, and simulates InSAR for every realisation.
3. Trains and validates the model, then measures lead times and false alarms.
4. Runs the slope-radar forecasts.
5. Writes the twin's data to `web/data/` and a summary to `data/work/summary.json`.

Progress is printed with timestamps. Reload the browser afterwards to see the new results.

## Using the 3D twin

| Control | What it does |
|---|---|
| **Play / date slider** | Replays 1 Jan 2023 – 31 Dec 2024 day by day. InSAR updates every 12 days; slope radar updates daily. |
| **Jump to** | Goes straight to key moments: winter 2023, the 2023 snowmelt, the quiet autumn, three weeks and one week before failure, and failure day. |
| **Map layer** | Chooses what is coloured on the pit (see below). The line under the buttons explains the current layer in plain language. |
| **Drag / scroll** | Rotates and zooms the 3D pit. **Reset view** returns to the start position. |
| **Click a wall** | Moves the yellow pin there and updates every readout, chart and the risk panel for that point. |
| **Dashed yellow box** | The slope-radar coverage. Inside it you get daily readings and a live failure forecast. |
| **Below the wall** | Sets what is working under the slope, which is the consequence axis of the risk matrix. |
| **Light / Dark / Auto** | Switches the colour theme. The page remembers your choice. |

**Layers**

| Layer | Meaning |
|---|---|
| Satellite image | Sentinel-2 true colour on the lidar terrain |
| Movement (radar A / B) | Cumulative line-of-sight displacement from the ascending and descending passes. Red is away from the satellite, blue is towards it. |
| Rise / sink | Vertical motion from combining both passes |
| Interferogram | Wrapped phase: each colour cycle is 2.8 cm of line-of-sight motion |
| Signal quality | InSAR coherence. Grey means lost to shadow, layover, steep faces or mining traffic. |
| Safety factor | The model's factor of safety. Below 1.0 the slope fails. |
| AI failure risk | Probability of failure within 60 days, from radar observables only |
| Unusual movement | Isolation Forest anomaly score against the first months of monitoring |

**Reading a point.** The readout cards show:

- Satellite-radar velocity
- Slope-radar velocity
- Forecast failure date with its 90 % range
- AI risk
- Factor of safety
- Trigger level: green is normal, amber is watch, red is evacuate

The charts show displacement over time and the inverse-velocity fit. The risk matrix combines likelihood, taken from the forecast lead time and the model, with the consequence you select, and lists the actions to take.

## How it works

```
 REAL DATA                     PHYSICS                       OBSERVATION                    INTELLIGENCE                TWIN
 USGS 3DEP lidar 2 m ─┐        snowpack + groundwater ─┐     Sentinel-1 asc + desc LOS ─┐   Monte Carlo (32 runs)       three.js 3D pit
 Sentinel-2 L2A       ├──────▶ pore-pressure ratio r_u  ├───▶ shadow, layover, coherence ├─▶ gradient boosting ────────▶ 9 layers, timeline
 Open-Meteo / ERA5    ┘        factor of safety         │     atmosphere, aliasing       │   GroupKFold by realisation   slope-radar forecast
                               strain-softening creep  ─┘     corrections, decomposition ┘   Isolation Forest            risk matrix + TARP
                               progressive failure            daily slope radar ───────────▶ inverse velocity + bootstrap
```

### 1. Ingest (`pwt/ingest.py`)

- **STAC search** of the Microsoft Planetary Computer catalogue for `3dep-lidar-dtm`, `sentinel-2-l2a` and `cop-dem-glo-30` (used only to fill gaps).
- **`WarpedVRT` windowed reads:** only the cloud-optimised GeoTIFF blocks under the site are fetched, reprojected to UTM 12N on three grids: 21.5 m for analysis, 10.75 m for the 3D mesh and 2.7 m for the texture.
- **Sentinel-2:** median of the clearest complete summer-2024 scenes, with the L2A baseline-04.00 offset removed.
- **Weather:** daily precipitation, rain, snowfall and mean temperature from the Open-Meteo archive.

### 2. Geomechanics (`pwt/geomech.py`)

- **Terrain:**
  - Inter-ramp slope comes from a 60 m-smoothed surface, so individual bench faces are averaged out.
  - Pit extent and depth come from priority-flood depression filling (Barnes et al., 2014).
  - The downslope vectors and surface normals feed the radar model.
- **Hydrology:** a degree-day snowpack melts into a linear groundwater reservoir (τ = 75 days). The resulting head index raises the pore-pressure ratio *rᵤ*, more strongly deeper in the pit.
- **Strength:** cohesion is back-calculated from a design factor of safety of 1.55, with log-normal spatial variability, as a slope designer would set walls. A structural weak zone lowers it locally.
- **Stability:** the infinite-slope Mohr–Coulomb factor of safety is averaged over a ~55 m slide mass.
- **Creep and failure:**
  - Velocity follows *v = v_ref · exp(−k (FoS − 1))*.
  - Cohesion softens with accumulated displacement. That feedback produces tertiary creep consistent with Voight's law.
  - The mass fails as one connected body at 150 mm/day. The backscarp is then unloaded.

### 3. Remote sensing (`pwt/insar.py`)

- **Geometry:** Sentinel-1 ascending (heading −12.5°, 39° incidence) and descending (192.5°, 36°), right-looking, wavelength 55.46 mm.
- **Visibility:** radar shadow and layover come from the lidar normals. Coherence falls with foreshortening, steep faces and active haulage on the pit floor.
- **Atmosphere:**
  - A seasonal stratified delay proportional to elevation. It matters here because of the 1.5 km of relief.
  - A turbulent screen with a power-law spectrum (β = 8/3).
- **Phase aliasing:** a series breaks when line-of-sight change exceeds λ/4 (13.9 mm) between passes. This is why fast precursors need ground radar.
- **Corrections:** per-pass elevation-delay regression, referencing to stable ground outside the pit, a 3-pass temporal filter, and two-track decomposition into east-west and vertical motion.

### 4. Machine learning (`pwt/ml.py`)

- **Monte Carlo:** 32 realisations on the real terrain and weather. Each has a randomly placed, sized and weakened weak zone and its own strength field. In the published run, 7 of the 32 fail, so the model must also learn when a weak wall does not fail.
- **17 features per pixel and pass,** all observable in practice:
  - Velocity and acceleration over 36 and 96 days on both tracks
  - Loss of signal and coherence
  - Inter-ramp and face angles, depth and curvature
  - 30- and 90-day recharge, and groundwater level
- **Target:** the pixel fails within the next 60 days.
- **Model:** `HistGradientBoostingClassifier`, unweighted so that its probabilities stay calibrated.
- **Validation:** `GroupKFold` by realisation, so pixels of one slide never appear on both sides of a split. The report gives ROC-AUC, PR-AUC against the base rate, Brier score and permutation importance.
- **Operational scores:**
  - *Sustained lead time:* how long before failure the alarm switches on and stays on.
  - *False-alarm share:* passes in which a stable wall crosses 50 %.
- **Anomaly detection:** an Isolation Forest fitted on the first months of velocities and accelerations.

### 5. Forecast and decision (`pwt/forecast.py`, `web/index.html`)

- **Velocity:** a 3-day least-squares slope on the daily slope-radar series (0.3 mm noise).
- **Inverse velocity:** a linear fit of 1/v over a 21-day window. Its zero crossing is the forecast failure time. Voight's α is estimated from log acceleration against log velocity.
- **Uncertainty:** a 400-sample bootstrap gives the 5–95 % band. The web page runs the same algorithm in JavaScript for any point you click.
- **Decision support:**
  - **Trigger levels:** green below 1 mm/day; amber from 1 mm/day or an AI risk of 50 % or more; red from 10 mm/day or a forecast failure within 7 days.
  - **Risk matrix:** likelihood from the forecast lead time and the AI risk, combined with the consequence you choose. Each cell maps to its actions.

## Adapting it to another site

All site settings live in `pwt/config.py`:

```python
SITE_NAME = "Bingham Canyon"
SITE_LAT, SITE_LON = 40.5230, -112.1500
CRS = "EPSG:32612"                 # UTM zone of the site
SIZE_M = 5504.0                    # side of the square study area, metres
BBOX_LONLAT = (-112.186, 40.497, -112.114, 40.549)
START, END = "2023-01-01", "2024-12-31"
```

1. Set the coordinates, UTM zone, bounding box and date range.
2. Delete the cached files in `data/work/`.
3. Run `run_pipeline.py`.

USGS 3DEP lidar covers the United States only. Elsewhere, change `lidar_dtm` in `pwt/ingest.py` to read `cop-dem-glo-30` (30 m), which is global. Benches will then not be resolved. Move the weak zone (`Params.weak_centre` in `pwt/geomech.py`) onto a wall of the new pit.

## Project structure

```
pit-wall-twin/
├── pwt/
│   ├── config.py      site, grids (256 analysis, 512 mesh, 2048 texture), dates, folders
│   ├── ingest.py      Planetary Computer STAC + windowed COG reads, Open-Meteo weather
│   ├── geomech.py     terrain derivatives, hydrology, strength, factor of safety, creep, failure
│   ├── insar.py       Sentinel-1 forward model, corrections, decomposition
│   ├── ml.py          Monte Carlo sampling, features, classifier, validation, lead time, anomalies
│   ├── forecast.py    velocity, inverse velocity, Voight alpha, bootstrap
│   └── export.py      packs arrays as lossless PNGs for the web, builds the texture
├── run_pipeline.py    end-to-end run
├── tests/             unit tests
├── web/
│   ├── index.html     the 3D twin (three.js, no build step)
│   └── data/          exported twin data (meta.json + PNG-packed arrays + texture)
├── data/work/         download cache, weather.csv, summary.json (rasters ignored by git)
├── docs/              README images
└── prototype/         the first single-page concept
```

**Why the arrays are PNG files:** each numeric array (int16 displacements, uint8 probabilities and so on) is packed byte for byte into the RGB channels of a PNG. That lets the twin be hosted on any static host that only serves standard web types. The page unpacks it with `createImageBitmap(…, {colorSpaceConversion: 'none'})`, and the pipeline checks the round trip.

## Testing

```powershell
.venv\Scripts\python -m pytest -q tests
```

The 14 tests cover:

- **Forecasting:** recovering a known failure time; the bootstrap band containing the truth under noise; no false forecast for a decelerating slope; Voight α ≈ 2.
- **InSAR:** unit line-of-sight vectors with the right look direction; no shadow or layover on flat ground; decomposition inverting the projection; atmospheric correction removing an elevation-correlated delay.
- **Mechanics:** the factor of safety falling with pore pressure and slope; depression filling; the snowpack storing winter precipitation and groundwater rising after melt.

## Limitations

- **Ground movement is modelled, not measured.** The terrain, imagery and weather are real. The weak zone, the failure and every radar reading are simulated.
- **2D infinite-slope mechanics.** There is no 3D limit-equilibrium analysis, no structural kinematics (planar, wedge, toppling) and no stress redistribution beyond backscarp unloading.
- **Hydrology is a single lumped reservoir.** It does not model a groundwater flow field or dewatering wells.
- **The InSAR model is simplified.** It does not model orbital errors, DEM errors or phase-unwrapping errors beyond the aliasing limit.
- **The ML model learns from this simulator.** Its scores describe how well it detects the simulated physics, not real-world skill. Real deployment would need real failure histories and site calibration.
- **This is not a safety system.** Do not use it to make operational decisions.

## Roadmap

- Load real InSAR time series (NASA OPERA DISP-S1 or EGMS) behind the same `Stack` interface.
- 3D limit-equilibrium and kinematic analysis from mapped structures.
- Optical change detection on Sentinel-2 for rockfall and mining progress.
- A streaming backend (FastAPI + WebSocket) so the twin can follow a live feed.
- Probability calibration (isotonic) and alarm-threshold optimisation against cost of downtime.

## Data sources and attribution

- **USGS 3D Elevation Program (3DEP) lidar,** public domain, accessed through the Microsoft Planetary Computer.
- **Sentinel-2:** contains modified Copernicus Sentinel data (2024), accessed through the Microsoft Planetary Computer.
- **Copernicus DEM GLO-30** (gap filling): © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
- **Weather:** [Open-Meteo](https://open-meteo.com/) historical weather API (CC BY 4.0), based on ERA5 reanalysis from the Copernicus Climate Change Service.

### Key references

- Fukuzono, T. (1985). A new method for predicting the failure time of a slope. *Proc. 4th International Conference and Field Workshop on Landslides*, Tokyo.
- Voight, B. (1988). A method for prediction of volcanic eruptions. *Nature*, 332, 125–130.
- Barnes, R., Lehman, C., Mulla, D. (2014). Priority-flood: an optimal depression-filling and watershed-labeling algorithm. *Computers & Geosciences*, 62, 117–127.
- Hanssen, R. F. (2001). *Radar Interferometry: Data Interpretation and Error Analysis*. Kluwer.
- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation Forest. *Proc. IEEE ICDM*.

## Licence

The code is released under the [MIT Licence](LICENSE). The bundled data keeps the terms of its sources, listed under [Data sources and attribution](#data-sources-and-attribution).
