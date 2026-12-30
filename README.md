# AASHRAY — Mitti Se Mausam Tak
### Software Based Model Development for Design of Area Specific Shelter for Thermal Comfort Maintenance
**Problem Statement:** SIH26051 • **Organization:** DRDO

---

## 🏛️ Project Overview
**AASHRAY** is a responsive web application designed for architects and shelter engineers to design climate-responsive shelters, simulate their 24-hour transient thermal dynamics, diagnose envelope heat-loss pathways, and obtain physics-backed design improvements using local earth materials.

### Core Workflow:
$$\text{DESIGN A SHELTER} \longrightarrow \text{SIMULATE THERMAL PERFORMANCE} \longrightarrow \text{UNDERSTAND THE RESULT} \longrightarrow \text{IMPROVE THE DESIGN}$$

---

## 🌿 Branding & Visual Identity
- **Name:** AASHRAY (*Shelter*)
- **Subtitle:** Mitti Se Mausam Tak (*From Local Soil to Climate Resilience*)
- **Tagline:** *"Design a shelter for its climate."*
- **Color Tokens:**
  - Deep Forest Green (`#064C42`) & Dark Teal (`#0B6257`)
  - Leaf Green (`#4CAF50`)
  - Earth Brown (`#9A4E16`)
  - Warm Cream (`#F8F7EF`) & Soft Mint (`#E6F2E7`)
  - Soft Blue (`#DDEEFF`) & Solar Yellow (`#FFF2A8`)

---

## 🚀 Quick Start Guide

### 1. Backend (Python + FastAPI)
```bash
# Install dependencies
pip install -r backend/requirements.txt

# Run automated physics tests
python -m pytest backend/tests

# Start the simulation API server
python run_backend.py
# -> Running on http://localhost:8000 (Docs: http://localhost:8000/docs)
```

### 2. Frontend (React + TypeScript + Tailwind CSS + Three.js)
```bash
cd frontend

# Install dependencies
npm install

# Start Vite dev server
npm run dev
# -> Running on http://localhost:5173
```

---

## 🧠 Floor Plan AI Layer (YOLO26 + Qwen2.5-VL)

Uploaded floor plans are first measured deterministically with OpenCV
(walls, envelope, drawing scale, dimensions, rooms). An additive AI layer
then runs:

- **YOLO26** (Ultralytics) for architectural object detection, and
- **Qwen2.5-VL** for semantic building understanding — building type, rooms
  with suggested roles, entrances, windows, features, visible text, north
  orientation notes and uncertainties.

The AI layer never invents dimensions or overwrites measured geometry: Qwen
room boxes are mapped onto OpenCV rooms only as non-binding review hints.
Missing models degrade cleanly to a deterministic CV understanding. See
[`backend/AI_FLOORPLAN.md`](backend/AI_FLOORPLAN.md) for setup, environment
variables, endpoints and the YOLO26 checkpoint contract, and
[`backend/training/MODEL_STATUS.md`](backend/training/MODEL_STATUS.md) for the
current trained checkpoint, verified test metrics and Qwen fine-tuning status.

**Real-plan training data (CubiCasa5K):** the training pipeline also converts
the 5,000 real annotated floor plans of
[CubiCasa5K](https://zenodo.org/records/2613548) into a hybrid dataset
(4,600 / 460 / 440 train/val/test, CubiCasa5K + the synthetic AASHRAY plans)
and ships GPU notebooks for full YOLO26 and Qwen2.5-VL-3B QLoRA training:
`backend/training/cubicasa5k_yolo_colab.ipynb` and
`backend/training/cubicasa5k_qwen_colab.ipynb`. CubiCasa5K is licensed for
**non-commercial** use (CC BY-NC-SA 4.0 / CC BY-NC 4.0; attribution: Kalervo et
al., 2019); checkpoints trained on it inherit those terms. Conversion, training
and side-by-side installation steps are in
[`backend/training/README.md`](backend/training/README.md).

### Step 3 floor-plan calibration (never guessed)

Uploading a plan on Step 3 ("How big is the shelter?") now locates rooms and
resolves real-world size in a fixed priority order:

1. **Printed overall dimensions** (OCR via optional `rapidocr-onnxruntime`):
   explicit-unit labels such as `9.0 m` / `4.6 m` near the envelope edges.
   `length_m` = horizontal left→right span (frontage), `width_m` = vertical
   top→bottom span. Both axes must agree within 15%; area labels (`m2`, `sq m`)
   are rejected; conflicting labels leave the plan uncalibrated with an
   explanation. A single labelled axis derives the other proportionally.
2. **Explicit user reference** — a known side length in metres plus which side
   it is (`reference_side`: `frontage` = horizontal, `depth` = vertical,
   `longer` / `shorter`; omitted defaults to `longer` when
   `reference_pixel_span` is given, otherwise `frontage`).
3. **Architectural drawing scale** (`1:50`, `1:100`, …) — only when the file has
   a trustworthy physical DPI: PDFs (rendered at 144 DPI) or raster images with
   embedded print DPI ≥ 150. Plain PNG/JPG screenshots and AI-generated images
   without DPI metadata stay uncalibrated with a clear message (no assumed 96 DPI).
4. Otherwise the plan stays **uncalibrated** (`has_dimensions=false`): rooms are
   shown with names, roles and percentage positions, and saving rooms in metres
   is blocked until a calibration is supplied.

Room labels printed on the plan (e.g. `BEDROOM`, `DINING`, `TOILET`) are read
from the OCR tokens and mapped to roles (still flagged `role_source="ocr_label"`
for architect review); geometry is never changed by OCR. OCR can be disabled
with `AASHRAY_FLOORPLAN_OCR=0` or by omitting the optional package.

## Phase 6 Hybrid Optimizer (XGBoost screening + Elmer verification)

Phase 6 adds an optional envelope optimizer on top of the Elmer-authoritative workflow:

1. The climate-responsive layout / sun / material plan is built as in Phases 1-5.
2. Valid envelope candidates are generated with the **same uploaded footprint and window geometry**:
   the current design, the climate-responsive envelope, and curated material/orientation alternatives
   (current + 0/90/180/270 degrees, deduplicated).
3. A trained **XGBoost booster ensemble** (one native `Booster` per target) scores each candidate in
   milliseconds; candidates are ranked with a transparent climate-specific weighted objective. These
   values are **screening estimates only**.
4. The top-ranked candidate is re-simulated in **Elmer FEM** (3 spin-up days + 24 h reporting day)
   and returned as the authoritative winner, with surrogate residuals shown only for screening
   transparency.

Surrogate estimates never enter the 6-page PDF report; `report_pdf.py` and `analysis_service.py`
do not import any Phase 6 module. If XGBoost or the trained artefacts are missing, the core API and
report still work and `POST /api/analysis/optimize` returns HTTP 503 with
`error_code: SURROGATE_UNAVAILABLE`.

- **API:** `GET /api/analysis/optimize/status`, `POST /api/analysis/optimize`
- **UI:** `HybridOptimizerPanel` on the Simulation Results page (clearly labels every estimate)
- **Artefacts:** `backend/models/surrogate/metadata.json` + `<target>.json` boosters
- **Training data:** real Elmer transient runs only (`backend/training/runs/surrogate_xgboost/elmer_dataset.json`)
- **Implementation notes:** [`backend/PHASE6_HYBRID.md`](backend/PHASE6_HYBRID.md)
- **Trained metrics:** [`backend/training/MODEL_STATUS.md`](backend/training/MODEL_STATUS.md)

```powershell
$env:PYTHONPATH="."
# Resume-safe: generates real Elmer samples (default 120) and trains/installs the surrogate
python backend/training/train_surrogate_xgboost.py --generate --samples 120 --workers 4
# Re-train from the existing Elmer dataset only
python backend/training/train_surrogate_xgboost.py
```

Docker note: the backend image installs `backend/requirements.txt`, which now includes
`xgboost>=2.0.0`; rebuild the backend container after pulling these changes
(`docker compose up -d --build backend`).

---

## 🔬 Physics & Engineering Model

Steady-periodic multi-day transient heat conduction is solved with the
**Elmer FEM** solver (authoritative physics engine) using site-specific
weather, NOAA solar geometry, sol-air boundary conditions and the selected
earth/envelope materials.
$$\rho \cdot C_p \cdot \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q$$

Envelope Conduction & Sol-Air Boundary Balance:
$$Q_{\text{envelope}} = \sum U_i \cdot A_i \cdot (T_{\text{sol-air}, i} - T_{\text{indoor}})$$

Where:
- $\rho$: Density ($\text{kg/m}^3$)
- $C_p$: Specific Heat Capacity ($\text{J/kg}\cdot\text{K}$)
- $k$: Thermal Conductivity ($\text{W/m}\cdot\text{K}$)
- $U$: Thermal Transmittance ($\text{W/m}^2\text{K}$)
- $A$: Surface Area ($\text{m}^2$)
- $T_{\text{sol-air}}$: Sol-Air Temperature including solar radiation absorption ($\alpha \cdot I_{\text{global}} / h_{\text{out}}$)

---

## 📦 Application Pages & Features
1. **Home:** Architectural landing hero with interactive heat/wind cross-section diagram and 4-step workflow.
2. **Onboarding Wizard:** 5-step creator (Location $\rightarrow$ Typology $\rightarrow$ Floor Plan upload & AI understanding $\rightarrow$ Materials $\rightarrow$ Compass Orientation).
3. **Dashboard:** Clean 2-card interface (*Design Your Shelter* & *Check Thermal Performance*) with active project status.
4. **Design Shelter Studio:** 2-column parametric studio with interactive Three.js 3D model, solar angles, wind vectors, heat arrows, and collapsible Advanced Engineering settings.
5. **Thermal Simulation:** Pre-flight checklist and Elmer FEM multi-day transient solve with spin-up and reporting day.
6. **Simulation Results:** True critical-hour temperatures from the Elmer output, 24-hr temperature curve, component-wise heat-loss breakdown, and the Phase 6 hybrid optimizer panel (XGBoost-screened shortlist + Elmer-verified winner; estimates labelled screening-only).
7. **Design Comparison:** Existing vs. climate-modified design with sun orientation, ideal room placement and envelope changes.
8. **Design Report:** 6-page PDF dossier — (1) thermal calculation, (2) sun orientation & ideal room placement, (3) existing vs. modified floor plan, (4) climate-responsive materials, (5) before/after verification, (6) clickable 2D top-view heat-flow map (linked from Page 1).
9. **About:** Philosophy, DRDO SIH26051 problem statement and physics methodology.

---

## 🔒 Data Transparency Notice
Simulation results are calculated with the **Elmer FEM** finite-element solver (multi-day transient conduction with sol-air boundary conditions) and labeled transparently in compliance with DRDO design evaluation guidelines. Floor plan AI (YOLO26 + Qwen2.5-VL) is an additive interpretation layer; measured dimensions and simulation numbers always come from the deterministic geometry engine and Elmer. The Phase 6 XGBoost surrogate is trained on real Elmer runs and used only to screen/rank candidate envelopes; the winning candidate is always verified in Elmer and surrogate estimates are never written into the 6-page PDF report.
