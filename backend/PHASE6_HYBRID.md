# Phase 6 - Hybrid XGBoost Surrogate + Elmer FEM Verification

Phase 6 is an **optional screening layer** on top of the Elmer-authoritative workflow.
It never replaces Elmer FEM and never contributes numbers to the 5-page PDF report.

## Workflow

1. Build the Phase 2-4 layout plan (`build_layout_plan`): climate class, sun study,
   recommended orientation, material strategy and modified design.
2. Generate a bounded candidate pool (`generate_candidates`):
   - candidate 0 = submitted design (untouched);
   - the climate-responsive envelope taken from the plan;
   - curated per-climate material palettes from `optimization_service.py`
     (adobe / rammed earth / AAC / conventional brick, XPS / straw-wood-wool / none,
     low-E / clear double / single glazing, climate-specific solar absorptance and
     infiltration);
   - orientations: submitted, recommended, 0, 90, 180, 270 degrees (deduplicated).
   - **Footprint, height and window geometry are fixed** for every candidate.
3. Extract the frozen 79-feature vector (`surrogate_features.py`) and score every candidate
   with six native XGBoost boosters (`surrogate_service.py`). This takes milliseconds.
4. Rank candidates with a transparent climate-specific weighted objective (min-max normalised
   per target across the pool; cold / hot / temperate weights and directions are returned in
   the API response).
5. Re-simulate the **highest-ranked candidate in Elmer FEM** via
   `ThermalSimulationService.execute_simulation` with the standard transient setup
   (3 spin-up days + 24 h reporting day).
6. Return:
   - surrogate status / provenance and disclaimer;
   - objective definition, baseline, top-N shortlist with labelled surrogate estimates;
   - selected candidate and Elmer verification metrics;
   - surrogate residuals for the winner (estimate minus Elmer; screening transparency only).

If `verify=false` is requested, Elmer is skipped and `verification` is `null` - the UI always
requests verification.

## Report policy

- `backend/report_pdf.py` and `backend/analysis_service.py` do **not** import any Phase 6
  module; a regression test asserts this.
- Only Elmer FEM results are authoritative. Surrogate values are labelled
  "XGBoost surrogate estimate (screening only, not a verified simulation)" in API responses
  and UI, and are never written into the 5-page PDF dossier.
- The core `/api/analysis/run` and `/api/analysis/report.pdf` flows are unchanged.

## Files

| File | Role |
|---|---|
| `backend/surrogate_features.py` | Frozen `FEATURE_NAMES` (79), `TARGET_NAMES` (6), feature/target extraction shared by training and runtime |
| `backend/surrogate_service.py` | Optional-runtime XGBoost loader, cached model, prediction clamping, status card, `SurrogateUnavailableError` |
| `backend/optimization_service.py` | Climate palettes, candidate generator, ranking objective, `HybridOptimizationService` |
| `backend/training/train_surrogate_xgboost.py` | Real-Elmer dataset generator + XGBoost trainer + CV/metrics/artefact writer |
| `backend/models/surrogate/` | `metadata.json` + `<target>.json` XGBoost boosters (generated) |
| `backend/training/runs/surrogate_xgboost/` | `elmer_dataset.json`, `training_metrics.json`, generation log (generated) |
| `backend/main.py` | `GET /api/analysis/optimize/status`, `POST /api/analysis/optimize` |
| `frontend/src/components/results/HybridOptimizerPanel.tsx` | Results-page panel: status, run button, Elmer-verified winner, shortlist |
| `backend/tests/test_phase6_surrogate.py` | Contract, candidates, ranking, orchestration, API, report isolation and frontend wiring tests |

## API

### `GET /api/analysis/optimize/status`

Returns availability plus provenance. Important fields:

- `available: bool`, `reason` when unavailable
- `xgboost_installed`, `xgboost_version`
- `model_version`, `trained_at`, `n_samples`, `n_features`
- `metrics.cv`, `metrics.cv_overall`, `metrics.train`
- `top_features`, `label_source`
- `disclaimer`, `report_policy`

If `xgboost` is not installed or artefacts are missing, the endpoint still returns HTTP 200
with `available=false` and a reason; core endpoints keep working.

### `POST /api/analysis/optimize`

Request body is `HybridOptimizationRequest`:

```json
{
  "design": { "...ShelterDesign...": "..." },
  "rooms": null,
  "floorplan_id": null,
  "top_n": 8,
  "verify": true
}
```

Errors use the same envelope as other analysis routes, with `error_code` in `detail`:

| Status | `error_code` | Meaning |
|---|---|---|
| 503 | `SURROGATE_UNAVAILABLE` | XGBoost or trained surrogate artefacts missing / incomplete |
| 500 | `SURROGATE_PREDICTION_FAILED` | Feature-order mismatch / malformed booster / scoring failure |
| 422 | `WEATHER_UNAVAILABLE`, `MATERIAL_UNAVAILABLE` | Verified climate/material data missing |
| 503 | `ELMER_NOT_CONFIGURED`, `DATABASE_ERROR` | Elmer or MySQL unavailable |
| 500 | `ELMER_EXECUTION_FAILED` | Winner verification failed in Elmer |

## Targets

| Target | Unit | Notes |
|---|---|---|
| `min_indoor_temp_c` | deg C | Coldest reporting-day indoor temperature |
| `max_indoor_temp_c` | deg C | Warmest reporting-day indoor temperature |
| `mean_indoor_temp_c` | deg C | Reporting-day mean |
| `total_heat_loss_kwh` | kWh | 24 h outward heat loss |
| `thermal_damping_ratio` | ratio | Clamped to `[0, 0.95]` at prediction |
| `comfortable_percent` | % | Share of reporting-day hours in 18-27 deg C, clamped to `[0, 100]` |

Targets are extracted by `extract_targets` from completed `ThermalSimulationResult` objects
(Elmer hourly probes); comfort-band hours use the same 18-27 deg C band as the report.

## Training data and model artefacts

```powershell
$env:PYTHONPATH="."
# 120 resume-safe samples over the seeded climates; 6 workers
python backend/training/train_surrogate_xgboost.py --generate --samples 120 --workers 6
```

- Labels come **only** from completed real Elmer transient runs executed through
  `ThermalSimulationService` (3 spin-up days + 24 h reporting day). No fabricated labels and
  no surrogate-generated training data.
- Samples stratify across seeded climates (30% hot-climate allocation for Jaisalmer, rest cold
  zones), candidate palettes of each climate class, cardinal + continuous orientations,
  geometry/window dimensions, and advanced settings (solar absorptance, infiltration, internal
  gains, ground coupling). The random generator is index-deterministic, so generation resumes
  after interruption by rerunning the same command.
- `elmer_dataset.json` stores the design, features, targets and solved-simulation provenance
  (engine, solver version, mesh sizes, reporting window, elapsed time) for every sample.
- Training uses native `xgboost.Booster` (no scikit-learn/pandas): one `reg:squarederror`
  booster per target, shallow-tree small-data regularisation, and a 4-config grid selected by
  climate-stratified, target-bucketed 5-fold out-of-fold CV. `metadata.json` stores frozen
  feature/target order, CV and train metrics, selected params, target stats and top features.
- The runtime checks that `metadata.json` feature/target order exactly matches
  `surrogate_features.py`; drift raises `SURROGATE_PREDICTION_FAILED` instead of silently
  mis-scoring.

Current generated metrics and limitations are in
[`training/MODEL_STATUS.md`](training/MODEL_STATUS.md) (generated from artefacts by
`write_model_status.py`).

## Runtime / Docker

- `backend/requirements.txt` now includes `xgboost>=2.0.0`; rebuild the backend image after
  pulling (`docker compose up -d --build backend`). The core API and PDF report start even if
  XGBoost or artefacts are missing, and the status endpoint reports why.
- The live FastAPI process caches loaded boosters keyed on artefact file mtimes; replacing
  the files in `backend/models/surrogate/` is picked up automatically on the next request.

## Limitations

- Surrogate estimates are screening-only; only the winning candidate is verified in Elmer.
- CV is climate-stratified but not leave-climate-out; predictions for weather zones, materials,
  geometries or advanced settings outside the sampled training envelope are extrapolations.
- Candidate search is bounded to curated palettes and six orientations at fixed footprint/window
  geometry; it is not a free-form building-mass optimizer.
- The 5-page PDF remains unchanged and Elmer-authoritative.
