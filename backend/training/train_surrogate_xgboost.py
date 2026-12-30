"""Phase 6 - generate a real Elmer FEM dataset and train the XGBoost surrogate.

Every training label is produced by an actual Elmer transient run (3 spin-up
days + 24 h reporting day) through ``ThermalSimulationService`` - no synthetic
labels, no surrogate-in-the-loop data.  The trained boosters screen envelope
candidates in the optimizer; only the winner is re-verified in Elmer and the
5-page PDF report never uses surrogate numbers.

Usage::

    # Generate 120 real-Elmer samples (resumable) and train
    python backend/training/train_surrogate_xgboost.py --generate --samples 120 --workers 4

    # Re-train from an existing dataset
    python backend/training/train_surrogate_xgboost.py

Outputs::

    backend/training/runs/surrogate_xgboost/elmer_dataset.json
    backend/training/runs/surrogate_xgboost/training_metrics.json
    backend/models/surrogate/metadata.json
    backend/models/surrogate/<target>.json  (one XGBoost booster per target)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_RUN_DIR = _TRAINING_DIR / "runs" / "surrogate_xgboost"
DEFAULT_DATASET = DEFAULT_RUN_DIR / "elmer_dataset.json"
DEFAULT_METRICS = DEFAULT_RUN_DIR / "training_metrics.json"
DEFAULT_MODEL_DIR = _REPO_ROOT / "backend" / "models" / "surrogate"

# Training uses exactly the same candidate palettes the optimizer screens.
from backend.optimization_service import PALETTES_BY_CLASS  # noqa: E402
from backend.surrogate_features import (  # noqa: E402
    FEATURE_NAMES,
    TARGET_NAMES,
    extract_design_features,
    extract_targets,
)
from backend.thermal_simulation.simulation_models import ThermalSimulationRunRequest  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_climates() -> List[Dict[str, Any]]:
    """Load real verified reference climates from the seeded database."""
    from backend.database import SessionLocal
    from backend import crud
    from backend.weather_service import get_verified_reference_climates

    try:
        with SessionLocal() as db:
            rows = crud.get_climates(db)
        # Keep only climates with full hourly weather arrays for Elmer.
        usable = [
            r for r in rows
            if r.get("hourly_outdoor_temp") and r.get("hourly_solar_irradiance")
        ]
        if usable:
            return usable
    except Exception as exc:  # pragma: no cover - DB unavailable
        print(f"[warn] database climates unavailable ({exc}); using built-in verified references", flush=True)
    return get_verified_reference_climates()


def _load_materials() -> Dict[str, List[Dict[str, Any]]]:
    from backend.database import SessionLocal
    from backend import crud
    from backend.material_service import get_verified_materials_catalog

    try:
        with SessionLocal() as db:
            mats = crud.get_materials_dict(db)
        if mats and all(mats.get(g) for g in ("wall_materials", "roof_materials", "insulation_materials", "glazing_types")):
            return mats
    except Exception as exc:  # pragma: no cover - DB unavailable
        print(f"[warn] database materials unavailable ({exc}); using built-in verified catalogue", flush=True)
    return get_verified_materials_catalog()


def _pick_climate(
    rng: random.Random,
    climates: Sequence[Mapping[str, Any]],
    hot_share: float,
    temperate_share: float,
) -> Mapping[str, Any]:
    from backend.layout_service import classify_climate

    groups: Dict[str, List[Mapping[str, Any]]] = {"cold": [], "hot": [], "temperate": []}
    for c in climates:
        groups[classify_climate(dict(c))["climate_class"]].append(c)
    weights: List[Tuple[str, float]] = []
    if groups["hot"]:
        weights.append(("hot", hot_share))
    if groups["temperate"]:
        weights.append(("temperate", temperate_share))
    cold_weight = 1.0 - sum(w for _, w in weights)
    if groups["cold"] and cold_weight > 0:
        weights.append(("cold", cold_weight))
    if not weights:
        weights = [("cold", 1.0)]
        groups["cold"] = list(climates)
    total = sum(w for _, w in weights)
    r = rng.random() * total
    upto = 0.0
    chosen = weights[-1][0]
    for name, w in weights:
        upto += w
        if r <= upto:
            chosen = name
            break
    return rng.choice(groups[chosen])


def build_sample_spec(
    index: int,
    seed: int,
    climates: Sequence[Mapping[str, Any]],
    materials: Mapping[str, Any],
    hot_share: float,
    temperate_share: float,
    spin_up_days: int,
    duration_hours: int,
) -> Dict[str, Any]:
    """Deterministically build one training sample request from its index."""
    from backend.layout_service import classify_climate
    from backend.models import AdvancedSettings, ShelterDesign

    rng = random.Random(seed * 100003 + index * 7919 + 101)
    climate = dict(_pick_climate(rng, climates, hot_share, temperate_share))
    climate_profile = classify_climate(climate)
    climate_class = str(climate_profile["climate_class"])
    table = PALETTES_BY_CLASS.get(climate_class, PALETTES_BY_CLASS["temperate"])
    palette = rng.choice(table)

    length = round(rng.uniform(3.0, 7.5), 2)
    width = round(rng.uniform(2.5, 5.5), 2)
    height = round(rng.uniform(2.4, 3.4), 2)
    if length * width < 10.0:
        length = round(10.0 / width + 0.2, 2)

    # 60% cardinal orientations (what the optimizer searches), 40% continuous.
    if rng.random() < 0.6:
        orientation = float(rng.choice([0.0, 90.0, 180.0, 270.0]))
    else:
        orientation = round(rng.uniform(0.0, 360.0) % 360.0, 1)

    # Mostly 1-3 windows, some 0 and 4, so the surrogate learns window effects.
    window_count = rng.choice([0, 1, 2, 2, 2, 3, 3, 4])
    window_width = round(rng.uniform(0.6, min(1.6, max(0.6, length / 3.5))), 2)
    window_height = round(rng.uniform(0.6, min(1.5, max(0.6, height * 0.5))), 2)

    if rng.random() < 0.15:
        alpha_override: Optional[float] = None
    else:
        alpha = palette.solar_absorptance
        if rng.random() < 0.25:
            alpha += rng.uniform(-0.03, 0.03)
        alpha_override = round(max(0.15, min(0.95, alpha)), 2)

    ach = float(palette.infiltration_ach)
    if rng.random() < 0.25:
        ach += rng.uniform(-0.12, 0.15)
    ach = round(max(0.35, min(1.3, ach)), 2)

    design = ShelterDesign(
        id=f"surrogate_train_{index:04d}",
        name=f"Surrogate training sample {index:04d}",
        location_id=str(climate.get("id")),
        shelter_type="Training sample",
        length_m=length,
        width_m=width,
        height_m=height,
        orientation_deg=orientation,
        wall_material_id=palette.wall,
        roof_material_id=palette.roof,
        insulation_id=palette.insulation,
        window_count=int(window_count),
        window_width_m=window_width,
        window_height_m=window_height,
        glazing_id=palette.glazing,
        advanced_settings=AdvancedSettings(
            solar_absorptance_override=alpha_override,
            internal_convection_coeff=8.0,
            external_convection_coeff=22.0,
            infiltration_rate_ach=ach,
            internal_heat_gain_w=round(rng.uniform(100.0, 300.0), 1),
            ground_coupling_factor=round(rng.uniform(0.55, 0.85), 2),
            time_step_sec=3600,
        ),
    )
    features = extract_design_features(design, climate, materials)
    return {
        "sample_id": f"sample_{index:04d}",
        "index": index,
        "climate_id": str(climate.get("id")),
        "climate_name": climate.get("name"),
        "climate_class": climate_class,
        "palette_id": palette.palette_id,
        "design": design.model_dump(mode="json"),
        "features": features,
        "climate": climate,
        "spin_up_days": int(spin_up_days),
        "duration_hours": int(duration_hours),
    }


def _run_elmer_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entrypoint: run one transient Elmer simulation and return targets."""
    from backend.models import ShelterDesign
    from backend.thermal_simulation.simulation_service import ThermalSimulationService

    payload: Dict[str, Any] = {
        "sample_id": job["sample_id"],
        "ok": False,
        "error": None,
    }
    t0 = time.perf_counter()
    try:
        design = ShelterDesign(**job["design"])
        service = ThermalSimulationService()
        result = service.execute_simulation(
            ThermalSimulationRunRequest(
                design=design,
                simulation_type="transient",
                spin_up_days=int(job.get("spin_up_days", 3)),
                duration_hours=int(job.get("duration_hours", 24)),
                climate_override=job["climate"],
            )
        )
        targets = extract_targets(result)
        payload.update({
            "ok": True,
            "targets": targets,
            "simulation": {
                "simulation_id": result.simulation_id,
                "engine": result.engine_used,
                "status": result.status,
                "solver_version": result.solver_metadata.solver_version,
                "mesh_nodes": result.solver_metadata.mesh_nodes,
                "mesh_elements": result.solver_metadata.mesh_elements,
                "solver_execution_sec": result.solver_metadata.execution_time_sec,
                "hourly_points": len(result.hourly_data),
                "reporting_window": result.reporting_window,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            },
        })
    except Exception as exc:  # worker must report failures, not crash the pool
        payload.update({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        })
    return payload


def _dataset_config(args: argparse.Namespace, climates: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "seed": int(args.seed),
        "hot_share": float(args.hot_share),
        "temperate_share": float(args.temperate_share),
        "spin_up_days": int(args.spin_up_days),
        "duration_hours": int(args.duration_hours),
        "climate_ids": [str(c.get("id")) for c in climates],
    }


def _load_or_init_dataset(
    path: Path,
    args: argparse.Namespace,
    climates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    from backend.layout_service import classify_climate

    cfg = _dataset_config(args, climates)
    if path.exists() and not args.fresh:
        data = json.loads(path.read_text(encoding="utf-8"))
        existing_cfg = data.get("generation_config") or {}
        keys = ("seed", "hot_share", "temperate_share", "spin_up_days", "duration_hours", "climate_ids")
        mismatched = [k for k in keys if existing_cfg.get(k) != cfg.get(k)]
        if mismatched:
            raise SystemExit(
                f"Existing dataset {path} was generated with a different config ({mismatched}). "
                "Use --fresh (overwrites) or --dataset <new path>."
            )
        return data
    return {
        "dataset_version": 1,
        "label_source": (
            "Real Elmer FEM transient simulations (3 spin-up days + 24 h reporting day) "
            "executed through ThermalSimulationService; no synthetic labels."
        ),
        "generation_config": cfg,
        "climates": [
            {
                "id": c.get("id"),
                "name": c.get("name"),
                "climate_class": classify_climate(dict(c))["climate_class"],
            }
            for c in climates
        ],
        "requested_samples": int(args.samples),
        "completed_samples": 0,
        "updated_at": _utc_now(),
        "samples": [],
    }


def generate_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    dataset_path = Path(args.dataset).resolve()
    climates = _load_climates()
    materials = _load_materials()
    dataset = _load_or_init_dataset(dataset_path, args, climates)
    dataset["requested_samples"] = max(int(dataset.get("requested_samples") or 0), int(args.samples))
    existing = {s["sample_id"]: s for s in dataset.get("samples") or []}
    print(
        f"[dataset] {dataset_path} | existing={len(existing)} | requested={args.samples} | "
        f"climates={[c.get('id') for c in climates]}",
        flush=True,
    )

    todo_idx = [i for i in range(int(args.samples)) if f"sample_{i:04d}" not in existing]
    if not todo_idx:
        print("[dataset] all requested samples already present; nothing to run.", flush=True)
        return dataset

    jobs: List[Dict[str, Any]] = []
    specs_by_id: Dict[str, Dict[str, Any]] = {}
    for idx in todo_idx:
        spec = build_sample_spec(
            idx,
            seed=int(args.seed),
            climates=climates,
            materials=materials,
            hot_share=float(args.hot_share),
            temperate_share=float(args.temperate_share),
            spin_up_days=int(args.spin_up_days),
            duration_hours=int(args.duration_hours),
        )
        specs_by_id[spec["sample_id"]] = spec
        jobs.append({
            "sample_id": spec["sample_id"],
            "design": spec["design"],
            "climate": spec["climate"],
            "spin_up_days": spec["spin_up_days"],
            "duration_hours": spec["duration_hours"],
        })

    def _record(result: Dict[str, Any]) -> None:
        spec = specs_by_id[result["sample_id"]]
        existing[result["sample_id"]] = {
            "sample_id": spec["sample_id"],
            "climate_id": spec["climate_id"],
            "climate_name": spec["climate_name"],
            "climate_class": spec["climate_class"],
            "palette_id": spec["palette_id"],
            "design": spec["design"],
            "features": spec["features"],
            "targets": result["targets"],
            "simulation": result["simulation"],
        }
        sorted_samples = [existing[k] for k in sorted(existing)]
        dataset["samples"] = sorted_samples
        dataset["completed_samples"] = len(sorted_samples)
        dataset["updated_at"] = _utc_now()
        _atomic_write_json(dataset_path, dataset)

    total = len(jobs)
    done = 0
    failed: List[Dict[str, Any]] = []
    started = time.perf_counter()
    workers = max(1, int(args.workers))
    print(f"[dataset] running {total} Elmer transient simulations with {workers} worker(s)...", flush=True)

    if workers == 1:
        for job in jobs:
            res = _run_elmer_job(job)
            done += 1
            if res.get("ok"):
                _record(res)
                sim = res["simulation"]
                print(
                    f"[{done}/{total}] {res['sample_id']} ok in {sim['elapsed_sec']}s "
                    f"(targets min={res['targets']['min_indoor_temp_c']} "
                    f"max={res['targets']['max_indoor_temp_c']} loss={res['targets']['total_heat_loss_kwh']} kWh)",
                    flush=True,
                )
            else:
                failed.append(res)
                print(f"[{done}/{total}] {res['sample_id']} FAILED: {res['error']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_elmer_job, job): job["sample_id"] for job in jobs}
            for fut in as_completed(futures):
                sample_id = futures[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # pragma: no cover - pool-level failure
                    res = {"sample_id": sample_id, "ok": False, "error": f"Worker crashed: {exc}"}
                done += 1
                if res.get("ok"):
                    _record(res)
                    sim = res["simulation"]
                    elapsed_total = time.perf_counter() - started
                    rate = done / elapsed_total if elapsed_total > 0 else 0.0
                    eta = (total - done) / rate if rate > 0 else 0.0
                    print(
                        f"[{done}/{total}] {sample_id} ok in {sim['elapsed_sec']}s | "
                        f"elapsed={elapsed_total/60:.1f}m eta={eta/60:.1f}m | "
                        f"min={res['targets']['min_indoor_temp_c']} max={res['targets']['max_indoor_temp_c']} "
                        f"loss={res['targets']['total_heat_loss_kwh']} kWh comfort={res['targets']['comfortable_percent']}%",
                        flush=True,
                    )
                else:
                    failed.append(res)
                    print(f"[{done}/{total}] {sample_id} FAILED: {res.get('error')}", flush=True)

    if failed:
        print(f"[dataset] {len(failed)} sample(s) failed; rerun with --generate to retry only missing samples.", flush=True)
        for f in failed[:10]:
            print(f"  - {f.get('sample_id')}: {f.get('error')}", flush=True)
        raise SystemExit(1)
    print(f"[dataset] complete: {len(existing)} samples in {time.perf_counter() - started:.1f}s", flush=True)
    return dataset


# ---------------------------------------------------------------------------
# Training / evaluation (numpy + native XGBoost only)
# ---------------------------------------------------------------------------


def _metrics(y_true: Any, y_pred: Any) -> Dict[str, float]:
    import numpy as np

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else (1.0 if ss_res < 1e-12 else 0.0)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mae_pct_of_range": round(100.0 * mae / (float(np.max(yt) - np.min(yt)) or 1.0), 2),
    }


def _train_one(xgb: Any, X: Any, y: Any, params: Dict[str, Any], rounds: int, feature_names: Sequence[str]) -> Any:
    dtrain = xgb.DMatrix(X, label=y, feature_names=list(feature_names))
    return xgb.train(params, dtrain, num_boost_round=int(rounds))


def _make_folds(climate_labels: Sequence[str], y0: Any, n_folds: int, seed: int) -> Any:
    import numpy as np

    rng = np.random.RandomState(seed)
    folds = np.zeros(len(climate_labels), dtype=int)
    # Assign within each climate group so every fold covers every climate.
    order_by_climate: Dict[str, List[int]] = {}
    for i, label in enumerate(climate_labels):
        order_by_climate.setdefault(str(label), []).append(i)
    # Secondary stratification: sort within climate by the first target then round-robin.
    for label in sorted(order_by_climate):
        idxs = sorted(order_by_climate[label], key=lambda i: (float(y0[i]), i))
        # bucket by target quantile to spread the target range across folds
        buckets: List[List[int]] = [[] for _ in range(n_folds)]
        for pos, i in enumerate(idxs):
            buckets[pos % n_folds].append(i)
        for f, items in enumerate(buckets):
            for i in items:
                folds[i] = f
    # deterministic fold-label shuffle so fold 0 is not always the lowest target
    mapping = rng.permutation(n_folds)
    return mapping[folds]


def _evaluate_config(
    xgb: Any,
    X: Any,
    Y: Any,
    folds: Any,
    n_folds: int,
    params: Dict[str, Any],
    rounds: int,
    feature_names: Sequence[str],
) -> Dict[str, Any]:
    import numpy as np

    oof = np.zeros_like(Y, dtype=float)
    for fold in range(n_folds):
        val_mask = folds == fold
        train_mask = ~val_mask
        for t_idx in range(Y.shape[1]):
            booster = _train_one(xgb, X[train_mask], Y[train_mask, t_idx], params, rounds, feature_names)
            oof[val_mask, t_idx] = booster.predict(xgb.DMatrix(X[val_mask], feature_names=list(feature_names)))
    per_target: Dict[str, Dict[str, float]] = {}
    for t_idx, target in enumerate(TARGET_NAMES):
        m = _metrics(Y[:, t_idx], oof[:, t_idx])
        per_target[target] = m
    mean_r2 = float(np.mean([m["r2"] for m in per_target.values()]))
    mean_nmae = float(np.mean([m["mae_pct_of_range"] for m in per_target.values()]))
    # Group-fold diagnostic: train on all cold climates, evaluate on hot (and vice versa)
    # is intentionally not used for scoring; climate features must be represented in training.
    return {
        "cv": per_target,
        "cv_overall": {
            "mean_r2": round(mean_r2, 4),
            "min_r2": round(float(min(m["r2"] for m in per_target.values())), 4),
            "mean_mae_pct_of_range": round(mean_nmae, 2),
        },
        "oof": oof,
    }


PARAM_GRID: List[Dict[str, Any]] = [
    {"max_depth": 2, "min_child_weight": 3, "eta": 0.05, "subsample": 0.9, "colsample_bytree": 0.8, "num_boost_round": 260},
    {"max_depth": 3, "min_child_weight": 3, "eta": 0.05, "subsample": 0.9, "colsample_bytree": 0.8, "num_boost_round": 260},
    {"max_depth": 3, "min_child_weight": 2, "eta": 0.04, "subsample": 0.85, "colsample_bytree": 0.7, "num_boost_round": 340},
    {"max_depth": 4, "min_child_weight": 4, "eta": 0.04, "subsample": 0.85, "colsample_bytree": 0.7, "num_boost_round": 280},
]


def train_surrogate(args: argparse.Namespace) -> Dict[str, Any]:
    try:
        import numpy as np
        import xgboost as xgb
    except Exception as exc:
        raise SystemExit(f"Training requires numpy and xgboost>=2.0.0: {exc}")

    dataset_path = Path(args.dataset).resolve()
    if not dataset_path.exists():
        raise SystemExit(
            f"Dataset not found: {dataset_path}\nRun: python backend/training/train_surrogate_xgboost.py --generate --samples {args.samples}"
        )
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = dataset.get("samples") or []
    if len(samples) < 12:
        raise SystemExit(f"Need at least 12 real-Elmer samples to train; found {len(samples)}.")

    feature_names = list(FEATURE_NAMES)
    target_names = list(TARGET_NAMES)
    X = np.asarray(
        [[float(s["features"].get(f, 0.0)) for f in feature_names] for s in samples],
        dtype=float,
    )
    Y = np.asarray(
        [[float(s["targets"][t]) for t in target_names] for s in samples],
        dtype=float,
    )
    climate_labels = [str(s.get("climate_id")) for s in samples]

    n_folds = max(2, min(int(args.folds), len(samples) // 2))
    folds = _make_folds(climate_labels, Y[:, 0], n_folds, seed=int(args.seed))

    base_params: Dict[str, Any] = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "seed": int(args.seed),
        "nthread": max(1, min(4, os.cpu_count() or 1)),
        "verbosity": 0,
    }

    search_results: List[Dict[str, Any]] = []
    best_cfg: Optional[Dict[str, Any]] = None
    best_eval: Optional[Dict[str, Any]] = None
    for cfg in PARAM_GRID:
        t0 = time.perf_counter()
        params = {
            **base_params,
            "max_depth": int(cfg["max_depth"]),
            "min_child_weight": float(cfg["min_child_weight"]),
            "eta": float(cfg["eta"]),
            "subsample": float(cfg["subsample"]),
            "colsample_bytree": float(cfg["colsample_bytree"]),
            "lambda": 2.0,
            "alpha": 0.1,
        }
        ev = _evaluate_config(xgb, X, Y, folds, n_folds, params, int(cfg["num_boost_round"]), feature_names)
        entry = {
            "config": dict(cfg),
            "cv_overall": ev["cv_overall"],
            "seconds": round(time.perf_counter() - t0, 2),
        }
        search_results.append(entry)
        print(
            f"[train] grid {len(search_results)}/{len(PARAM_GRID)} {cfg} -> "
            f"mean_r2={ev['cv_overall']['mean_r2']} nMAE={ev['cv_overall']['mean_mae_pct_of_range']}% "
            f"({entry['seconds']}s)",
            flush=True,
        )
        score = (ev["cv_overall"]["mean_r2"], -ev["cv_overall"]["mean_mae_pct_of_range"])
        if best_eval is None or score > (
            best_eval["cv_overall"]["mean_r2"],
            -best_eval["cv_overall"]["mean_mae_pct_of_range"],
        ):
            best_cfg = cfg
            best_eval = ev

    assert best_cfg is not None and best_eval is not None
    best_params = {
        **base_params,
        "max_depth": int(best_cfg["max_depth"]),
        "min_child_weight": float(best_cfg["min_child_weight"]),
        "eta": float(best_cfg["eta"]),
        "subsample": float(best_cfg["subsample"]),
        "colsample_bytree": float(best_cfg["colsample_bytree"]),
        "lambda": 2.0,
        "alpha": 0.1,
    }
    rounds = int(best_cfg["num_boost_round"])
    print(f"[train] selected config: {best_cfg}", flush=True)

    model_dir = Path(args.model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    train_metrics: Dict[str, Dict[str, float]] = {}
    gain_accum = np.zeros(len(feature_names), dtype=float)
    weight_accum = np.zeros(len(feature_names), dtype=float)
    for t_idx, target in enumerate(target_names):
        booster = _train_one(xgb, X, Y[:, t_idx], best_params, rounds, feature_names)
        pred = booster.predict(xgb.DMatrix(X, feature_names=feature_names))
        train_metrics[target] = _metrics(Y[:, t_idx], pred)
        booster.save_model(str(model_dir / f"{target}.json"))
        score = booster.get_score(importance_type="gain")
        weight = booster.get_score(importance_type="weight")
        for f_idx, fname in enumerate(feature_names):
            gain_accum[f_idx] += float(score.get(fname, 0.0))
            weight_accum[f_idx] += float(weight.get(fname, 0.0))

    total_gain = float(np.sum(gain_accum)) or 1.0
    total_weight = float(np.sum(weight_accum)) or 1.0
    importance = sorted(
        [
            {
                "feature": fname,
                "gain_share": round(float(gain_accum[i] / total_gain), 5),
                "weight_share": round(float(weight_accum[i] / total_weight), 5),
            }
            for i, fname in enumerate(feature_names)
        ],
        key=lambda r: (-r["gain_share"], r["feature"]),
    )

    target_stats = {
        target: {
            "min": round(float(np.min(Y[:, i])), 4),
            "max": round(float(np.max(Y[:, i])), 4),
            "mean": round(float(np.mean(Y[:, i])), 4),
            "std": round(float(np.std(Y[:, i])), 4),
        }
        for i, target in enumerate(target_names)
    }
    climate_counts: Dict[str, int] = {}
    for s in samples:
        cid = str(s.get("climate_id"))
        climate_counts[cid] = climate_counts.get(cid, 0) + 1

    trained_at = _utc_now()
    metadata: Dict[str, Any] = {
        "model_name": "AASHRAY XGBoost envelope surrogate",
        "model_version": f"surrogate-v1.0.0-{len(samples)}s",
        "trained_at": trained_at,
        "xgboost_version": getattr(xgb, "__version__", None),
        "n_samples": len(samples),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "target_names": target_names,
        "dataset": {
            "path": str(dataset_path),
            "label_source": dataset.get("label_source"),
            "label_source_short": "real_elmer_transient_runs",
            "generated_at": dataset.get("updated_at"),
            "n_samples": len(samples),
            "n_climates": len(climate_counts),
            "climate_counts": climate_counts,
            "climate_ids": sorted(climate_counts.keys()),
            "design": "6 weather zones x candidate palette x orientation x geometry/window/advanced-settings sampling",
        },
        "training": {
            "algorithm": "native xgboost.Booster (one reg:squarederror booster per target)",
            "params": best_params,
            "num_boost_round": rounds,
            "cv_folds": n_folds,
            "cv_strategy": "climate-stratified, target-bucketed K-fold out-of-fold predictions",
            "seed": int(args.seed),
            "target_stats": target_stats,
            "hyperparameter_search": search_results,
        },
        "metrics": {
            "cv": best_eval["cv"],
            "cv_overall": best_eval["cv_overall"],
            "train": train_metrics,
            "train_note": "In-sample fit on the same Elmer runs; use cv metrics for generalisation.",
        },
        "top_features": importance[:20],
        "scope_and_limitations": [
            "Screening only: ranks candidate envelopes; the winner is always re-simulated in Elmer FEM.",
            "Trained on real Elmer transient runs over the seeded Indian climate zones and curated palettes.",
            "Predictions outside the sampled climate/material/geometry envelope are extrapolations.",
            "Surrogate predictions are never written into the 5-page PDF report.",
        ],
    }
    _atomic_write_json(model_dir / "metadata.json", metadata)
    metrics_payload = {
        "trained_at": trained_at,
        "dataset": metadata["dataset"],
        "training": metadata["training"],
        "metrics": metadata["metrics"],
        "top_features": importance[:20],
        "all_feature_importance": importance,
        "model_version": metadata["model_version"],
    }
    _atomic_write_json(Path(args.metrics).resolve(), metrics_payload)

    print(f"[train] wrote {model_dir / 'metadata.json'} + {len(target_names)} boosters", flush=True)
    print("[train] CV metrics:", flush=True)
    for target in target_names:
        m = best_eval["cv"][target]
        print(f"  {target:24s} MAE={m['mae']:.3f} RMSE={m['rmse']:.3f} R2={m['r2']:.3f} nMAE={m['mae_pct_of_range']:.1f}%", flush=True)
    print(f"  overall mean R2={best_eval['cv_overall']['mean_r2']:.3f}, mean nMAE={best_eval['cv_overall']['mean_mae_pct_of_range']:.1f}%", flush=True)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generate", action="store_true", help="Run missing real Elmer simulations before training")
    parser.add_argument("--samples", type=int, default=120, help="Total stratified samples to generate (default: 120)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel Elmer worker processes (default: 4)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--hot-share", type=float, default=0.30, help="Share of samples from hot climates")
    parser.add_argument("--temperate-share", type=float, default=0.20, help="Share for temperate climates if present")
    parser.add_argument("--spin-up-days", type=int, default=3)
    parser.add_argument("--duration-hours", type=int, default=24)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fresh", action="store_true", help="Overwrite an existing dataset instead of resuming")
    parser.add_argument("--no-train", action="store_true", help="Only generate the dataset")
    args = parser.parse_args()

    if args.generate:
        generate_dataset(args)
    if not args.no_train:
        train_surrogate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
