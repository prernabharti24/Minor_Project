"""Runtime XGBoost surrogate for Phase 6 envelope-design screening.

The surrogate is deliberately *screening-only*:

* It is trained offline on real Elmer FEM transient runs
  (``backend/training/train_surrogate_xgboost.py``).
* The optimizer uses it to rank a pool of candidate envelope designs quickly,
  then re-simulates the winning candidate with Elmer FEM.
* Surrogate estimates are never passed to ``report_pdf.py``; the 5-page report
  remains Elmer-authoritative.

XGBoost is an optional dependency at import time so the core API and report
still start cleanly when it is not installed.  In that case this module
reports the surrogate as unavailable and raises
:class:`SurrogateUnavailableError` when scoring is requested.
"""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .surrogate_features import FEATURE_NAMES, TARGET_NAMES

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = BACKEND_DIR / "models" / "surrogate"
METADATA_FILENAME = "metadata.json"
MODEL_FILE_SUFFIX = ".json"
MODEL_DISPLAY_NAME = "AASHRAY XGBoost envelope surrogate"

DISCLAIMER = (
    "XGBoost predictions are surrogate screening estimates, not validated "
    "simulation results. Only the winning candidate is verified in Elmer FEM, "
    "and surrogate numbers are never included in the 6-page PDF report."
)


class SurrogateUnavailableError(RuntimeError):
    """Raised when the surrogate model or XGBoost runtime is not available."""

    def __init__(self, message: str):
        super().__init__(message)
        self.code = "SURROGATE_UNAVAILABLE"


class SurrogatePredictionError(RuntimeError):
    """Raised when the trained surrogate artefacts are malformed or fail to score."""


_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: Dict[str, Any] = {"key": None, "model": None}


def _model_dir(model_dir: Optional[Path] = None) -> Path:
    return Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR


def _artefact_key(base: Path) -> tuple:
    meta = base / METADATA_FILENAME
    if not meta.exists():
        return (str(base), None)
    files = [meta] + [base / f"{t}{MODEL_FILE_SUFFIX}" for t in TARGET_NAMES]
    return tuple((str(p), p.stat().st_mtime_ns if p.exists() else None, p.stat().st_size if p.exists() else None) for p in files)


def _import_xgboost():
    try:
        import xgboost as xgb  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional runtime package
        raise SurrogateUnavailableError(
            "XGBoost is not installed in this backend environment. "
            "Install it with `pip install -r backend/requirements.txt` (xgboost>=2.0.0)."
        ) from exc
    return xgb


class SurrogateModel:
    """Loaded multi-target XGBoost surrogate (one booster per target)."""

    def __init__(self, metadata: Dict[str, Any], boosters: Mapping[str, Any], xgb_module: Any):
        self.metadata = metadata
        self.boosters = dict(boosters)
        self._xgb = xgb_module
        self.feature_names = list(metadata.get("feature_names") or [])
        self.target_names = list(metadata.get("target_names") or [])

    @classmethod
    def load(cls, model_dir: Optional[Path] = None) -> "SurrogateModel":
        base = _model_dir(model_dir)
        meta_path = base / METADATA_FILENAME
        if not meta_path.exists():
            raise SurrogateUnavailableError(
                "No trained XGBoost surrogate artefacts found. Run "
                "`python backend/training/train_surrogate_xgboost.py --generate --samples 120` first."
            )
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SurrogatePredictionError(f"Could not read surrogate metadata: {exc}") from exc

        feature_names = list(metadata.get("feature_names") or [])
        target_names = list(metadata.get("target_names") or [])
        if feature_names != FEATURE_NAMES:
            raise SurrogatePredictionError(
                "Surrogate metadata feature_names do not match backend.surrogate_features.FEATURE_NAMES. "
                "Retrain the surrogate so feature ordering matches the runtime."
            )
        if target_names != TARGET_NAMES:
            raise SurrogatePredictionError(
                "Surrogate metadata target_names do not match backend.surrogate_features.TARGET_NAMES."
            )

        missing = [t for t in target_names if not (base / f"{t}{MODEL_FILE_SUFFIX}").exists()]
        if missing:
            raise SurrogateUnavailableError(
                f"Surrogate model is incomplete; missing booster files for targets: {', '.join(missing)}."
            )

        xgb = _import_xgboost()
        boosters: Dict[str, Any] = {}
        for target in target_names:
            try:
                booster = xgb.Booster()
                booster.load_model(str(base / f"{target}{MODEL_FILE_SUFFIX}"))
            except Exception as exc:
                raise SurrogatePredictionError(f"Could not load XGBoost booster for '{target}': {exc}") from exc
            boosters[target] = booster
        return cls(metadata, boosters, xgb)

    def predict_rows(self, rows: Sequence[Sequence[float]]) -> List[Dict[str, float]]:
        if not rows:
            return []
        arr = []
        for row in rows:
            if len(row) != len(self.feature_names):
                raise SurrogatePredictionError(
                    f"Expected {len(self.feature_names)} surrogate features, got {len(row)}."
                )
            arr.append([float(v) if math.isfinite(float(v)) else 0.0 for v in row])
        try:
            dm = self._xgb.DMatrix(arr, feature_names=self.feature_names)
            raw = {target: self.boosters[target].predict(dm) for target in self.target_names}
        except Exception as exc:
            raise SurrogatePredictionError(f"Surrogate scoring failed: {exc}") from exc
        out: List[Dict[str, float]] = []
        for idx in range(len(arr)):
            pred: Dict[str, float] = {}
            for target in self.target_names:
                value = float(raw[target][idx])
                if target == "thermal_damping_ratio":
                    value = max(0.0, min(0.95, value))
                elif target == "comfortable_percent":
                    value = max(0.0, min(100.0, value))
                pred[target] = round(value, 4)
            out.append(pred)
        return out

    def predict(self, features: Mapping[str, float]) -> Dict[str, float]:
        row = [float(features.get(k, 0.0)) for k in self.feature_names]
        return self.predict_rows([row])[0]


def load_surrogate_model(model_dir: Optional[Path] = None, use_cache: bool = True) -> SurrogateModel:
    """Load the installed surrogate, caching it until its files change."""
    base = _model_dir(model_dir)
    key = _artefact_key(base)
    if use_cache:
        with _MODEL_CACHE_LOCK:
            if _MODEL_CACHE.get("key") == key and _MODEL_CACHE.get("model") is not None:
                return _MODEL_CACHE["model"]
    model = SurrogateModel.load(base)
    if use_cache:
        with _MODEL_CACHE_LOCK:
            _MODEL_CACHE["key"] = key
            _MODEL_CACHE["model"] = model
    return model


def invalidate_surrogate_cache() -> None:
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE["key"] = None
        _MODEL_CACHE["model"] = None


def surrogate_status(model_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Return a JSON-serialisable availability + provenance card for the API/UI."""
    base = _model_dir(model_dir)
    meta_path = base / METADATA_FILENAME
    status: Dict[str, Any] = {
        "available": False,
        "model_name": MODEL_DISPLAY_NAME,
        "model_dir": str(base),
        "metadata_path": str(meta_path),
        "feature_count": len(FEATURE_NAMES),
        "target_names": list(TARGET_NAMES),
        "xgboost_installed": False,
        "xgboost_version": None,
        "disclaimer": DISCLAIMER,
        "report_policy": (
            "Surrogate estimates are screening-only and are never used by the 6-page PDF report, "
            "which uses only Elmer FEM results."
        ),
    }
    try:
        xgb = _import_xgboost()
        status["xgboost_installed"] = True
        status["xgboost_version"] = getattr(xgb, "__version__", None)
    except SurrogateUnavailableError as exc:
        status["reason"] = str(exc)
        return status

    if not meta_path.exists():
        status["reason"] = (
            "No trained surrogate artefacts found. Train with "
            "`python backend/training/train_surrogate_xgboost.py --generate --samples 120`."
        )
        return status

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        status["reason"] = f"Surrogate metadata is unreadable: {exc}"
        return status

    missing = [t for t in TARGET_NAMES if not (base / f"{t}{MODEL_FILE_SUFFIX}").exists()]
    if missing:
        status["reason"] = f"Surrogate model is incomplete; missing boosters: {', '.join(missing)}."
        return status

    metrics = metadata.get("metrics") or {}
    cv = metrics.get("cv") or {}
    status.update({
        "available": True,
        "model_version": metadata.get("model_version"),
        "trained_at": metadata.get("trained_at"),
        "n_samples": metadata.get("n_samples"),
        "n_features": metadata.get("n_features", len(FEATURE_NAMES)),
        "dataset": metadata.get("dataset"),
        "training": metadata.get("training"),
        "metrics": {
            "cv": cv,
            "cv_overall": metrics.get("cv_overall") or {},
            "train": metrics.get("train") or {},
        },
        "top_features": (metadata.get("top_features") or [])[:12],
        "label_source": (metadata.get("dataset") or {}).get("label_source_short") or (metadata.get("dataset") or {}).get("label_source"),
        "reason": None,
    })
    return status


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
