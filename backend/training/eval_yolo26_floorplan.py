"""Evaluate (and optionally install) a YOLO26 floor-plan checkpoint.

Example:
    python backend/training/eval_yolo26_floorplan.py \
      --weights backend/training/runs/floorplan_yolo26/weights/best.pt \
      --split test --imgsz 448 --batch 8 --device cpu \
      --install backend/models/floorplan_yolo26.pt \
      --output backend/training/runs/floorplan_yolo26/test_metrics.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_DATA = _TRAINING_DIR / "datasets" / "floorplan" / "yolo" / "dataset.yaml"
DEFAULT_WEIGHTS = _REPO_ROOT / "backend" / "models" / "floorplan_yolo26.pt"
DEFAULT_INSTALL = _REPO_ROOT / "backend" / "models" / "floorplan_yolo26.pt"
DEFAULT_PROJECT = _TRAINING_DIR / "runs"


def _class_name(names: Any, idx: int) -> str:
    if isinstance(names, dict):
        return str(names.get(idx, idx))
    try:
        return str(names[idx])
    except Exception:
        return str(idx)


def _metrics_summary(model: Any, metrics: Any) -> Dict[str, Any]:
    box = getattr(metrics, "box", None)
    if box is None:
        return {}
    per_class: Dict[str, Any] = {}
    try:
        class_indices = getattr(box, "ap_class_index", None)
        if class_indices is None:
            class_indices = []
        for i, cls_idx in enumerate(list(class_indices)):
            p, r, ap50, ap = box.class_result(i)
            per_class[_class_name(model.names, int(cls_idx))] = {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "map50": round(float(ap50), 4),
                "map50_95": round(float(ap), 4),
            }
    except Exception as exc:  # pragma: no cover - metric layout is ultralytics-version dependent
        per_class["_error"] = str(exc)
    return {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "map75": round(float(box.map75), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class": per_class,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default="floorplan_yolo26_eval")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--install", type=Path, default=None, nargs="?", const=DEFAULT_INSTALL,
        help="Copy --weights to this path (default backend/models/floorplan_yolo26.pt) before evaluating",
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = args.weights.resolve()
    if not weights.exists():
        raise SystemExit(f"Checkpoint not found: {weights}")
    if args.install is not None:
        target = args.install.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target != weights:
            shutil.copyfile(weights, target)
        weights = target
        print(f"Installed checkpoint: {target}", flush=True)

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        plots=not args.no_plots,
        verbose=False,
    )
    summary: Dict[str, Any] = {
        "weights": str(weights),
        "data": str(args.data.resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "device": args.device,
        "names": {str(k): str(v) for k, v in (getattr(model, "names", {}) or {}).items()},
        **_metrics_summary(model, metrics),
    }
    text = json.dumps(summary, indent=2)
    print("TEST_METRICS:", text, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
