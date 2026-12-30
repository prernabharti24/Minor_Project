"""Fine-tune YOLO26 on the AASHRAY synthetic floor-plan dataset.

Outputs:
    backend/training/runs/floorplan_yolo26/weights/best.pt  (Ultralytics run dir)
    backend/models/floorplan_yolo26.pt                      (installed checkpoint)

Usage:
    python backend/training/train_yolo26_floorplan.py --epochs 40 --imgsz 512 --batch 8
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_DATA = _TRAINING_DIR / "datasets" / "floorplan" / "yolo" / "dataset.yaml"
DEFAULT_OUTPUT = _REPO_ROOT / "backend" / "models" / "floorplan_yolo26.pt"
DEFAULT_PROJECT = _TRAINING_DIR / "runs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolo26n.pt", help="Pretrained checkpoint (yolo26n.pt / yolo26s.pt / a local .pt)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="floorplan_yolo26")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    data_yaml = args.data.resolve()
    if not data_yaml.exists():
        raise SystemExit(
            f"Dataset yaml not found: {data_yaml}\n"
            "Run: python backend/training/generate_floorplan_dataset.py --train 400 --val 60 --test 40"
        )

    if args.resume:
        last = args.project / args.name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"Cannot resume: {last} does not exist")
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        # Use the local backend/models/yolo26n.pt if it exists to avoid a re-download.
        weights = args.model
        local_generic = _REPO_ROOT / "backend" / "models" / weights
        if local_generic.exists():
            weights = str(local_generic)
        model = YOLO(weights)
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(args.project.resolve()),
            name=args.name,
            exist_ok=True,
            seed=args.seed,
            deterministic=True,
            patience=args.patience,
            optimizer="auto",
            cos_lr=True,
            cache=False,
            plots=True,
            val=True,
            # Augmentations tuned for floor-plan line drawings:
            # no horizontal/vertical flips (they mirror text labels), mild geometry + photometric noise.
            fliplr=0.0,
            flipud=0.0,
            degrees=2.5,
            translate=0.06,
            scale=0.2,
            shear=0.0,
            perspective=0.0,
            mosaic=0.25,
            close_mosaic=5,
            mixup=0.0,
            hsv_h=0.01,
            hsv_s=0.08,
            hsv_v=0.18,
            bgr=0.0,
            erasing=0.0,
        )

    train_dir = args.project.resolve() / args.name
    best = train_dir / "weights" / "best.pt"
    if best.exists():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best, args.output)
        print(f"Installed fine-tuned checkpoint: {args.output}")
    else:
        print(f"WARNING: best.pt not found under {train_dir / 'weights'}")

    if not args.skip_test:
        epoch_model = YOLO(str(best if best.exists() else "yolo26n.pt"))
        test_metrics = epoch_model.val(
            data=str(data_yaml), split="test", imgsz=args.imgsz,
            batch=args.batch, device=args.device, workers=args.workers,
            project=str(args.project.resolve()), name=f"{args.name}_test",
        )
        summary = {
            "map50": float(getattr(test_metrics, "box", None).map50) if getattr(test_metrics, "box", None) is not None else None,
            "map50_95": float(getattr(test_metrics, "box", None).map) if getattr(test_metrics, "box", None) is not None else None,
            "names": {str(k): v for k, v in (getattr(epoch_model, "names", {}) or {}).items()},
        }
        print("TEST_METRICS:", json.dumps(summary))
        (train_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("TRAINING_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
