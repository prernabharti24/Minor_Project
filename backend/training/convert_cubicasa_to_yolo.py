"""Convert CubiCasa5K SVG annotations into YOLO26 detection labels.

Optional hybrid mode (default) merges the converted CubiCasa5K plans with the
existing synthetic AASHRAY dataset so the six-class contract stays intact -
CubiCasa contributes real plans for wall/door/window/room/stair while the
synthetic plans keep the ``dimension`` class (CubiCasa5K has no visible
dimension annotations) and Indian community-shelter layouts.

Output layout (Ultralytics-compatible)::

    <out>/dataset.yaml
    <out>/images/{train,val,test}/<id>.png
    <out>/labels/{train,val,test}/<id>.txt
    <out>/manifest.json

Usage::

    python backend/training/convert_cubicasa_to_yolo.py \
        --raw D:/datasets/cubicasa5k/cubicasa5k \
        --out D:/datasets/cubicasa5k/converted/yolo_cubicasa_hybrid

    # pure CubiCasa5K (no synthetic samples), quick subset:
    python backend/training/convert_cubicasa_to_yolo.py --no-synthetic --max-per-split 200
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.training.cubicasa_common import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_ID,
    ParsedFloorplan,
    Sample,
    SPLIT_NAMES,
    default_raw_dir,
    discover_samples,
    find_dataset_root,
    parse_svg,
    subsample_evenly,
    yolo_boxes_for_classes,
)

DEFAULT_SYNTHETIC_YOLO = _TRAINING_DIR / "datasets" / "floorplan" / "yolo"


def _fmt_box_line(cls_id: int, box: List[float]) -> str:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    xc, yc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def _prepare_output_dir(out: Path, overwrite: bool) -> None:
    if out.exists() and any(out.iterdir()):
        prior_manifest = out / "manifest.json"
        if not overwrite and not prior_manifest.exists():
            raise SystemExit(
                f"Output directory {out} already exists and is not empty. "
                "Pass --overwrite to replace a previous conversion output."
            )
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _image_dims(path: Path) -> Optional[tuple]:
    try:
        from PIL import Image

        with Image.open(path) as img:
            return img.size
    except Exception:
        return None


def _convert_sample(
    sample: Sample,
    out: Path,
    *,
    min_side: float,
    min_area: float,
    stats: Dict[str, Any],
) -> bool:
    # CubiCasa5K SVG coordinates are raw pixels of the F1_scaled.png raster, so
    # normalisation must use the raster dimensions (not the SVG viewBox, which
    # is stale on most plans).
    dims = _image_dims(sample.image_path)
    try:
        parsed = parse_svg(sample.svg_path, image_size=dims)
    except Exception as exc:  # noqa: BLE001 - one bad SVG must not abort the conversion
        stats["parse_errors"].append(f"{sample.folder}: {exc}")
        return False
    if not dims:
        stats["image_dims_missing"] = stats.get("image_dims_missing", 0) + 1
    boxes = yolo_boxes_for_classes(parsed, min_side=min_side, min_area=min_area)

    sid = sample.sample_id
    img_dst = out / "images" / sample.split / f"{sid}.png"
    lbl_dst = out / "labels" / sample.split / f"{sid}.txt"
    if img_dst.exists() or lbl_dst.exists():
        stats["parse_errors"].append(f"{sample.folder}: duplicate output id {sid}")
        return False
    _copy_file(sample.image_path, img_dst)

    lines: List[str] = []
    for cls_name in CLASS_NAMES:
        cls_id = CLASS_TO_ID[cls_name]
        for box in boxes.get(cls_name, []):
            x1, y1, x2, y2 = box
            if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
                continue
            line = _fmt_box_line(cls_id, box)
            lines.append(line)
            stats["boxes"][cls_name] += 1
    lbl_dst.parent.mkdir(parents=True, exist_ok=True)
    lbl_dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    if not lines:
        stats["samples_without_boxes"] += 1
    return True


def _copy_synthetic(
    synthetic_dir: Path,
    out: Path,
    splits: List[str],
    stats: Dict[str, Any],
) -> None:
    images_root = synthetic_dir / "images"
    labels_root = synthetic_dir / "labels"
    if not images_root.exists() or not labels_root.exists():
        stats["warnings"].append(f"synthetic dir has no images/labels: {synthetic_dir}")
        return
    for split in splits:
        img_dir = images_root / split
        lbl_dir = labels_root / split
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.iterdir()):
            if not img.is_file():
                continue
            dst_img = out / "images" / split / img.name
            if dst_img.exists():
                raise SystemExit(f"Filename collision while merging synthetic image {img.name}")
            _copy_file(img, dst_img)
            lbl = lbl_dir / f"{img.stem}.txt"
            dst_lbl = out / "labels" / split / f"{img.stem}.txt"
            box_count = 0
            if lbl.exists():
                _copy_file(lbl, dst_lbl)
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) >= 5 and parts[0].isdigit():
                        cls_id = int(parts[0])
                        if 0 <= cls_id < len(CLASS_NAMES):
                            stats["boxes"][CLASS_NAMES[cls_id]] += 1
                            box_count += 1
            stats["images"][split] += 1
            stats["image_boxes_total"] += box_count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=default_raw_dir(), help="Extracted CubiCasa5K directory (auto-detects nested root)")
    ap.add_argument("--out", type=Path, default=None, help="Output dataset directory (default: <raw parent>/converted/yolo_cubicasa_hybrid)")
    ap.add_argument("--synthetic-dir", type=Path, default=DEFAULT_SYNTHETIC_YOLO, help="Existing synthetic AASHRAY YOLO dataset")
    ap.add_argument("--no-synthetic", action="store_true", help="Do not merge the synthetic AASHRAY dataset")
    ap.add_argument("--max-per-split", type=int, default=None, help="Cap CubiCasa samples per split (category-balanced subset)")
    ap.add_argument("--splits", default="train,val,test", help="Comma separated splits to convert")
    ap.add_argument("--min-side", type=float, default=0.003, help="Minimum normalized box width/height to keep")
    ap.add_argument("--min-area", type=float, default=2e-5, help="Minimum normalized box area to keep")
    ap.add_argument("--overwrite", action="store_true", help="Replace an existing conversion output directory")
    args = ap.parse_args()

    t0 = time.time()
    splits = [s.strip() for s in args.splits.split(",") if s.strip() in SPLIT_NAMES]
    if not splits:
        raise SystemExit("No valid splits requested (choose from train,val,test)")

    raw_root = find_dataset_root(args.raw)
    converted_root = raw_root.parent / "converted"
    out = (args.out or (converted_root / "yolo_cubicasa_hybrid")).expanduser().resolve()
    _prepare_output_dir(out, args.overwrite)
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    all_samples = discover_samples(raw_root, splits=splits)
    if not all_samples:
        raise SystemExit(f"No CubiCasa5K samples found under {raw_root}")
    by_split: Dict[str, List[Sample]] = {s: [] for s in splits}
    for sample in all_samples:
        by_split[sample.split].append(sample)

    stats: Dict[str, Any] = {
        "samples_seen": len(all_samples),
        "available_per_split": {s: len(by_split[s]) for s in splits},
        "converted_per_split": {s: 0 for s in splits},
        "images_per_split": {s: 0 for s in splits},
        "boxes": {name: 0 for name in CLASS_NAMES},
        "samples_without_boxes": 0,
        "image_dims_missing": 0,
        "parse_errors": [],
    }

    print(f"[convert] CubiCasa5K root: {raw_root}", flush=True)
    print(
        f"[convert] samples available: "
        + ", ".join(f"{s}={len(by_split[s])}" for s in splits)
        + (f" (capped to {args.max_per_split}/split)" if args.max_per_split else ""),
        flush=True,
    )

    planned = {split: subsample_evenly(by_split[split], args.max_per_split) for split in splits}
    total_planned = sum(len(v) for v in planned.values())
    processed = 0
    for split in splits:
        for sample in planned[split]:
            ok = _convert_sample(
                sample,
                out,
                min_side=args.min_side,
                min_area=args.min_area,
                stats=stats,
            )
            processed += 1
            if ok:
                stats["converted_per_split"][split] += 1
                stats["images_per_split"][split] += 1
            if processed % 250 == 0:
                print(
                    f"[convert] {processed}/{total_planned} CubiCasa samples processed "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )

    synthetic_stats: Dict[str, Any] = {
        "enabled": not args.no_synthetic,
        "source_dir": None if args.no_synthetic else str(args.synthetic_dir),
        "images": {s: 0 for s in splits},
        "boxes": {name: 0 for name in CLASS_NAMES},
        "image_boxes_total": 0,
        "warnings": [],
    }
    if not args.no_synthetic:
        syn_dir = args.synthetic_dir.expanduser().resolve()
        if syn_dir.exists():
            _copy_synthetic(syn_dir, out, splits, synthetic_stats)
        else:
            synthetic_stats["warnings"].append(f"synthetic directory not found: {syn_dir}")

    yaml_path = out / "dataset.yaml"
    yaml_text = (
        f"path: {out.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: [{', '.join(CLASS_NAMES)}]\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    totals_images = {
        s: stats["images_per_split"][s] + synthetic_stats["images"][s] for s in splits
    }
    totals_boxes = {
        name: stats["boxes"][name] + synthetic_stats["boxes"][name] for name in CLASS_NAMES
    }
    manifest = {
        "source": "cubicasa5k" + ("" if args.no_synthetic else " + synthetic_aashray"),
        "raw_root": str(raw_root),
        "out": str(out),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "options": {
            "max_per_split": args.max_per_split,
            "min_side": args.min_side,
            "min_area": args.min_area,
            "splits": splits,
            "synthetic": not args.no_synthetic,
        },
        "cubicasa": stats,
        "synthetic": synthetic_stats,
        "totals": {"images": totals_images, "boxes": totals_boxes},
        "yolo": {"dataset_yaml": str(yaml_path), "nc": len(CLASS_NAMES), "names": CLASS_NAMES},
        "notes": [
            "CubiCasa5K has no 'dimension' boxes; synthetic AASHRAY plans supply that class in hybrid mode.",
            "CubiCasa5K licence: non-commercial (CC BY-NC 4.0 / CC BY-NC-SA 4.0). Attribution: Kalervo et al. 2019.",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[convert] wrote {out}", flush=True)
    print(f"[convert] images: {totals_images}", flush=True)
    print(f"[convert] boxes: {totals_boxes}", flush=True)
    if stats["parse_errors"]:
        print(f"[convert] parse errors: {len(stats['parse_errors'])} (first 5: {stats['parse_errors'][:5]})", flush=True)
    if synthetic_stats["warnings"]:
        print(f"[convert] warnings: {synthetic_stats['warnings']}", flush=True)
    print(f"[convert] done in {time.time() - t0:.1f}s -> {yaml_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
