"""Convert CubiCasa5K SVG annotations into Qwen2.5-VL SFT data (AASHRAY schema).

Each converted sample is stored in the exact layout consumed by
``train_qwen_vl_lora.py`` and ``eval_qwen_vl.py``::

    <out>/images/{train,val,test}/<id>.png
    <out>/annotations/{train,val,test}/<id>.json
    <out>/train.jsonl, val.jsonl, test.jsonl
    <out>/manifest.json

Ground-truth JSON answers are derived honestly from the SVG geometry:

* rooms: CubiCasa ``Space <Type>`` polygons -> display name, AASHRAY role,
  normalized bbox (no invented rooms)
* windows: count + image-relative facade locations (top/right/bottom/left)
* entrances: exterior doors inferred geometrically; facing is always
  ``unknown`` because CubiCasa5K annotates no north arrow
* text_found is always ``[]`` (SVG labels are hidden/not OCR'd)
* uncertainties explicitly state that no compass, dimensions or OCR are used

In hybrid mode (default) the existing synthetic AASHRAY SFT conversations are
merged so the fine-tuned model keeps the full schema/dimension honesty while
learning from ~4,600+ real floor plans.

Usage::

    python backend/training/convert_cubicasa_to_vlm.py \
        --raw D:/datasets/cubicasa5k/cubicasa5k \
        --out D:/datasets/cubicasa5k/converted/vlm_cubicasa_hybrid
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.floorplan_ai import QWEN_SCHEMA_PROMPT  # noqa: E402
from backend.training.cubicasa_common import (  # noqa: E402
    Sample,
    SPLIT_NAMES,
    build_vlm_understanding,
    default_raw_dir,
    discover_samples,
    find_dataset_root,
    parse_svg,
    subsample_evenly,
)

DEFAULT_SYNTHETIC_VLM = _TRAINING_DIR / "datasets" / "floorplan" / "vlm"
CONTEXT_PREFIX = "\n\nDeterministic OpenCV pre-analysis (use only as cross-check, trust the image): "


def _make_record(sample_id: str, image_rel: str, prompt: str, understanding: Dict[str, Any]) -> Dict[str, Any]:
    answer = json.dumps(understanding, ensure_ascii=False)
    return {
        "id": sample_id,
        "image": image_rel,
        "prompt": prompt,
        "answer": answer,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_rel},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
            },
        ],
    }


def _prepare_output_dir(out: Path, overwrite: bool) -> None:
    if out.exists() and any(out.iterdir()):
        if not overwrite and not (out / "manifest.json").exists():
            raise SystemExit(
                f"Output directory {out} already exists and is not empty. "
                "Pass --overwrite to replace a previous conversion output."
            )
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def _image_dims(path: Path) -> Optional[tuple]:
    try:
        from PIL import Image

        with Image.open(path) as img:
            return img.size
    except Exception:
        return None


def _store_image(src: Path, dst: Path, max_side: Optional[int]) -> Optional[tuple]:
    """Stores a sample image, optionally downscaling the longest side.

    Returns the stored ``(width, height)`` or ``None`` if the source image is
    unreadable.  CubiCasa5K scans can be 4000+ px wide; the Qwen processor caps
    vision pixels around 896x896 anyway, so storing a <=1280 px copy keeps LoRA
    training I/O fast without hurting the model's effective input resolution.
    """
    try:
        from PIL import Image

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(src) as im:
                w, h = im.size
                long_side = max(w, h)
                need_resize = bool(max_side and max_side > 0 and long_side > max_side)
                if not need_resize and src.suffix.lower() == ".png":
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    return int(w), int(h)
                img = im if im.mode == "RGB" else im.convert("RGB")
                if need_resize:
                    scale = float(max_side) / float(long_side)
                    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                    img = img.resize(size, Image.LANCZOS)
                dst.parent.mkdir(parents=True, exist_ok=True)
                img.save(dst, format="PNG", compress_level=3)
                return int(img.size[0]), int(img.size[1])
    except Exception:
        return None


def _context_for(width: int, height: int, extras: Dict[str, Any]) -> str:
    return (
        f"Image size {width}x{height}px. Annotation-derived cross-check hint: "
        f"{extras['room_count']} enclosed room space(s), {extras['window_count']} window(s), "
        f"{extras['door_count']} door(s), {extras['exterior_door_count']} exterior door(s), "
        f"{extras['stair_count']} stair element(s). No north arrow is annotated."
    )


def _convert_sample(
    sample: Sample,
    out: Path,
    *,
    stats: Dict[str, Any],
    max_image_side: Optional[int] = 1280,
) -> Optional[Dict[str, Any]]:
    # CubiCasa5K SVG coordinates are raw pixels of F1_scaled.png; normalise by
    # the raster size so boxes/polygons line up with the image.
    dims = _image_dims(sample.image_path)
    try:
        parsed = parse_svg(sample.svg_path, image_size=dims)
    except Exception as exc:  # noqa: BLE001 - keep converting other plans
        stats["parse_errors"].append(f"{sample.folder}: {exc}")
        return None

    sid = sample.sample_id
    image_rel = f"images/{sample.split}/{sid}.png"
    img_dst = out / image_rel
    ann_dst = out / "annotations" / sample.split / f"{sid}.json"
    if img_dst.exists() or ann_dst.exists():
        stats["parse_errors"].append(f"{sample.folder}: duplicate output id {sid}")
        return None
    stored = _store_image(sample.image_path, img_dst, max_image_side)
    if stored is not None:
        width, height = stored
        if dims and max(width, height) < max(dims):
            stats["images_downscaled"] += 1
        if not dims:
            # Re-parse with stored dims if original size was unreadable.
            try:
                parsed = parse_svg(sample.svg_path, image_size=(width, height))
            except Exception:
                pass
    elif dims:
        width, height = int(dims[0]), int(dims[1])
        stats["parse_errors"].append(f"{sample.folder}: could not store image")
        return None
    else:
        raise SystemExit(f"Could not read image for {sample.folder}: {sample.image_path}")

    understanding, extras = build_vlm_understanding(parsed)

    context = _context_for(width, height, extras)
    prompt = QWEN_SCHEMA_PROMPT + CONTEXT_PREFIX + context
    annotation = {
        "id": sid,
        "split": sample.split,
        "image": image_rel,
        "width": width,
        "height": height,
        "meta": {
            "source": "cubicasa5k",
            "folder": sample.folder,
            "category": sample.category,
            "source_split": sample.split,
            "floor_count": extras["floor_count"],
            "counts": {
                k: v for k, v in extras.items()
                if k not in ("window_sides",)
            },
            "image_source": sample.image_path.name,
            "source_image_size": list(dims) if dims else [width, height],
            "stored_image_size": [width, height],
        },
        "context": context,
        "understanding": understanding,
    }
    ann_dst.parent.mkdir(parents=True, exist_ok=True)
    ann_dst.write_text(json.dumps(annotation, ensure_ascii=False, indent=1), encoding="utf-8")

    stats["converted_per_split"][sample.split] += 1
    stats["rooms_total"] += len(understanding["rooms"])
    stats["rooms_zero"] += 1 if not understanding["rooms"] else 0
    stats["windows_total"] += int(understanding["windows"]["count"])
    stats["exterior_doors_total"] += extras["exterior_door_count"]
    stats["stairs_samples"] += 1 if extras["stair_count"] else 0
    for room in understanding["rooms"]:
        role = room.get("role", "other")
        stats["room_roles"][role] = stats["room_roles"].get(role, 0) + 1
    return _make_record(sid, image_rel, prompt, understanding)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _merge_synthetic(
    syn_dir: Path,
    out: Path,
    splits: List[str],
    stats: Dict[str, Any],
) -> Dict[str, List[Dict[str, Any]]]:
    records: Dict[str, List[Dict[str, Any]]] = {split: [] for split in splits}
    if not syn_dir.exists():
        stats["warnings"].append(f"synthetic directory not found: {syn_dir}")
        return records
    for split in splits:
        img_src = syn_dir / "images" / split
        ann_src = syn_dir / "annotations" / split
        n_images = 0
        if img_src.exists():
            for img in sorted(img_src.iterdir()):
                if not img.is_file():
                    continue
                dst = out / "images" / split / img.name
                if dst.exists():
                    raise SystemExit(f"Filename collision while merging synthetic image {img.name}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(img, dst)
                n_images += 1
        n_ann = 0
        if ann_src.exists():
            for ann_path in sorted(ann_src.glob("*.json")):
                ann = json.loads(ann_path.read_text(encoding="utf-8"))
                dst = out / "annotations" / split / ann_path.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(json.dumps(ann, ensure_ascii=False, indent=1), encoding="utf-8")
                n_ann += 1
                # Sanity: make sure referenced image exists in output.
                if not (out / ann["image"]).exists():
                    stats["warnings"].append(f"synthetic annotation {ann_path.name} image missing: {ann['image']}")
        jsonl_rows = _load_jsonl(syn_dir / f"{split}.jsonl")
        if jsonl_rows:
            for row in jsonl_rows:
                if not (out / row["image"]).exists():
                    stats["warnings"].append(f"synthetic jsonl image missing: {row['image']}")
            records[split] = jsonl_rows
        else:
            # Generate records for splits without an existing jsonl (e.g. test).
            for ann_path in sorted(ann_src.glob("*.json")) if ann_src.exists() else []:
                ann = json.loads(ann_path.read_text(encoding="utf-8"))
                context = ann.get("context") or ""
                prompt = QWEN_SCHEMA_PROMPT + (CONTEXT_PREFIX + context if context else "")
                records[split].append(_make_record(ann.get("id", ann_path.stem), ann["image"], prompt, ann["understanding"]))
        stats["images_per_split"][split] = n_images
        stats["annotations_per_split"][split] = n_ann
        stats["records_per_split"][split] = len(records[split])
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=default_raw_dir(), help="Extracted CubiCasa5K directory (auto-detects nested root)")
    ap.add_argument("--out", type=Path, default=None, help="Output dataset directory (default: <raw parent>/converted/vlm_cubicasa_hybrid)")
    ap.add_argument("--synthetic-dir", type=Path, default=DEFAULT_SYNTHETIC_VLM, help="Synthetic AASHRAY VLM dataset to mix in")
    ap.add_argument("--no-synthetic", action="store_true", help="Do not merge the synthetic AASHRAY dataset")
    ap.add_argument("--max-per-split", type=int, default=None, help="Cap CubiCasa samples per split (category-balanced subset)")
    ap.add_argument("--splits", default="train,val,test", help="Comma separated splits to convert")
    ap.add_argument(
        "--max-image-side", type=int, default=1280,
        help="Downscale stored sample images to at most this many pixels on the longest side (0 = keep originals)",
    )
    ap.add_argument("--overwrite", action="store_true", help="Replace an existing conversion output directory")
    args = ap.parse_args()

    t0 = time.time()
    splits = [s.strip() for s in args.splits.split(",") if s.strip() in SPLIT_NAMES]
    if not splits:
        raise SystemExit("No valid splits requested (choose from train,val,test)")

    raw_root = find_dataset_root(args.raw)
    converted_root = raw_root.parent / "converted"
    out = (args.out or (converted_root / "vlm_cubicasa_hybrid")).expanduser().resolve()
    _prepare_output_dir(out, args.overwrite)
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "annotations" / split).mkdir(parents=True, exist_ok=True)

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
        "rooms_total": 0,
        "rooms_zero": 0,
        "windows_total": 0,
        "exterior_doors_total": 0,
        "stairs_samples": 0,
        "images_downscaled": 0,
        "room_roles": {},
        "parse_errors": [],
    }

    print(f"[convert] CubiCasa5K root: {raw_root}", flush=True)
    print(
        "[convert] samples available: "
        + ", ".join(f"{s}={len(by_split[s])}" for s in splits)
        + (f" (capped to {args.max_per_split}/split)" if args.max_per_split else ""),
        flush=True,
    )

    planned = {split: subsample_evenly(by_split[split], args.max_per_split) for split in splits}
    total_planned = sum(len(v) for v in planned.values())
    cubi_records: Dict[str, List[Dict[str, Any]]] = {split: [] for split in splits}
    processed = 0
    for split in splits:
        for sample in planned[split]:
            record = _convert_sample(sample, out, stats=stats, max_image_side=args.max_image_side)
            processed += 1
            if record is not None:
                cubi_records[split].append(record)
            if processed % 250 == 0:
                print(
                    f"[convert] {processed}/{total_planned} CubiCasa samples processed "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )

    syn_stats: Dict[str, Any] = {
        "enabled": not args.no_synthetic,
        "source_dir": None if args.no_synthetic else str(args.synthetic_dir),
        "images_per_split": {s: 0 for s in splits},
        "annotations_per_split": {s: 0 for s in splits},
        "records_per_split": {s: 0 for s in splits},
        "warnings": [],
    }
    syn_records: Dict[str, List[Dict[str, Any]]] = {split: [] for split in splits}
    if not args.no_synthetic:
        syn_records = _merge_synthetic(args.synthetic_dir.expanduser().resolve(), out, splits, syn_stats)

    totals: Dict[str, int] = {}
    for split in splits:
        # Real CubiCasa plans come first so small --max-samples eval runs test on real drawings.
        rows = cubi_records[split] + syn_records[split]
        totals[split] = len(rows)
        jsonl_path = out / f"{split}.jsonl"
        jsonl_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )

    manifest = {
        "source": "cubicasa5k" + ("" if args.no_synthetic else " + synthetic_aashray"),
        "raw_root": str(raw_root),
        "out": str(out),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "options": {
            "max_per_split": args.max_per_split,
            "splits": splits,
            "synthetic": not args.no_synthetic,
            "max_image_side": args.max_image_side,
        },
        "cubicasa": stats,
        "synthetic": syn_stats,
        "totals": {
            "records_per_split": totals,
            "records_total": sum(totals.values()),
        },
        "prompt_schema": "backend.floorplan_ai.QWEN_SCHEMA_PROMPT",
        "notes": [
            "text_found is always [] for CubiCasa5K samples: SVG text labels are hidden and not OCR'd.",
            "Compass facings are unknown (no north arrow in CubiCasa5K); locations are image-relative.",
            "Stored images may be downscaled to --max-image-side (default 1280 px); prompt image size and bbox coordinates refer to the stored image.",
            "CubiCasa5K licence: non-commercial (CC BY-NC 4.0 / CC BY-NC-SA 4.0). Attribution: Kalervo et al. 2019.",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[convert] wrote {out}", flush=True)
    print(f"[convert] records: {totals} (total {sum(totals.values())})", flush=True)
    print(
        f"[convert] CubiCasa rooms={stats['rooms_total']} windows={stats['windows_total']} "
        f"exterior_doors={stats['exterior_doors_total']} stair_samples={stats['stairs_samples']}",
        flush=True,
    )
    if stats["parse_errors"]:
        print(f"[convert] parse errors: {len(stats['parse_errors'])} (first 5: {stats['parse_errors'][:5]})", flush=True)
    if syn_stats["warnings"]:
        print(f"[convert] warnings: {syn_stats['warnings'][:5]}", flush=True)
    print(f"[convert] done in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
