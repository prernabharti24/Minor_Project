"""Evaluate a Qwen2.5-VL checkpoint on the AASHRAY floor-plan test split.

Reports strict-JSON parse rate, schema completeness, room-name precision/recall,
room-role accuracy, entrance/window agreement and text-label recall.

Example (after LoRA fine-tuning + merging):
    python backend/training/eval_qwen_vl.py \
        --model backend/training/outputs/qwen2.5-vl-3b-floorplan-lora/merged \
        --split test --max-samples 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.floorplan_ai import QWEN_SCHEMA_PROMPT, normalise_understanding, parse_qwen_json
from backend.training.train_qwen_vl_lora import (
    REQUIRED_UNDERSTANDING_KEYS,
    _load_jsonl,
)

DEFAULT_DATASET = _TRAINING_DIR / "datasets" / "floorplan" / "vlm"
DEFAULT_MODEL = _TRAINING_DIR / "outputs" / "qwen2.5-vl-3b-floorplan-lora" / "merged"


def _load_eval_examples(dataset_dir: Path, split: str, max_samples: int | None) -> List[Dict[str, Any]]:
    jsonl = dataset_dir / f"{split}.jsonl"
    if jsonl.exists():
        rows = _load_jsonl(jsonl, max_samples)
        if rows:
            for row in rows:
                row.setdefault("understanding", json.loads(row["answer"]))
            return rows
    ann_dir = dataset_dir / "annotations" / split
    paths = sorted(ann_dir.glob("*.json"))
    if max_samples is not None:
        paths = paths[:max_samples]
    rows = []
    for path in paths:
        ann = json.loads(path.read_text(encoding="utf-8"))
        context = ann.get("context") or ""
        prompt = QWEN_SCHEMA_PROMPT
        if context:
            prompt += "\n\nDeterministic OpenCV pre-analysis (use only as cross-check, trust the image): " + context
        rows.append({
            "image": ann["image"],
            "prompt": prompt,
            "answer": json.dumps(ann["understanding"], ensure_ascii=False),
            "understanding": ann["understanding"],
        })
    return rows


def _norm_name(value: Any) -> str:
    return " ".join(str(value or "").strip().upper().split())


def _room_scores(truth: List[Dict[str, Any]], pred: List[Dict[str, Any]]) -> Dict[str, float]:
    truth_rooms = {_norm_name(r.get("name")): r for r in truth if isinstance(r, dict)}
    pred_rooms = {_norm_name(r.get("name")): r for r in pred if isinstance(r, dict)}
    common = set(truth_rooms) & set(pred_rooms)
    role_ok = sum(1 for name in common if truth_rooms[name].get("role") == pred_rooms[name].get("role"))
    return {
        "name_precision": len(common) / max(1, len(pred_rooms)),
        "name_recall": len(common) / max(1, len(truth_rooms)),
        "role_accuracy": role_ok / max(1, len(truth_rooms)),
        "room_count_ok": 1.0 if len(truth_rooms) == len(pred_rooms) else 0.0,
    }


def _text_recall(truth: Any, pred: Any) -> float:
    t = {_norm_name(v) for v in (truth or []) if _norm_name(v)}
    p = {_norm_name(v) for v in (pred or []) if _norm_name(v)}
    if not t:
        return 1.0
    return len(t & p) / len(t)


def _window_count(value: Any) -> int | None:
    if isinstance(value, dict):
        value = value.get("count")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    import cv2
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = "cpu" if args.cpu else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected. Pass --cpu explicitly to evaluate very slowly on CPU.")
    dtype = torch.float32 if args.fp32 else (
        torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    )
    dataset_dir = args.dataset.resolve()
    examples = _load_eval_examples(dataset_dir, args.split, args.max_samples)
    if not examples:
        raise SystemExit(f"No evaluation examples found in {dataset_dir} (split={args.split})")

    print(f"Loading {args.model} on {device} ({dtype})...", flush=True)
    load_kwargs: Dict[str, Any] = {"dtype": dtype}
    if device == "cuda":
        load_kwargs["device_map"] = "auto"
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    except TypeError:
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    if device == "cpu":
        model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and args.max_pixels:
        image_processor.min_pixels = 28 * 28 * 4
        image_processor.max_pixels = int(args.max_pixels)

    records: List[Dict[str, Any]] = []
    latencies: List[float] = []
    for i, ex in enumerate(examples, start=1):
        raw_bgr = cv2.imread(str(dataset_dir / ex["image"]))
        if raw_bgr is None:
            print(f"SKIP missing image {ex['image']}", flush=True)
            continue
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": pil}, {"type": "text", "text": ex["prompt"]}],
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[pil], return_tensors="pt").to(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
            )
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)
        trimmed = generated[:, inputs["input_ids"].shape[1]:]
        raw = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

        parsed = parse_qwen_json(raw)
        pred = normalise_understanding(parsed)
        truth = ex["understanding"]
        rooms = _room_scores(truth.get("rooms") or [], pred.get("rooms") or [])
        t_windows = _window_count(truth.get("windows"))
        p_windows = _window_count(pred.get("windows"))
        window_ok = bool(t_windows is not None and p_windows is not None and t_windows == p_windows)

        truth_entrances = {str(e.get("facing") or "").lower() for e in (truth.get("entrances") or []) if isinstance(e, dict)}
        pred_entrances = {str(e.get("facing") or "").lower() for e in (pred.get("entrances") or []) if isinstance(e, dict)}
        rec = {
            "id": Path(ex["image"]).stem,
            "json_parsed": bool(parsed.get("_parsed")),
            "schema_complete": all(k in pred for k in REQUIRED_UNDERSTANDING_KEYS),
            **rooms,
            "entrance_match": 1.0 if truth_entrances and truth_entrances == pred_entrances else 0.0,
            "window_count_ok": 1.0 if window_ok else 0.0,
            "text_recall": _text_recall(truth.get("text_found"), pred.get("text_found")),
            "latency_s": round(elapsed, 2),
        }
        records.append(rec)
        print(
            f"[{i}/{len(examples)}] {rec['id']}: json={rec['json_parsed']} schema={rec['schema_complete']} "
            f"rooms_role_acc={rec['role_accuracy']:.2f} latency={rec['latency_s']}s",
            flush=True,
        )

    def mean(key: str) -> float:
        return round(sum(float(r[key]) for r in records) / max(1, len(records)), 4)

    summary: Dict[str, Any] = {
        "model": str(args.model),
        "split": args.split,
        "samples": len(records),
        "json_parse_rate": mean("json_parsed"),
        "schema_complete_rate": mean("schema_complete"),
        "room_name_precision": mean("name_precision"),
        "room_name_recall": mean("name_recall"),
        "room_role_accuracy": mean("role_accuracy"),
        "room_count_accuracy": mean("room_count_ok"),
        "entrance_match_rate": mean("entrance_match"),
        "window_count_accuracy": mean("window_count_ok"),
        "text_label_recall": mean("text_recall"),
        "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 2),
        "records": records,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--max-pixels", type=int, default=802816)
    parser.add_argument("--cpu", action="store_true", help="Explicitly allow a very slow CPU evaluation")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    summary = evaluate(args)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
