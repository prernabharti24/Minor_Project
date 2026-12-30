"""LoRA / QLoRA fine-tune for Qwen2.5-VL on AASHRAY floor-plan understanding.

GPU recommended (CUDA >= 16 GB for full bf16 LoRA at 3B, or >= 12 GB with
``--use-4bit`` QLoRA).  CPU fine-tuning of a 3B vision-language model is not
practical; use ``--validate-only`` to verify the dataset without a GPU.

The dataset is produced by ``generate_floorplan_dataset.py`` (synthetic
AASHRAY plans) or by ``convert_cubicasa_to_vlm.py`` (hybrid CubiCasa5K +
synthetic), both using the same layout::

    backend/training/datasets/floorplan/vlm/
        images/{train,val}/...
        train.jsonl   # one SFT conversation per line (image + prompt + JSON answer)
        val.jsonl

Usage (on a GPU machine):
    pip install -r backend/requirements-ai.txt -r backend/requirements-train.txt
    python backend/training/train_qwen_vl_lora.py --epochs 2 --use-4bit
    # optional merged export for vLLM / Transformers inference:
    python backend/training/train_qwen_vl_lora.py --merge-only
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_DATASET = _TRAINING_DIR / "datasets" / "floorplan" / "vlm"
DEFAULT_OUTPUT = _TRAINING_DIR / "outputs" / "qwen2.5-vl-3b-floorplan-lora"
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
REQUIRED_UNDERSTANDING_KEYS = {
    "building_type", "storeys", "summary", "rooms", "entrances",
    "windows", "features", "text_found", "orientation_notes", "uncertainties", "confidence",
}
VALID_ROLES = {"living", "bedroom", "kitchen", "bathroom", "store", "other"}


def _load_jsonl(path: Path, max_samples: int | None = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples and len(rows) >= max_samples:
                break
    return rows


def select_subset(rows: List[Dict[str, Any]], max_n: int, mode: str = "stratified") -> List[Dict[str, Any]]:
    """Deterministically selects at most ``max_n`` training rows.

    ``stratified`` keeps the real/synthetic mix of the full dataset by taking
    evenly spaced rows from CubiCasa-derived rows (ids starting with ``cub_``)
    and from the remaining synthetic AASHRAY rows, so short GPU runs still see
    both domains.  ``head`` takes the first ``max_n`` rows (real plans first).
    """
    if max_n <= 0 or len(rows) <= max_n:
        return list(rows)
    if mode == "head":
        return list(rows[:max_n])
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        key = "real" if str(row.get("id", "")).startswith("cub_") else "synthetic"
        groups.setdefault(key, []).append(row)
    if len(groups) < 2:
        return list(rows[:max_n])
    sizes = {k: len(v) for k, v in groups.items()}
    total = sum(sizes.values())
    quotas = {k: int(round(max_n * sizes[k] / total)) for k in groups}
    keys = sorted(groups)
    while sum(quotas.values()) > max_n:
        k = max(keys, key=lambda key: quotas[key])
        quotas[k] -= 1
    idx = 0
    while sum(quotas.values()) < max_n:
        k = keys[idx % len(keys)]
        if quotas[k] < sizes[k]:
            quotas[k] += 1
        idx += 1
    picked = []
    for k in keys:
        arr = groups[k]
        q = min(quotas[k], len(arr))
        if q <= 0:
            continue
        if q == len(arr):
            picked.extend(arr)
        elif q == 1:
            picked.append(arr[0])
        else:
            picked.extend(arr[int(round(i * (len(arr) - 1) / (q - 1)))] for i in range(q))
    position = {id(r): i for i, r in enumerate(rows)}
    picked.sort(key=lambda r: position[id(r)])
    return picked[:max_n]


def validate_dataset(dataset_dir: Path, max_samples: int | None = None) -> Dict[str, Any]:
    """Checks images, JSON answers and prompt/message structure without any GPU work."""
    report: Dict[str, Any] = {"dataset": str(dataset_dir), "splits": {}}
    for split in ("train", "val"):
        jsonl = dataset_dir / f"{split}.jsonl"
        if not jsonl.exists():
            raise SystemExit(f"Missing SFT file: {jsonl}. Run generate_floorplan_dataset.py first.")
        rows = _load_jsonl(jsonl, max_samples)
        missing_images = 0
        bad_answers = 0
        role_errors = 0
        for ex in rows:
            img = dataset_dir / ex["image"]
            if not img.exists():
                missing_images += 1
            try:
                ans = json.loads(ex["answer"])
            except Exception:
                bad_answers += 1
                continue
            if not REQUIRED_UNDERSTANDING_KEYS.issubset(ans.keys()):
                bad_answers += 1
            for room in ans.get("rooms", []):
                box = room.get("approx_bbox_norm") or []
                if len(box) != 4 or any(v < 0 or v > 1 for v in box) or room.get("role") not in VALID_ROLES:
                    role_errors += 1
            if not ex.get("messages") or len(ex["messages"]) != 2:
                bad_answers += 1
        if missing_images or bad_answers or role_errors:
            raise SystemExit(
                f"Invalid {split} split: missing_images={missing_images}, "
                f"bad_answers={bad_answers}, room_errors={role_errors}"
            )
        report["splits"][split] = {
            "examples": len(rows),
            "avg_prompt_chars": round(sum(len(e["prompt"]) for e in rows) / max(1, len(rows))),
            "avg_answer_chars": round(sum(len(e["answer"]) for e in rows) / max(1, len(rows))),
        }
    return report


def _make_collate_fn(processor, dataset_dir: Path):
    import torch
    from qwen_vl_utils import process_vision_info
    from PIL import Image

    def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        full_texts: List[str] = []
        prompt_texts: List[str] = []
        images: List[Any] = []
        for ex in batch:
            msgs = copy.deepcopy(ex["messages"])
            img = Image.open(dataset_dir / ex["image"]).convert("RGB")
            for part in msgs[0]["content"]:
                if part.get("type") == "image":
                    part["image"] = img
            full_texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
            prompt_texts.append(processor.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True))
            image_inputs, _videos = process_vision_info(msgs)
            images.extend(image_inputs or [])

        full = processor(text=full_texts, images=images, padding=True, return_tensors="pt")
        prompt_only = processor(text=prompt_texts, images=images, padding=True, return_tensors="pt")
        prompt_lens = prompt_only["attention_mask"].sum(dim=1).tolist()
        labels = full["input_ids"].clone()
        for i, plen in enumerate(prompt_lens):
            labels[i, : int(plen)] = -100
        labels[full["attention_mask"] == 0] = -100
        batch_out: Dict[str, Any] = {
            "input_ids": full["input_ids"],
            "attention_mask": full["attention_mask"],
            "labels": labels,
        }
        for key in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
            if key in full and full[key] is not None:
                batch_out[key] = full[key]
        return batch_out

    return collate


def _infer_model_forward(model, batch: Dict[str, Any]):
    kwargs = {k: v for k, v in batch.items()}
    return model(**kwargs)


def _get_vision_tower(model):
    """Finds the vision tower across Transformers 4.x / 5.x module layouts."""
    inner = getattr(model, "model", model)
    for owner in (inner, model):
        for attr in ("visual", "vision_tower"):
            module = getattr(owner, attr, None)
            if module is not None:
                return module
    return None


def _build_tiny_smoke_model(out_dir: Path, base_model: str = DEFAULT_MODEL) -> Path:
    """Writes a randomly-initialised, tiny Qwen2.5-VL model + real tokenizer to ``out_dir``.

    Used by ``--tiny-smoke`` to exercise the full LoRA training / adapter
    saving / merge pipeline on CPU in a couple of minutes. The resulting
    weights are random and carry no floor-plan knowledge.
    """
    from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    cfg = Qwen2_5_VLConfig.from_pretrained(base_model)
    text = cfg.text_config
    text.hidden_size = 64
    text.intermediate_size = 128
    text.num_hidden_layers = 2
    text.num_attention_heads = 4
    text.num_key_value_heads = 2
    text.max_position_embeddings = 4096
    if hasattr(text, "head_dim"):
        text.head_dim = 16
    rope = {"rope_type": "default", "mrope_section": [2, 3, 3], "rope_theta": 1000000.0}
    text.rope_parameters = rope
    if hasattr(text, "layer_types"):
        text.layer_types = ["full_attention"] * 2

    vision = cfg.vision_config
    vision.depth = 2
    vision.hidden_size = 64
    vision.intermediate_size = 128
    vision.num_heads = 4
    vision.out_hidden_size = 64
    vision.fullatt_block_indexes = [1]

    model = Qwen2_5_VLForConditionalGeneration(cfg)
    processor = AutoProcessor.from_pretrained(base_model)
    ip = getattr(processor, "image_processor", None)
    if ip is not None:
        ip.min_pixels = 28 * 28 * 4
        ip.max_pixels = 28 * 28 * 64
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "right"

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"TINY_SMOKE_MODEL_READY dir={out_dir} params={n_params / 1e6:.2f}M "
        "(random weights, pipeline test only)",
        flush=True,
    )
    return out_dir


def train(args: argparse.Namespace) -> int:
    import torch
    import torch.nn as nn
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device:
        device = torch.device(args.device)
    if device.type == "cpu" and not args.allow_cpu:
        raise SystemExit(
            "No CUDA GPU detected. Fine-tuning Qwen2.5-VL-3B on CPU is impractical.\n"
            "Run on a GPU machine (16+ GB VRAM for bf16 LoRA or 12+ GB with --use-4bit),\n"
            "or pass --allow-cpu to attempt a very slow run / --validate-only to test the data."
        )
    if args.use_4bit and device.type != "cuda":
        raise SystemExit("--use-4bit requires a CUDA GPU (bitsandbytes)")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_dir = args.dataset.resolve()
    train_examples = _load_jsonl(dataset_dir / "train.jsonl")
    if args.max_samples:
        train_examples = select_subset(train_examples, args.max_samples, getattr(args, "subset_mode", "stratified"))
    val_examples = _load_jsonl(dataset_dir / "val.jsonl", args.max_val_samples)
    if not train_examples:
        raise SystemExit("No training examples found")

    processor = AutoProcessor.from_pretrained(args.model)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and getattr(args, "max_pixels", 0):
        # Cap the vision token budget (same default as the backend: ~896x896).
        image_processor.min_pixels = 28 * 28 * 4
        image_processor.max_pixels = int(args.max_pixels)

    load_kwargs: Dict[str, Any] = {}
    if args.use_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = (
            torch.bfloat16 if (args.bf16 and torch.cuda.is_bf16_supported()) else torch.float16
        )
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"
        print(f"Loading Qwen2.5-VL in 4-bit (QLoRA, compute={compute_dtype})...")
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
        if device.type == "cuda":
            load_kwargs["device_map"] = "auto"
        print(f"Loading Qwen2.5-VL ({load_kwargs.get('torch_dtype')})...")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    if device.type == "cpu":
        model.to(device)
    model.config.use_cache = False
    language_model = getattr(getattr(model, "model", None), "language_model", None)
    if language_model is not None and hasattr(language_model, "config"):
        language_model.config.use_cache = False

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if args.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif not getattr(args, "tiny_smoke", False):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
        exclude_modules=r".*visual.*" if not args.train_vision else None,
    )
    if not args.train_vision:
        vision = _get_vision_tower(model)
        if vision is not None:
            vision.requires_grad_(False)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    collate_fn = _make_collate_fn(processor, dataset_dir)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(
        train_examples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        generator=generator,
    )
    val_loader = None
    if val_examples:
        val_loader = torch.utils.data.DataLoader(
            val_examples, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0,
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_examples) / args.batch_size / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda" and (args.bf16 or args.fp16)
    amp_dtype = (
        torch.bfloat16 if (args.bf16 and torch.cuda.is_bf16_supported()) else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda") if (use_amp and amp_dtype == torch.float16) else None

    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "train_log.jsonl"
    best_val: float | None = None
    global_step = 0
    t_start = time.time()

    def move_batch(b: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v.to(device) if hasattr(v, "to") else v for k, v in b.items()}

    def eval_loss() -> float | None:
        if val_loader is None:
            return None
        model.eval()
        losses: List[float] = []
        with torch.inference_mode():
            for raw in val_loader:
                b = move_batch(raw)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = _infer_model_forward(model, b)
                losses.append(float(out.loss.detach().float().item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        micro = 0
        for batch_idx, raw in enumerate(train_loader, start=1):
            b = move_batch(raw)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = _infer_model_forward(model, b)
                loss = out.loss / args.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.detach().float().item())
            micro += 1
            if batch_idx % args.grad_accum == 0 or batch_idx == len(train_loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.logging_steps == 0 or global_step == total_steps:
                    elapsed = time.time() - t_start
                    entry = {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "loss": round(running / max(1, micro), 4),
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                        "grad_norm": round(float(grad_norm), 4),
                        "elapsed_s": round(elapsed, 1),
                    }
                    print("TRAIN", json.dumps(entry), flush=True)
                    with open(log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry) + "\n")
                running = 0.0
                micro = 0

        val_loss = eval_loss()
        ckpt_dir = args.output / f"checkpoint-epoch-{epoch + 1}"
        model.save_pretrained(str(ckpt_dir))
        processor.save_pretrained(str(ckpt_dir))
        print(f"EPOCH {epoch + 1}/{args.epochs} done, val_loss={val_loss}", flush=True)
        if val_loss is not None and (best_val is None or val_loss < best_val):
            best_val = val_loss
            model.save_pretrained(str(args.output / "adapter"))
            processor.save_pretrained(str(args.output / "adapter"))
            print(f"Saved new best LoRA adapter to {args.output / 'adapter'}", flush=True)

    if not (args.output / "adapter").exists():
        model.save_pretrained(str(args.output / "adapter"))
        processor.save_pretrained(str(args.output / "adapter"))
    print(f"QWEN_LORA_TRAINING_DONE adapter={args.output / 'adapter'}")
    return 0


def merge_adapter(args: argparse.Namespace) -> int:
    """Merges the trained LoRA adapter into the base HF model for inference/serving."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    adapter_dir = args.adapter or (args.output / "adapter")
    merged_dir = args.merged_output or (args.output / "merged")
    if not adapter_dir.exists():
        raise SystemExit(f"Adapter not found: {adapter_dir}")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    load_kwargs: Dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if device == "cpu":
        load_kwargs["low_cpu_mem_usage"] = True
        load_kwargs["device_map"] = "cpu"
        print(f"Loading base model {args.model} on CPU for merge (needs ~10-16 GB RAM)...")
    else:
        load_kwargs["device_map"] = "auto"
        print(f"Loading base model {args.model} on {device} for merge...")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    proc_src = str(adapter_dir) if (adapter_dir / "preprocessor_config.json").exists() else args.model
    AutoProcessor.from_pretrained(proc_src).save_pretrained(str(merged_dir))
    print(f"Saved merged model to {merged_dir}")
    print(
        "Serve it with any OpenAI-compatible server (vLLM: `vllm serve <dir> --served-model-name qwen-floorplan`) "
        "and set AASHRAY_QWEN_VL_BASE_URL=http://localhost:8000/v1, AASHRAY_QWEN_VL_MODEL=qwen-floorplan."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--train-vision", action="store_true", help="Also adapt the vision tower (default: LLM only)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit training rows (see --subset-mode)")
    parser.add_argument(
        "--subset-mode", choices=["stratified", "head"], default="stratified",
        help="How --max-samples picks rows: stratified keeps the real/synthetic mix, head takes the first rows",
    )
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--max-pixels", type=int, default=802816,
        help="Vision pixel cap for the image processor (~896x896; matches AASHRAY_QWEN_VL_MAX_PIXELS)",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Alias of --validate-only")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--merged-output", type=Path, default=None)
    parser.add_argument(
        "--tiny-smoke", action="store_true",
        help="CPU pipeline self-test on a randomly initialised tiny Qwen2.5-VL config "
             "(uses the real tokenizer); NOT a real fine-tune",
    )
    args = parser.parse_args()

    if args.fp16:
        args.bf16 = False

    # Merging only needs the adapter + base model, not the training dataset.
    if args.merge_only and not (args.validate_only or args.dry_run):
        return merge_adapter(args)

    report = validate_dataset(args.dataset.resolve(), args.max_samples)
    print("DATASET_OK", json.dumps(report, indent=2), flush=True)
    if args.validate_only or args.dry_run:
        return 0
    if args.tiny_smoke:
        if "--output" not in sys.argv:
            args.output = Path(tempfile.mkdtemp(prefix="aashray_qwen_tiny_smoke_"))
        smoke_dir = args.output / "_tiny_smoke_model"
        _build_tiny_smoke_model(smoke_dir, args.model)
        print(f"TINY_SMOKE_OUTPUT {args.output}", flush=True)
        args.model = str(smoke_dir)
        args.device = "cpu"
        args.allow_cpu = True
        args.fp16 = False
        args.bf16 = False
        if args.max_samples is None:
            args.max_samples = 2
        if args.max_val_samples is None:
            args.max_val_samples = 1
        args.max_pixels = min(args.max_pixels or 802816, 28 * 28 * 64)
        if args.epochs > 1 and "--epochs" not in sys.argv:
            args.epochs = 1
    if args.merge_only:
        return merge_adapter(args)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
