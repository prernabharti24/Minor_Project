"""Tests for the synthetic floor plan dataset generator and SFT validation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.training.generate_floorplan_dataset import CLASS_NAMES, generate_dataset
from backend.training.train_qwen_vl_lora import validate_dataset
from backend.floorplan_ai import QwenVLService


def test_generate_small_floorplan_dataset(tmp_path):
    out = tmp_path / "floorplan"
    manifest = generate_dataset(out, n_train=3, n_val=2, n_test=1, seed=7)
    assert manifest["total"] == 6
    assert manifest["classes"] == CLASS_NAMES
    assert manifest["instances_per_class"]["wall"] > 0
    assert manifest["instances_per_class"]["room"] > 0

    yaml_text = (out / "yolo" / "dataset.yaml").read_text(encoding="utf-8")
    assert "nc: 6" in yaml_text
    assert "wall, door, window, room, dimension, stair" in yaml_text

    for split, count in (("train", 3), ("val", 2), ("test", 1)):
        images = sorted((out / "yolo" / "images" / split).glob("*.png"))
        labels = sorted((out / "yolo" / "labels" / split).glob("*.txt"))
        assert len(images) == count and len(labels) == count
        for lbl in labels:
            lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert lines, f"{lbl.name} has no boxes"
            for line in lines:
                parts = line.split()
                assert len(parts) == 5
                cls_id = int(parts[0])
                assert 0 <= cls_id < 6
                vals = [float(v) for v in parts[1:]]
                assert all(0.0 <= v <= 1.0 for v in vals)
                assert vals[2] > 0 and vals[3] > 0

    ann_path = next((out / "vlm" / "annotations" / "train").glob("*.json"))
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    u = ann["understanding"]
    for key in (
        "building_type", "storeys", "summary", "rooms", "entrances", "windows",
        "features", "text_found", "orientation_notes", "uncertainties", "confidence",
    ):
        assert key in u
    assert len(u["rooms"]) >= 1
    for room in u["rooms"]:
        x1, y1, x2, y2 = room["approx_bbox_norm"]
        assert 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0
    assert ann["image"].startswith("images/train/")

    report = validate_dataset(out / "vlm")
    assert report["splits"]["train"]["examples"] == 3
    assert report["splits"]["val"]["examples"] == 2


def test_select_subset_keeps_real_and_synthetic_mix():
    from backend.training.train_qwen_vl_lora import select_subset

    rows = [{"id": f"cub_{i}"} for i in range(100)] + [{"id": f"train_{i:05d}"} for i in range(10)]
    sub = select_subset(rows, 22, "stratified")
    assert len(sub) == 22
    assert sum(r["id"].startswith("cub_") for r in sub) == 20
    assert sum(r["id"].startswith("train_") for r in sub) == 2
    # original ordering (real plans first, synthetic appended) is preserved
    order = [r["id"] for r in rows]
    assert [r["id"] for r in sub] == sorted((r["id"] for r in sub), key=order.index)
    assert [r["id"] for r in select_subset(rows, 5, "head")] == [f"cub_{i}" for i in range(5)]
    assert select_subset(rows, 0, "stratified") == rows
    assert select_subset(rows, 1000, "stratified") == rows


def test_qwen_local_model_dir_is_treated_as_cached(tmp_path):
    model_dir = tmp_path / "merged_qwen"
    model_dir.mkdir()
    assert QwenVLService.is_cached(str(model_dir)) is False
    (model_dir / "model.safetensors").write_bytes(b"stub")
    assert QwenVLService.is_cached(str(model_dir)) is True


def test_model_status_card_is_generated_from_artefacts(tmp_path):
    from backend.training.write_model_status import build_markdown

    metrics_path = tmp_path / "test_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "split": "test",
                "imgsz": 448,
                "device": "cpu",
                "names": {"0": "wall", "1": "door"},
                "map50": 0.9123,
                "map50_95": 0.6789,
                "map75": 0.8,
                "precision": 0.91,
                "recall": 0.92,
                "per_class": {
                    "wall": {"precision": 0.8, "recall": 0.7, "map50": 0.85, "map50_95": 0.5},
                    "door": {"precision": 0.95, "recall": 0.96, "map50": 0.99, "map50_95": 0.8},
                },
            }
        ),
        encoding="utf-8",
    )
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,time,train/box_loss,train/cls_loss,train/l1_loss,metrics/precision(B),"
        "metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,300,1,1,0.01,0.5,0.5,0.6,0.4\n"
        "2,600,1,1,0.01,0.6,0.6,0.7,0.55\n",
        encoding="utf-8",
    )
    md = build_markdown(metrics_path, csv_path, tmp_path / "MODEL_STATUS.md")
    assert "**mAP@50 = 0.9123**" in md and "**mAP@50-95 = 0.6789**" in md
    assert "2 epoch(s) recorded, best epoch 2 (val mAP@50-95 = 0.5500)" in md
    assert "| wall | 0.800 | 0.700 | 0.8500 | 0.5000 |" in md
    assert "**`wall` is the weakest class**" in md
    assert "Qwen2.5-VL-3B building understanding" in md
    assert (tmp_path / "MODEL_STATUS.md").read_text(encoding="utf-8") == md
