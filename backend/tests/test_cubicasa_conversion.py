"""Tests for CubiCasa5K -> AASHRAY YOLO / Qwen-VL dataset conversion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from backend.floorplan_ai import QWEN_SCHEMA_PROMPT
from backend.training import convert_cubicasa_to_vlm, convert_cubicasa_to_yolo
from backend.training.cubicasa_common import (
    CLASS_NAMES,
    build_vlm_understanding,
    display_room_name,
    find_dataset_root,
    parse_svg,
    role_for_room,
    subsample_evenly,
    discover_samples,
)
from backend.training.train_qwen_vl_lora import REQUIRED_UNDERSTANDING_KEYS, validate_dataset


SAMPLE_SVG = """<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">
  <g id="Model" class="Model v1-1">
    <g class="Floor">
      <g id="Floor-1" transform="matrix(1,0,0,1,0,0)" class="Floorplan Floor-1">
        <g class="Space Outdoor"><polygon points="0,0 100,0 100,20 0,20 0,0"/></g>
        <g class="Space LivingRoom"><polygon points="40,160 360,160 360,260 40,260 40,160"/></g>
        <g class="Space Kitchen"><polygon points="40,40 360,40 360,140 40,140 40,40"/></g>
        <g class="Space StairWell"><polygon points="300,60 350,60 350,120 300,120 300,60"/></g>
        <g class="Space Closet WalkIn"><polygon points="60,60 110,60 110,100 60,100 60,60"/></g>
        <g id="Wall" class="Wall External">
          <polygon points="20,20 380,20 380,40 20,40 20,20"/>
          <g id="Window" class="Window Regular"><polygon points="120,20 160,20 160,40 120,40 120,20"/></g>
        </g>
        <g id="Wall" class="Wall External">
          <polygon points="20,260 380,260 380,280 20,280 20,260"/>
          <g id="Door" class="Door Swing Opposite"><polygon points="180,260 220,260 220,280 180,280 180,260"/></g>
        </g>
        <g id="Wall" class="Wall">
          <polygon points="40,140 360,140 360,160 40,160 40,140"/>
          <g id="Door" class="Door Swing Beside"><polygon points="80,140 110,140 110,160 80,160 80,140"/></g>
        </g>
        <g id="Wall" class="Wall External"><polygon points="20,40 40,40 40,260 20,260 20,40"/></g>
        <g id="Wall" class="Wall External">
          <polygon points="360,40 380,40 380,260 360,260 360,40"/>
          <g id="Window" class="Window Regular"><polygon points="360,80 380,80 380,110 360,110 360,80"/></g>
        </g>
        <g class="FixedFurniture Sauna Stove"><g class="BoundaryPolygon"><polygon points="200,60 220,60 220,80 200,80 200,60"/></g></g>
      </g>
    </g>
  </g>
</svg>
"""

MULTI_FLOOR_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" viewBox="0 0 200 100">
  <g class="Floorplan Floor-1">
    <g class="Space Bedroom"><polygon points="10,10 90,10 90,90 10,90 10,10"/></g>
  </g>
  <g class="Floorplan Floor-2">
    <g class="Space Kitchen"><polygon points="100,10 190,10 190,90 100,90 100,10"/></g>
  </g>
</svg>
"""

TRANSFORM_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" viewBox="0 0 200 100">
  <g class="Floorplan Floor-1" transform="matrix(1,0,0,1,0,0)">
    <g transform="translate(20,10)">
      <g class="Space Bedroom" transform="scale(2)"><polygon points="0,0 50,0 50,25 0,25 0,0"/></g>
    </g>
  </g>
</svg>
"""


def _write_png(path: Path, size: tuple[int, int] = (400, 300)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (255, 255, 255)).save(path)


def _make_cubicasa_fixture(root: Path, with_image: bool = True) -> Path:
    """Creates <root>/cubicasa5k with 6 samples across train/val/test."""
    ds = root / "cubicasa5k"
    layout = {
        "train": ["high_quality/1", "colorful/2"],
        "val": ["high_quality/3", "colorful/4"],
        "test": ["high_quality/5", "colorful/6"],
    }
    for split, folders in layout.items():
        for folder in folders:
            sample_dir = ds / folder
            sample_dir.mkdir(parents=True, exist_ok=True)
            (sample_dir / "model.svg").write_text(SAMPLE_SVG, encoding="utf-8")
            if with_image:
                _write_png(sample_dir / "F1_scaled.png")
        (ds / f"{split}.txt").write_text("\n".join(folders) + "\n", encoding="utf-8")
    return ds


def _understanding_payload(name: str = "BEDROOM") -> dict:
    return {
        "building_type": "single-storey residence",
        "storeys": 1,
        "summary": "Synthetic test plan with one bedroom.",
        "rooms": [{
            "name": name, "role": "bedroom", "approx_bbox_norm": [0.1, 0.1, 0.5, 0.5],
            "evidence": "room label text inside the room outline",
        }],
        "entrances": [],
        "windows": {"count": 1, "locations": ["north wall (1)"], "facade_notes": "x"},
        "features": [],
        "text_found": ["3.0 m"],
        "orientation_notes": "north up",
        "uncertainties": [],
        "confidence": 0.9,
    }


def _make_synthetic_vlm(root: Path) -> Path:
    syn = root / "synthetic_vlm"
    for split in ("train", "val", "test"):
        sid = f"{split}_syn"
        img_rel = f"images/{split}/{sid}.png"
        _write_png(syn / img_rel)
        understanding = _understanding_payload()
        ann = {
            "id": sid, "split": split, "image": img_rel, "width": 400, "height": 300,
            "meta": {"source": "synthetic"}, "context": "Synthetic context.",
            "understanding": understanding,
        }
        (syn / "annotations" / split).mkdir(parents=True, exist_ok=True)
        (syn / "annotations" / split / f"{sid}.json").write_text(json.dumps(ann), encoding="utf-8")
    # train/val jsonl exist; test deliberately has no jsonl (like the synthetic generator)
    for split in ("train", "val"):
        sid = f"{split}_syn"
        img_rel = f"images/{split}/{sid}.png"
        prompt = QWEN_SCHEMA_PROMPT + "\n\nDeterministic OpenCV pre-analysis (use only as cross-check, trust the image): Synthetic context."
        answer = json.dumps(_understanding_payload(), ensure_ascii=False)
        row = {
            "id": sid, "image": img_rel, "prompt": prompt, "answer": answer,
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": img_rel}, {"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ],
        }
        (syn / f"{split}.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return syn


def _make_synthetic_yolo(root: Path) -> Path:
    syn = root / "synthetic_yolo"
    for split in ("train", "val", "test"):
        sid = f"{split}_syn"
        _write_png(syn / "images" / split / f"{sid}.png")
        (syn / "labels" / split).mkdir(parents=True, exist_ok=True)
        (syn / "labels" / split / f"{sid}.txt").write_text("5 0.5 0.5 0.1 0.1\n4 0.2 0.2 0.4 0.05\n", encoding="utf-8")
    return syn


# ---------------------------------------------------------------------------
# Parsing / geometry
# ---------------------------------------------------------------------------

def test_parse_svg_extracts_classes_and_excludes_outdoor(tmp_path: Path):
    svg = tmp_path / "model.svg"
    svg.write_text(SAMPLE_SVG, encoding="utf-8")
    parsed = parse_svg(svg)
    assert parsed.width == 400 and parsed.height == 300
    assert parsed.floor_count == 1
    assert len(parsed.walls) == 5
    assert len(parsed.doors) == 2
    assert len(parsed.windows) == 2
    assert len(parsed.spaces) == 5
    assert {s.subtype for s in parsed.spaces} == {"Outdoor", "LivingRoom", "Kitchen", "StairWell", "Closet"}

    understanding, extras = build_vlm_understanding(parsed)
    assert REQUIRED_UNDERSTANDING_KEYS.issubset(understanding.keys())
    assert understanding["building_type"] == "single-storey residence"
    assert understanding["storeys"] == 1
    assert understanding["text_found"] == []
    assert understanding["orientation_notes"].lower().startswith("none visible")
    assert any("north" in u.lower() for u in understanding["uncertainties"])

    names = [r["name"] for r in understanding["rooms"]]
    roles = {r["name"]: r["role"] for r in understanding["rooms"]}
    assert names == ["Living Room", "Kitchen", "Walk-in Closet"]
    assert roles == {"Living Room": "living", "Kitchen": "kitchen", "Walk-in Closet": "store"}
    living = understanding["rooms"][0]
    assert living["approx_bbox_norm"] == pytest.approx([0.1, 0.5333, 0.9, 0.8667], abs=1e-3)

    assert understanding["windows"]["count"] == 2
    assert understanding["windows"]["locations"] == ["top wall (1)", "right wall (1)"]
    assert len(understanding["entrances"]) == 1
    assert "bottom" in understanding["entrances"][0]["location"]
    assert understanding["entrances"][0]["facing"] == "unknown"
    assert "staircase" in understanding["features"]
    assert "sauna" in understanding["features"]
    assert extras["exterior_door_count"] == 1
    assert extras["interior_door_count"] == 1
    assert extras["stair_count"] == 1


def test_parse_svg_handles_nested_transforms(tmp_path: Path):
    svg = tmp_path / "model.svg"
    svg.write_text(TRANSFORM_SVG, encoding="utf-8")
    parsed = parse_svg(svg)
    assert len(parsed.spaces) == 1
    box = parsed.spaces[0].poly.box_norm
    # translate(20,10) then scale(2) on polygon (0..50, 0..25) -> (20..120, 10..60) in 200x100
    assert box == pytest.approx([0.1, 0.1, 0.6, 0.6], abs=1e-4)


def test_parse_svg_selects_first_floor_and_counts_storeys(tmp_path: Path):
    svg = tmp_path / "model.svg"
    svg.write_text(MULTI_FLOOR_SVG, encoding="utf-8")
    parsed = parse_svg(svg)
    assert parsed.floor_count == 2
    assert [s.subtype for s in parsed.spaces] == ["Bedroom"]
    understanding, extras = build_vlm_understanding(parsed)
    assert understanding["storeys"] == 2
    assert understanding["building_type"] == "multi-storey residence"
    assert extras["floor_count"] == 2


VIEWBOX_MISMATCH_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">
  <g id="Floor-1" class="Floorplan Floor-1">
    <g class="Space Bedroom"><polygon points="10,10 60,10 60,40 10,40 10,10"/></g>
    <g id="Wall" class="Wall External"><polygon points="10,10 60,10 60,14 10,14 10,10"/></g>
    <g id="Wall" class="Wall External"><polygon points="10,40 60,40 60,44 10,44 10,40"/>
      <g id="Door" class="Door Swing"><polygon points="30,40 40,40 40,44 30,44 30,40"/></g></g>
  </g>
</svg>
"""

EMPTY_FLOOR1_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" viewBox="0 0 200 100">
  <g class="Floor"><g id="Floor-1" class="Floorplan Floor-1"/></g>
  <g class="Floor" style="display: none;"><g id="Floor-2" class="Floorplan Floor-2">
    <g class="Space Kitchen"><polygon points="100,10 190,10 190,90 100,90 100,10"/></g>
  </g></g>
</svg>
"""


def test_parse_svg_uses_raster_pixels_not_stale_viewbox(tmp_path: Path):
    """CubiCasa annotation coordinates are raw F1_scaled.png pixels; the SVG
    viewBox may have a totally different aspect (most real plans do)."""
    svg = tmp_path / "model.svg"
    svg.write_text(VIEWBOX_MISMATCH_SVG, encoding="utf-8")
    # Without image_size the viewBox is the fallback canvas.
    fallback = parse_svg(svg)
    assert fallback.width == 100 and fallback.height == 100
    assert fallback.spaces[0].poly.box_norm == pytest.approx([0.1, 0.1, 0.6, 0.4], abs=1e-4)

    # With the raster size (200x400) coordinates stay raw pixels of the image.
    parsed = parse_svg(svg, image_size=(200, 400))
    assert parsed.width == 200 and parsed.height == 400
    bed = next(s for s in parsed.spaces if s.subtype == "Bedroom")
    assert bed.poly.box_norm == pytest.approx([0.05, 0.025, 0.3, 0.1], abs=1e-4)
    door = parsed.doors[0]
    assert door.polys[0].box_norm == pytest.approx([0.15, 0.1, 0.2, 0.11], abs=1e-4)


def test_convert_yolo_uses_raster_dimensions_for_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ds = tmp_path / "cubicasa5k"
    sample_dir = ds / "high_quality/9"
    sample_dir.mkdir(parents=True)
    (sample_dir / "model.svg").write_text(VIEWBOX_MISMATCH_SVG, encoding="utf-8")
    _write_png(sample_dir / "F1_scaled.png", size=(200, 400))
    for split in ("train", "val", "test"):
        (ds / f"{split}.txt").write_text("high_quality/9\n", encoding="utf-8")
    out = tmp_path / "out_rawpx"
    _run_cli(monkeypatch, convert_cubicasa_to_yolo, [
        "--raw", str(tmp_path), "--out", str(out), "--no-synthetic", "--splits", "train",
    ])
    lines = (out / "labels" / "train" / "cub_high_quality_9.txt").read_text(encoding="utf-8").splitlines()
    boxes = {}
    for line in lines:
        cls_id, xc, yc, w, h = line.split()
        boxes.setdefault(int(cls_id), []).append((float(xc), float(yc), float(w), float(h)))
    # room: x 10..60 / 200, y 10..40 / 400 -> center (0.175, 0.0625), size (0.25, 0.075)
    assert boxes[3][0] == pytest.approx((0.175, 0.0625, 0.25, 0.075), abs=1e-5)
    # door: x 30..40 / 200, y 40..44 / 400 -> center (0.175, 0.105), size (0.05, 0.01)
    assert boxes[1][0] == pytest.approx((0.175, 0.105, 0.05, 0.01), abs=1e-5)


def test_parse_svg_empty_floor1_falls_back_to_annotated_floor(tmp_path: Path):
    svg = tmp_path / "model.svg"
    svg.write_text(EMPTY_FLOOR1_SVG, encoding="utf-8")
    parsed = parse_svg(svg, image_size=(200, 100))
    assert parsed.floor_count == 2
    assert [s.subtype for s in parsed.spaces] == ["Kitchen"]
    assert parsed.spaces[0].poly.box_norm == pytest.approx([0.5, 0.1, 0.95, 0.9], abs=1e-4)


def test_room_display_and_role_mapping():
    assert display_room_name("LivingRoom") == "Living Room"
    assert display_room_name("Closet", "WalkIn") == "Walk-in Closet"
    assert display_room_name("ExerciseRoom") == "Exercise Room"
    assert display_room_name("DraughtLobby") == "Lobby"
    assert role_for_room("LivingRoom") == "living"
    assert role_for_room("Bedroom") == "bedroom"
    assert role_for_room("Sauna") == "bathroom"
    assert role_for_room("Garage") == "store"
    assert role_for_room("Office") == "other"


def test_find_dataset_root_autodetects_nested_and_subsample(tmp_path: Path):
    ds = _make_cubicasa_fixture(tmp_path)
    assert find_dataset_root(tmp_path) == ds.resolve()
    assert find_dataset_root(ds) == ds.resolve()
    samples = discover_samples(ds, splits=["train"])
    assert [s.folder for s in samples] == ["colorful/2", "high_quality/1"]
    sub = subsample_evenly(samples, 1)
    assert len(sub) == 1 and sub[0].split == "train"
    # subsample is deterministic
    assert [s.folder for s in subsample_evenly(samples, 1)] == [s.folder for s in sub]
    # no cap keeps everything
    assert len(subsample_evenly(samples, None)) == 2


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------

def _run_cli(monkeypatch: pytest.MonkeyPatch, module, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["convert", *argv])
    assert module.main() == 0


def test_convert_yolo_hybrid_layout_and_boxes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ds = _make_cubicasa_fixture(tmp_path)
    syn = _make_synthetic_yolo(tmp_path)
    out = tmp_path / "out_yolo"
    _run_cli(monkeypatch, convert_cubicasa_to_yolo, [
        "--raw", str(tmp_path), "--out", str(out), "--synthetic-dir", str(syn),
    ])

    yaml_text = (out / "dataset.yaml").read_text(encoding="utf-8")
    assert "nc: 6" in yaml_text
    assert "names: [wall, door, window, room, dimension, stair]" in yaml_text
    assert f"path: {out.resolve().as_posix()}" in yaml_text

    for split in ("train", "val", "test"):
        imgs = sorted((out / "images" / split).glob("*.png"))
        lbls = sorted((out / "labels" / split).glob("*.txt"))
        assert len(imgs) == 3  # 2 CubiCasa (fixture) + 1 synthetic
        assert len(lbls) == 3
        # both sources present
        assert any(p.name.startswith("cub_") for p in imgs)
        assert any(p.name.startswith(f"{split}_syn") for p in imgs)

    # Inspect one CubiCasa label file: category/4 -> cub_colorful_4 on val
    cubi_label = (out / "labels" / "val" / "cub_high_quality_3.txt").read_text(encoding="utf-8").strip().splitlines()
    by_class = {name: [] for name in CLASS_NAMES}
    for line in cubi_label:
        parts = line.split()
        cls_id = int(parts[0])
        vals = [float(v) for v in parts[1:]]
        assert len(vals) == 4
        xc, yc, w, h = vals
        assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0
        assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
        assert xc - w / 2 >= -1e-6 and xc + w / 2 <= 1.0 + 1e-6
        assert yc - h / 2 >= -1e-6 and yc + h / 2 <= 1.0 + 1e-6
        by_class[CLASS_NAMES[cls_id]].append((xc, yc, w, h))
    assert len(by_class["wall"]) == 5
    assert len(by_class["door"]) == 2
    assert len(by_class["window"]) == 2
    assert len(by_class["room"]) == 3  # LivingRoom, Kitchen, Walk-in Closet (Outdoor & StairWell excluded)
    assert len(by_class["stair"]) == 1
    assert len(by_class["dimension"]) == 0
    # Exterior door box: x 0.45..0.55, y 0.8667..0.9333 -> center (0.5, 0.9), size (0.1, 0.0667)
    assert any(
        xc == pytest.approx(0.5, abs=1e-4) and yc == pytest.approx(0.9, abs=1e-4)
        and w == pytest.approx(0.1, abs=1e-4) and h == pytest.approx(0.0667, abs=1e-3)
        for xc, yc, w, h in by_class["door"]
    )

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["cubicasa"]["converted_per_split"] == {"train": 2, "val": 2, "test": 2}
    assert manifest["synthetic"]["images"] == {"train": 1, "val": 1, "test": 1}
    assert manifest["totals"]["images"] == {"train": 3, "val": 3, "test": 3}
    assert manifest["totals"]["boxes"]["dimension"] == 3  # only synthetic supplies dimension
    assert manifest["cubicasa"]["parse_errors"] == []
    assert manifest["cubicasa"]["image_dims_missing"] == 0


def test_convert_yolo_no_synthetic_and_max_per_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _make_cubicasa_fixture(tmp_path)
    out = tmp_path / "out_yolo_pure"
    _run_cli(monkeypatch, convert_cubicasa_to_yolo, [
        "--raw", str(tmp_path), "--out", str(out),
        "--no-synthetic", "--max-per-split", "1",
    ])
    for split in ("train", "val", "test"):
        assert len(list((out / "images" / split).glob("*.png"))) == 1
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"]["enabled"] is False
    assert manifest["totals"]["boxes"]["dimension"] == 0
    assert manifest["cubicasa"]["converted_per_split"] == {"train": 1, "val": 1, "test": 1}


def test_convert_vlm_hybrid_records_validate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _make_cubicasa_fixture(tmp_path)
    syn = _make_synthetic_vlm(tmp_path)
    out = tmp_path / "out_vlm"
    _run_cli(monkeypatch, convert_cubicasa_to_vlm, [
        "--raw", str(tmp_path), "--out", str(out), "--synthetic-dir", str(syn),
    ])

    # validate_dataset checks train/val image existence, schema, roles and messages.
    report = validate_dataset(out)
    assert report["splits"]["train"]["examples"] == 3  # 2 CubiCasa + 1 synthetic
    assert report["splits"]["val"]["examples"] == 3

    test_rows = [json.loads(line) for line in (out / "test.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(test_rows) == 3
    assert test_rows[0]["id"].startswith("cub_")  # real plans first for eval subsets
    assert any(row["id"] == "test_syn" for row in test_rows)

    cubi_row = test_rows[0]
    assert cubi_row["prompt"].startswith(QWEN_SCHEMA_PROMPT)
    assert "400x300px" in cubi_row["prompt"]
    assert len(cubi_row["messages"]) == 2
    assert cubi_row["messages"][0]["role"] == "user"
    assert cubi_row["messages"][0]["content"][0]["type"] == "image"
    assert cubi_row["messages"][0]["content"][0]["image"] == cubi_row["image"]
    assert cubi_row["messages"][1]["content"][0]["text"] == cubi_row["answer"]
    assert (out / cubi_row["image"]).exists()

    understanding = json.loads(cubi_row["answer"])
    assert REQUIRED_UNDERSTANDING_KEYS.issubset(understanding.keys())
    assert [r["name"] for r in understanding["rooms"]] == ["Living Room", "Kitchen", "Walk-in Closet"]
    assert understanding["windows"]["count"] == 2
    assert len(understanding["entrances"]) == 1
    assert understanding["entrances"][0]["facing"] == "unknown"
    assert "bottom" in understanding["entrances"][0]["location"]
    assert understanding["text_found"] == []

    ann = json.loads((out / "annotations" / "test" / f"{cubi_row['id']}.json").read_text(encoding="utf-8"))
    assert ann["meta"]["source"] == "cubicasa5k"
    assert ann["meta"]["category"] in {"high_quality", "colorful"}
    assert ann["image"] == cubi_row["image"]

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["totals"]["records_per_split"] == {"train": 3, "val": 3, "test": 3}
    assert manifest["cubicasa"]["converted_per_split"] == {"train": 2, "val": 2, "test": 2}
    assert manifest["cubicasa"]["rooms_zero"] == 0
    assert manifest["cubicasa"]["exterior_doors_total"] == 6


def test_convert_vlm_pure_and_max_per_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _make_cubicasa_fixture(tmp_path)
    out = tmp_path / "out_vlm_pure"
    _run_cli(monkeypatch, convert_cubicasa_to_vlm, [
        "--raw", str(tmp_path), "--out", str(out),
        "--no-synthetic", "--max-per-split", "1",
    ])
    for split in ("train", "val", "test"):
        rows = [json.loads(l) for l in (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l]
        assert len(rows) == 1
    report = validate_dataset(out)
    assert report["splits"]["train"]["examples"] == 1
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"]["enabled"] is False
    assert manifest["totals"]["records_total"] == 3


def test_convert_vlm_downscales_stored_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _make_cubicasa_fixture(tmp_path)
    out = tmp_path / "out_vlm_small"
    _run_cli(monkeypatch, convert_cubicasa_to_vlm, [
        "--raw", str(tmp_path), "--out", str(out), "--no-synthetic", "--splits", "train",
        "--max-image-side", "200",
    ])
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert len(rows) == 2
    row = rows[0]
    with Image.open(out / row["image"]) as im:
        assert im.size == (200, 150)
    assert "200x150px" in row["prompt"]
    ans = json.loads(row["answer"])
    # Uniform downscale keeps normalized boxes identical to the 400x300 original.
    assert ans["rooms"][0]["approx_bbox_norm"] == pytest.approx([0.1, 0.5333, 0.9, 0.8667], abs=1e-3)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["options"]["max_image_side"] == 200
    assert manifest["cubicasa"]["images_downscaled"] == 2


def test_converters_detect_nested_root_and_overwrite_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _make_cubicasa_fixture(tmp_path)
    out = tmp_path / "out_guard"
    out.mkdir()
    (out / "keep.txt").write_text("user data", encoding="utf-8")
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, convert_cubicasa_to_vlm, [
            "--raw", str(tmp_path), "--out", str(out), "--no-synthetic", "--splits", "train",
        ])
    # overwrite replaces the converter output directory
    _run_cli(monkeypatch, convert_cubicasa_to_vlm, [
        "--raw", str(tmp_path), "--out", str(out), "--no-synthetic", "--splits", "train", "--overwrite",
    ])
    assert not (out / "keep.txt").exists()
    assert (out / "manifest.json").exists()
