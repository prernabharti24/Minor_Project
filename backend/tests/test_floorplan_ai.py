"""Tests for the YOLO26 + Qwen2.5-VL floor plan AI layer.

Model inference is mocked so the suite runs fast without weights/torch; the
contract (coordinate mapping, fallbacks, persistence, API wiring) is tested.
"""

import base64
import os
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from backend import floorplan_ai
    from backend.floorplan_ai import (
        attach_vlm_room_hints,
        build_cv_understanding,
        draw_ai_preview,
        normalise_understanding,
        parse_qwen_json,
        persistable_ai_bundle,
        run_floorplan_ai,
    )
    from backend.floorplan_service import analyze_floorplan_image
    from backend.main import app
except ImportError:  # pragma: no cover
    import floorplan_ai
    from floorplan_ai import (
        attach_vlm_room_hints,
        build_cv_understanding,
        draw_ai_preview,
        normalise_understanding,
        parse_qwen_json,
        persistable_ai_bundle,
        run_floorplan_ai,
    )
    from floorplan_service import analyze_floorplan_image
    from main import app


def _synthetic_plan_bgr() -> np.ndarray:
    """Three-room plan inside a 600x400 canvas; envelope at (100,50)-(500,350)."""
    img = np.full((400, 600, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (100, 50), (500, 350), (20, 20, 20), 8)
    cv2.line(img, (300, 50), (300, 350), (20, 20, 20), 7)
    cv2.line(img, (100, 200), (300, 200), (20, 20, 20), 7)
    cv2.line(img, (300, 260), (500, 260), (20, 20, 20), 7)
    return img


def _png_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def _fake_qwen(available=True, understanding=None, status="ok", error=None):
    return {
        "available": available,
        "provider": "transformers_local",
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "status": status,
        "understanding": understanding,
        "raw_text": '{"summary": "ok"}' if available else None,
        "elapsed_ms": 12,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Parsing / normalisation
# ---------------------------------------------------------------------------

def test_parse_qwen_json_variants():
    assert parse_qwen_json('{"summary": "plain", "rooms": []}')["_parsed"] is True
    fenced = parse_qwen_json('```json\n{"summary": "fenced", "rooms": []}\n```')
    assert fenced["_parsed"] is True and fenced["summary"] == "fenced"
    prose = parse_qwen_json('Here is the result:\n{"summary": "wrapped", "rooms": []}\nHope this helps.')
    assert prose["_parsed"] is True and prose["summary"] == "wrapped"
    bad = parse_qwen_json("not json at all")
    assert bad["_parsed"] is False and "not json" in bad["summary"]


def test_normalise_understanding_coerces_roles_boxes_and_counts():
    raw = {
        "building_type": "Single-storey shelter",
        "storeys": "2",
        "summary": "Two rooms with a north entrance.",
        "rooms": [
            {"name": "Master Bedroom", "role": "other", "approx_bbox_norm": [10, 20, 300, 200], "evidence": "bed symbol"},
            "Kitchen",
            {"name": "Utility", "bbox": [0.6, 0.1, 0.9, 0.5]},
            {"name": "", "role": "unknown-role"},
        ],
        "entrances": ["front door on the north wall", {"location": "Rear door", "facing": "South"}],
        "windows": {"count": "4", "locations": ["north wall", "east wall"], "facade_notes": "large north glazing"},
        "features": "courtyard",
        "text_found": ["3.6 m", "LIVING"],
        "orientation_notes": "north arrow points up",
        "uncertainties": ["stair not visible"],
        "confidence": 1.4,
    }
    out = normalise_understanding({**raw, "_parsed": True})
    assert out["storeys"] == 2
    assert out["confidence"] == 1.0
    assert out["parsed"] is True
    rooms = out["rooms"]
    assert len(rooms) == 4
    # role "other" should be inferred from the room name, and pixel boxes normalised
    assert rooms[0]["role"] == "bedroom"
    assert max(rooms[0]["approx_bbox_norm"]) <= 1.0
    assert rooms[1]["role"] == "kitchen"  # from string room name
    assert rooms[2]["role"] == "store"    # "Utility" aliases to store
    assert rooms[3]["role"] == "other"
    assert out["windows"]["count"] == 4
    assert out["entrances"][1] == {"location": "Rear door", "facing": "south"}
    assert out["features"] == ["courtyard"]
    assert out["orientation_notes"] == "north arrow points up"


def test_build_cv_understanding_fallback_reports_calibration_state():
    rooms = [
        {"name": "Living Room", "role": "living", "area_m2": 9.5, "x_norm": 0.0, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
        {"name": "Kitchen", "role": "kitchen", "area_m2": 4.2, "x_norm": 0.5, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
    ]
    cal = build_cv_understanding({"has_dimensions": True, "length_m": 5.0, "width_m": 3.0, "rooms": rooms})
    assert "5.00 m x 3.00 m" in cal["summary"]
    assert len(cal["rooms"]) == 2
    assert cal["rooms"][0]["approx_bbox_norm"] == [0.0, 0.0, 0.5, 1.0]
    assert cal["confidence"] == 0.35
    uncal = build_cv_understanding({"has_dimensions": False, "rooms": []})
    assert "uncalibrated" in uncal["summary"]
    est = build_cv_understanding({
        "has_dimensions": True, "length_m": 4.59, "width_m": 3.49, "rooms": [],
        "dimension_source": "auto_estimate", "needs_review": True,
    })
    assert "auto-estimated" in est["summary"] and "needs verification" in est["summary"]


# ---------------------------------------------------------------------------
# VLM <-> OpenCV room hint matching
# ---------------------------------------------------------------------------

def test_attach_vlm_room_hints_maps_image_bbox_to_envelope_frame():
    cv_ctx = {
        "outer_box": {"x": 100.0, "y": 50.0, "width": 400.0, "height": 300.0},
        "image_width": 600,
        "image_height": 400,
    }
    rooms = [
        {"id": "room_1", "x_norm": 0.0, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 0.5},
        {"id": "room_2", "x_norm": 0.5, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 1.0},
    ]
    # Qwen boxes are relative to the whole 600x400 image, not the envelope.
    understanding = {
        "rooms": [
            {"name": "Kitchen", "role": "kitchen", "approx_bbox_norm": [100 / 600, 50 / 400, 300 / 600, 200 / 400]},
            {"name": "Living Room", "role": "living", "approx_bbox_norm": [300 / 600, 50 / 400, 500 / 600, 350 / 400]},
        ]
    }
    out = attach_vlm_room_hints(rooms, understanding, cv_ctx)
    assert out[0]["vlm_role_hint"] == "kitchen"
    assert out[0]["vlm_name_hint"] == "Kitchen"
    assert out[0]["vlm_iou"] >= 0.95
    assert out[1]["vlm_role_hint"] == "living"
    assert out[1]["vlm_iou"] >= 0.95


def test_attach_vlm_room_hints_ignores_boxes_outside_envelope():
    cv_ctx = {
        "outer_box": {"x": 100.0, "y": 50.0, "width": 400.0, "height": 300.0},
        "image_width": 600,
        "image_height": 400,
    }
    rooms = [{"id": "room_1", "x_norm": 0.0, "y_norm": 0.0, "w_norm": 1.0, "h_norm": 1.0}]
    # Box sits entirely in the white margin outside the building envelope.
    understanding = {"rooms": [{"name": "Bedroom", "role": "bedroom", "approx_bbox_norm": [0.0, 0.0, 0.1, 0.1]}]}
    out = attach_vlm_room_hints(rooms, understanding, cv_ctx)
    assert "vlm_role_hint" not in out[0]


# ---------------------------------------------------------------------------
# Orchestration / fallbacks
# ---------------------------------------------------------------------------

def test_run_floorplan_ai_degrades_cleanly_when_models_unavailable(monkeypatch):
    cv_analysis = {"has_dimensions": False, "length_m": None, "width_m": None, "rooms": []}
    monkeypatch.setattr(
        floorplan_ai, "run_yolo26",
        lambda img, conf=None: {"available": False, "model": "YOLO26", "detections": [], "counts": {}, "error": "torch not installed"},
    )
    monkeypatch.setattr(
        floorplan_ai.QWEN_VL_SERVICE, "understand",
        lambda img, context=None, mode=None: _fake_qwen(available=False, status="unavailable", error="transformers not installed"),
    )
    out = run_floorplan_ai(_synthetic_plan_bgr(), cv_analysis)
    assert out["enabled"] is True
    assert out["understanding_source"] == "cv_fallback"
    assert out["qwen_vl"]["available"] is False
    assert out["yolo26"]["available"] is False
    assert out["understanding"]["source"] == "cv_fallback"
    assert any("Qwen2.5-VL unavailable" in u for u in out["understanding"]["uncertainties"])


def test_run_floorplan_ai_uses_qwen_understanding_and_meta(monkeypatch):
    monkeypatch.setattr(
        floorplan_ai, "run_yolo26",
        lambda img, conf=None: {
            "available": True, "model": "YOLO26", "domain_trained": True, "detections": [], "counts": {"wall": 2},
            "elapsed_ms": 5, "error": None,
        },
    )
    understanding = normalise_understanding({
        "_parsed": True,
        "building_type": "Single-storey residence",
        "summary": "Living room on the north with a kitchen annex.",
        "rooms": [{"name": "Living Room", "role": "living", "approx_bbox_norm": [0.2, 0.2, 0.8, 0.8]}],
        "confidence": 0.82,
    })
    monkeypatch.setattr(
        floorplan_ai.QWEN_VL_SERVICE, "understand",
        lambda img, context=None, mode=None: _fake_qwen(available=True, understanding=understanding),
    )
    out = run_floorplan_ai(_synthetic_plan_bgr(), {"has_dimensions": True, "length_m": 5.0, "width_m": 4.0, "rooms": []})
    assert out["understanding_source"] == "qwen2.5-vl"
    assert out["understanding"]["source"] == "qwen2.5-vl"
    assert out["understanding"]["_meta"]["source"] == "qwen2.5-vl"
    assert out["understanding"]["building_type"] == "Single-storey residence"
    assert out["yolo26"]["counts"] == {"wall": 2}


def test_run_floorplan_ai_mode_off_skips_all_models(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("models must not run when mode=off")

    monkeypatch.setattr(floorplan_ai, "run_yolo26", _boom)
    monkeypatch.setattr(floorplan_ai.QWEN_VL_SERVICE, "understand", _boom)
    out = run_floorplan_ai(_synthetic_plan_bgr(), {}, ai_mode="off")
    assert out["enabled"] is False
    assert out["understanding"] is None
    assert out["elapsed_ms"] == 0


def test_persistable_ai_bundle_trims_detections_and_raw_text():
    dets = [{"class_name": "door", "confidence": i / 100.0, "bbox_px": [0, 0, 10, 10]} for i in range(100)]
    bundle = {
        "enabled": True,
        "mode": "auto",
        "yolo26": {"available": True, "detections": dets, "counts": {"door": 100}},
        "qwen_vl": {"available": True, "raw_text": "x" * 9000},
        "understanding": {"summary": "ok"},
        "understanding_source": "qwen2.5-vl",
        "elapsed_ms": 42,
    }
    trimmed = persistable_ai_bundle(bundle)
    assert len(trimmed["yolo26"]["detections"]) == 60
    assert trimmed["yolo26"]["detections_truncated"] is True
    assert trimmed["yolo26"]["detections"][0]["confidence"] == pytest.approx(0.99)
    assert len(trimmed["qwen_vl"]["raw_text"]) == 2500
    assert trimmed["understanding"] == {"summary": "ok"}
    assert persistable_ai_bundle(None) is None


def test_draw_ai_preview_draws_boxes_and_labels():
    img = _synthetic_plan_bgr()
    ai_bundle = {
        "yolo26": {
            "available": True,
            "detections": [{"class_name": "wall", "confidence": 0.9, "bbox_px": [110, 60, 490, 80]}],
        },
        "understanding": {
            "rooms": [{"name": "Bedroom", "role": "bedroom", "approx_bbox_norm": [0.2, 0.15, 0.5, 0.45]}],
        },
    }
    preview = draw_ai_preview(img, ai_bundle)
    assert preview.shape == img.shape
    assert not np.array_equal(preview, img)


# ---------------------------------------------------------------------------
# Floor plan service + API integration
# ---------------------------------------------------------------------------

def test_analyze_floorplan_image_with_ai_layer(monkeypatch):
    understanding = normalise_understanding({
        "_parsed": True,
        "building_type": "Two-room shelter",
        "summary": "Simple two-room plan with a large living room.",
        "rooms": [{"name": "Living Room", "role": "living", "approx_bbox_norm": [100 / 600, 50 / 400, 500 / 600, 350 / 400]}],
        "confidence": 0.7,
    })
    captured = {}

    def fake_run(img_bgr, cv_analysis, ai_mode=None):
        captured["ai_mode"] = ai_mode
        captured["cv_analysis"] = cv_analysis
        return {
            "enabled": True,
            "mode": ai_mode or "auto",
            "yolo26": {"available": False, "detections": [], "counts": {}, "error": None},
            "qwen_vl": _fake_qwen(available=True, understanding=understanding),
            "understanding": understanding,
            "understanding_source": "qwen2.5-vl",
            "elapsed_ms": 10,
        }

    monkeypatch.setattr(floorplan_ai, "run_floorplan_ai", fake_run)
    png = _png_bytes(_synthetic_plan_bgr())
    out = analyze_floorplan_image(png, "plan.png", reference_length_m=6.0, include_ai=True, ai_mode="qwen")
    assert captured["ai_mode"] == "qwen"
    assert captured["cv_analysis"]["image_width"] == 600
    assert captured["cv_analysis"]["outer_box"]["x"] == pytest.approx(100, abs=12)
    assert out["ai"]["understanding_source"] == "qwen2.5-vl"
    assert out["ai"]["understanding"]["building_type"] == "Two-room shelter"
    assert out["layout"]["ai"]["understanding"]["building_type"] == "Two-room shelter"
    assert out["ai_preview_image"].startswith("data:image/png;base64,")
    base64.b64decode(out["ai_preview_image"].split(",", 1)[1])
    assert out["rooms"], "expected detected rooms"
    assert any(r.get("vlm_role_hint") == "living" for r in out["rooms"])
    # deterministic dimensions are untouched by the AI layer
    assert out["length_m"] == pytest.approx(6.0)
    assert out["has_dimensions"] is True

    # AI layer is optional and off by default for direct service callers
    out_plain = analyze_floorplan_image(png, "plan.png", reference_length_m=6.0)
    assert out_plain["ai"] is None
    assert out_plain["ai_preview_image"] is None


# ---------------------------------------------------------------------------
# llama.cpp GGUF backend helpers
# ---------------------------------------------------------------------------

def test_extract_llamacpp_text_finds_json_in_noisy_output():
    from backend.floorplan_ai import _extract_json_object, _extract_llamacpp_text

    noisy = (
        "llama_model_loader: loaded meta data with 33 key-value pairs\n"
        "print_info: file type = Q4_K - Medium\n"
        '{"summary": "Small north-facing room", "rooms": [{"name": "Kitchen", "role": "kitchen"}], "windows": {"count": 1}}\n'
        "[end of text]\n"
    )
    text = _extract_llamacpp_text(noisy, "")
    obj = _extract_json_object(text)
    assert obj is not None
    assert obj["summary"] == "Small north-facing room"
    assert parse_qwen_json(text)["_parsed"] is True


def test_qwen_backend_selection_prefers_llamacpp_when_ready(monkeypatch):
    from backend.floorplan_ai import QwenVLService

    monkeypatch.delenv("AASHRAY_QWEN_VL_BASE_URL", raising=False)
    monkeypatch.delenv("AASHRAY_QWEN_VL_BACKEND", raising=False)
    monkeypatch.setattr(QwenVLService, "_llamacpp_status", staticmethod(lambda cfg: {
        "ready": True, "binary": "llama-mtmd-cli.exe", "model": "q4.gguf", "mmproj": "mm.gguf", "missing": [],
    }))
    cfg = QwenVLService.config()
    assert QwenVLService._selected_backend(cfg) == "llamacpp_gguf"
    st = QwenVLService().status()
    assert st["provider"] == "llamacpp_gguf" and st["available"] is True
    assert st["model"].endswith(".gguf")

    monkeypatch.setenv("AASHRAY_QWEN_VL_BASE_URL", "http://localhost:11434/v1")
    assert QwenVLService._selected_backend(QwenVLService.config()) == "openai_compatible"
    monkeypatch.setenv("AASHRAY_QWEN_VL_BACKEND", "transformers")
    assert QwenVLService._selected_backend(QwenVLService.config()) == "transformers_local"


def test_ai_status_endpoint():
    with TestClient(app) as client:
        r = client.get("/api/floorplan/ai/status")
        assert r.status_code == 200, r.text
        body = r.json()
        assert "yolo26" in body and "qwen_vl" in body
        assert isinstance(body["ready"], bool)
        assert "setup_hint" in body
        assert "domain_trained" in body["yolo26"]
        assert "state" in body["qwen_vl"]


def test_analyze_endpoint_persists_ai_bundle(monkeypatch):
    understanding = normalise_understanding({
        "_parsed": True,
        "building_type": "Studio shelter",
        "summary": "Compact studio with north entrance.",
        "rooms": [{"name": "Living Room", "role": "living", "approx_bbox_norm": [100 / 600, 50 / 400, 500 / 600, 350 / 400]}],
        "uncertainties": ["dimensions not labelled"],
    })

    def fake_run(img_bgr, cv_analysis, ai_mode=None):
        return {
            "enabled": True,
            "mode": ai_mode or "auto",
            "yolo26": {"available": True, "model": "YOLO26", "domain_trained": False, "detections": [], "counts": {}, "error": None},
            "qwen_vl": _fake_qwen(available=True, understanding=understanding),
            "understanding": understanding,
            "understanding_source": "qwen2.5-vl",
            "elapsed_ms": 15,
        }

    monkeypatch.setattr(floorplan_ai, "run_floorplan_ai", fake_run)
    png = _png_bytes(_synthetic_plan_bgr())
    with TestClient(app) as client:
        r = client.post(
            "/api/floorplan/analyze",
            files={"file": ("ai_plan.png", png, "image/png")},
            data={"reference_length_m": "6.0", "ai_mode": "auto"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["floorplan_id"]
        assert body["ai"]["understanding_source"] == "qwen2.5-vl"
        assert body["ai"]["understanding"]["building_type"] == "Studio shelter"
        assert body["ai_preview_image"].startswith("data:image/png;base64,")
        assert body["layout"]["ai"]["understanding"]["summary"].startswith("Compact studio")

        fp_id = body["floorplan_id"]
        g = client.get(f"/api/floorplans/{fp_id}")
        assert g.status_code == 200, g.text
        saved = g.json()
        assert saved["ai"]["understanding"]["building_type"] == "Studio shelter"
        assert saved["understanding"]["building_type"] == "Studio shelter"
        assert saved["layout"]["ai"]["understanding_source"] == "qwen2.5-vl"

        # AI can be disabled per request; the deterministic CV engine still works
        r_off = client.post(
            "/api/floorplan/analyze",
            files={"file": ("no_ai_plan.png", png, "image/png")},
            data={"reference_length_m": "6.0", "enable_ai": "false"},
        )
        assert r_off.status_code == 200, r_off.text
        off_body = r_off.json()
        assert off_body["ai"] is None
        assert off_body["ai_preview_image"] is None
        assert off_body["length_m"] == pytest.approx(6.0)

        # invalid ai_mode rejected clearly
        r_bad = client.post(
            "/api/floorplan/analyze",
            files={"file": ("bad_mode.png", png, "image/png")},
            data={"ai_mode": "turbo"},
        )
        assert r_bad.status_code == 400
        assert "ai_mode" in r_bad.json()["detail"]


def test_analyze_endpoint_auto_estimate_reference_side_and_out_of_range_override():
    png = _png_bytes(_synthetic_plan_bgr())
    with TestClient(app) as client:
        # 1. No reference / scale / printed labels -> labelled 16 m2 auto-estimate,
        # flagged needs_review, with rooms carrying metric coordinates.
        r = client.post(
            "/api/floorplan/analyze",
            files={"file": ("uncalibrated.png", png, "image/png")},
            data={"ai_mode": "off"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["has_dimensions"] is True
        assert body["dimension_source"] == "auto_estimate"
        assert body["needs_review"] is True
        assert body["confidence"] == pytest.approx(0.35)
        assert body["length_m"] * body["width_m"] == pytest.approx(16.0, abs=0.2)
        assert body["auto_estimate"]["prior_area_m2"] == 16.0
        assert body["auto_estimate"]["needs_review"] is True
        assert body["scale_ratio_supported"] is False
        # Envelope span includes the outer wall thickness (~417 x 317 px).
        assert body["horizontal_px"] == pytest.approx(417, abs=12)
        assert body["vertical_px"] == pytest.approx(317, abs=12)
        assert body["rooms"] and all("x_m" in room and room.get("w_m") for room in body["rooms"])
        assert "A 2D floor-plan image alone cannot reveal real-world meters" in body["message"]
        assert "auto-estimated" in body["message"].lower()
        assert "needs review" in body["message"].lower()
        assert body["layout"]["calibration_status"] == "auto_estimate"

        # Reviewer can save metric rooms from the estimate; the layout keeps the
        # auto_estimate provenance and marks review complete only after saving.
        fp_id = body["floorplan_id"]
        rooms_payload = [
            {"id": "room_1", "role": "living", "name": "Living", "x_norm": 0.0, "y_norm": 0.0, "w_norm": 1.0, "h_norm": 1.0}
        ]
        r_save_est = client.post(f"/api/floorplan/{fp_id}/rooms", json={"rooms": rooms_payload})
        assert r_save_est.status_code == 200, r_save_est.text
        saved_est = r_save_est.json()["rooms"]
        assert saved_est[0]["w_m"] == pytest.approx(body["length_m"])
        assert saved_est[0]["h_m"] == pytest.approx(body["width_m"])

        # 2. Explicit reference on the depth (top-bottom) side -> width_m = 6.0, length derived.
        r_depth = client.post(
            "/api/floorplan/analyze",
            files={"file": ("depth_ref.png", png, "image/png")},
            data={"ai_mode": "off", "reference_length_m": "6.0", "reference_side": "depth"},
        )
        assert r_depth.status_code == 200, r_depth.text
        depth_body = r_depth.json()
        assert depth_body["has_dimensions"] is True
        assert depth_body["dimension_source"] == "reference"
        assert depth_body["needs_review"] is False
        assert depth_body["width_m"] == pytest.approx(6.0)
        assert depth_body["length_m"] == pytest.approx(8.0, abs=0.15)
        assert "depth" in depth_body["message"].lower()

        r_front = client.post(
            "/api/floorplan/analyze",
            files={"file": ("front_ref.png", png, "image/png")},
            data={"ai_mode": "off", "reference_length_m": "8.0", "reference_side": "frontage"},
        )
        assert r_front.status_code == 200, r_front.text
        front_body = r_front.json()
        assert front_body["length_m"] == pytest.approx(8.0)
        assert front_body["width_m"] == pytest.approx(6.0, abs=0.15)

        # Once calibrated, reviewed rooms save with metric coordinates.
        r_save = client.post(
            f"/api/floorplan/{front_body['floorplan_id']}/rooms",
            json={"rooms": rooms_payload, "length_m": 8.0, "width_m": 6.0},
        )
        assert r_save.status_code == 200, r_save.text
        saved_rooms = r_save.json()["rooms"]
        assert saved_rooms[0]["w_m"] == pytest.approx(8.0) and saved_rooms[0]["h_m"] == pytest.approx(6.0)

        # 3. Invalid reference_side is rejected with a clear 400.
        r_bad = client.post(
            "/api/floorplan/analyze",
            files={"file": ("bad_side.png", png, "image/png")},
            data={"ai_mode": "off", "reference_length_m": "6.0", "reference_side": "diagonal"},
        )
        assert r_bad.status_code == 400
        assert "reference_side" in r_bad.json()["detail"]

        # 4. Out-of-range manual override is rejected with a clear 400 (never
        # silently clamped) and the existing calibration record stays unchanged.
        for bad_ref in ("0.5", "31", "0", "-4.0"):
            r_range = client.post(
                "/api/floorplan/analyze",
                files={"file": ("bad_range.png", png, "image/png")},
                data={"ai_mode": "off", "reference_length_m": bad_ref, "reference_side": "frontage"},
            )
            assert r_range.status_code == 400, r_range.text
            detail = r_range.json()["detail"]
            assert "1.5 m" in detail and "30 m" in detail
            assert "kept unchanged" in detail

        r_existing = client.get(f"/api/floorplans/{front_body['floorplan_id']}")
        assert r_existing.status_code == 200, r_existing.text
        existing = r_existing.json()
        assert existing["calibrated_length_m"] == pytest.approx(8.0)
        assert existing["calibrated_width_m"] == pytest.approx(6.0, abs=0.15)
