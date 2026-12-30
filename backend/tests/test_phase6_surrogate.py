"""Phase 6 tests: XGBoost surrogate contract, candidate ranking, and hybrid optimizer wiring.

Elmer is stubbed in the optimizer unit test (replaying a captured real Elmer
result) so the suite stays fast; the real training dataset / model checks
inspect the artefacts produced by ``train_surrogate_xgboost.py`` when present.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import crud
from backend.analysis_service import FullAnalysisService
from backend.database import SessionLocal, init_db
from backend.layout_service import build_layout_plan
from backend.material_service import get_verified_materials_catalog
from backend.models import ShelterDesign
from backend.optimization_service import (
    HybridOptimizationService,
    all_palette_specs,
    generate_candidates,
    rank_predictions,
)
from backend.seed_data import seed_database
from backend.surrogate_features import (
    FEATURE_NAMES,
    TARGET_NAMES,
    comfortable_percent_from_hourly,
    extract_design_features,
    extract_targets,
    feature_row,
)
from backend.surrogate_service import (
    DEFAULT_MODEL_DIR,
    SurrogateModel,
    SurrogatePredictionError,
    SurrogateUnavailableError,
    load_surrogate_model,
    surrogate_status,
)
from backend.thermal_simulation.simulation_models import ThermalSimulationResult
from backend.weather_service import get_verified_reference_climates

FIXTURE = Path(__file__).parent / "fixtures" / "ladakh_analysis_bundle.json"
RUN_DIR = Path(__file__).resolve().parents[1] / "training" / "runs" / "surrogate_xgboost"
DATASET_PATH = RUN_DIR / "elmer_dataset.json"


def _climate(cid: str) -> dict:
    return copy.deepcopy(next(c for c in get_verified_reference_climates() if c["id"] == cid))


def _temperate_climate() -> dict:
    c = _climate("ladakh")
    c["id"] = "temperate_test"
    c["name"] = "Temperate Test Station"
    c["latitude"] = 28.6
    c["longitude"] = 77.2
    c["hourly_outdoor_temp"] = [16.6] * 15 + [29.3] * 9
    return c


def _design(**overrides) -> ShelterDesign:
    base = dict(
        id="phase6_test_shelter",
        name="Phase 6 Test Shelter",
        location_id="ladakh",
        shelter_type="Community Shelter",
        length_m=6.0,
        width_m=4.8,
        height_m=2.8,
        orientation_deg=180.0,
        wall_material_id="red_brick",
        roof_material_id="rcc_concrete",
        insulation_id="none",
        glazing_id="single_clear",
        window_count=2,
        window_width_m=1.2,
        window_height_m=1.0,
    )
    base.update(overrides)
    return ShelterDesign(**base)


@pytest.fixture(scope="module", autouse=True)
def _db_ready():
    init_db()
    seed_database()


# ---------------------------------------------------------------------------
# Feature / target contract
# ---------------------------------------------------------------------------

def test_feature_contract_is_frozen_and_matches_extractor():
    mats = get_verified_materials_catalog()
    d = _design()
    feats = extract_design_features(d, _climate("ladakh"), mats)
    assert list(feats.keys()) == FEATURE_NAMES
    row = feature_row(d, _climate("ladakh"), mats)
    assert len(row) == len(FEATURE_NAMES) == 79
    assert all(isinstance(v, float) for v in row)
    assert all(v == v for v in row)  # no NaN

    # Orientation / glazing / wall changes must show up in the feature vector.
    hot = extract_design_features(_design(orientation_deg=0.0, glazing_id="double_low_e", wall_material_id="adobe_mud"), _climate("ladakh"), mats)
    assert feats["orientation_deg"] == 180.0
    assert hot["orientation_deg"] == 0.0
    assert hot["glazing_u_w_m2k"] != feats["glazing_u_w_m2k"]
    assert hot["wall_u_w_m2k"] != feats["wall_u_w_m2k"]
    assert list(hot.keys()) == FEATURE_NAMES


def test_comfortable_percent_and_target_extraction():
    assert comfortable_percent_from_hourly([]) == 0.0
    hourly = [{"indoor_temp_c": 17.9}, {"indoor_temp_c": 18.0}, {"indoor_temp_c": 27.0}, {"indoor_temp_c": 27.1}]
    assert comfortable_percent_from_hourly(hourly) == 50.0

    bundle = json.loads(FIXTURE.read_text(encoding="utf-8"))
    elmer = bundle["baseline"]["elmer_result"]
    targets = extract_targets(elmer)
    assert list(targets.keys()) == TARGET_NAMES
    assert targets["min_indoor_temp_c"] == pytest.approx(elmer["min_indoor_temp_c"], abs=0.01)
    assert targets["max_indoor_temp_c"] == pytest.approx(elmer["max_indoor_temp_c"], abs=0.01)
    assert targets["mean_indoor_temp_c"] == pytest.approx(elmer["mean_indoor_temp_c"], abs=0.01)
    assert targets["total_heat_loss_kwh"] == pytest.approx(elmer["total_heat_loss_kwh"], abs=0.01)
    assert targets["thermal_damping_ratio"] == pytest.approx(elmer["thermal_damping_ratio"], abs=0.001)
    assert 0.0 <= targets["comfortable_percent"] <= 100.0

    bad = dict(elmer, status="failed")
    with pytest.raises(ValueError):
        extract_targets(bad)


# ---------------------------------------------------------------------------
# Candidate generation + ranking
# ---------------------------------------------------------------------------

def test_candidate_pool_is_valid_deduplicated_and_keeps_envelope_fixed():
    mats = get_verified_materials_catalog()
    for climate in (_climate("ladakh"), _climate("jaisalmer"), _temperate_climate()):
        d = _design(location_id=climate["id"])
        plan = build_layout_plan(d, climate, mats)
        cands = generate_candidates(d, plan, mats)
        assert len(cands) >= 10
        assert cands[0]["candidate_id"] == "cand_baseline"
        assert cands[0]["kind"] == "baseline"
        assert cands[0]["design"].model_dump(mode="json") == d.model_dump(mode="json")

        signatures = set()
        allowed_orientations = {
            round(float(d.orientation_deg) % 360.0, 2),
            round(float(plan["sun_analysis"]["recommended_orientation_deg"]) % 360.0, 2),
            0.0, 90.0, 180.0, 270.0,
        }
        for c in cands:
            cand_design = c["design"]
            # Footprint, window geometry and envelope id stay fixed across every candidate.
            assert cand_design.length_m == d.length_m
            assert cand_design.width_m == d.width_m
            assert cand_design.height_m == d.height_m
            assert cand_design.window_count == d.window_count
            assert cand_design.window_width_m == d.window_width_m
            assert cand_design.window_height_m == d.window_height_m
            assert cand_design.location_id == d.location_id
            assert round(float(cand_design.orientation_deg), 2) in allowed_orientations
            sig = (
                cand_design.wall_material_id,
                cand_design.roof_material_id,
                cand_design.insulation_id,
                cand_design.glazing_id,
                round(float(cand_design.orientation_deg), 2),
                cand_design.advanced_settings.solar_absorptance_override,
                cand_design.advanced_settings.infiltration_rate_ach,
            )
            assert sig not in signatures, f"duplicate candidate in pool: {sig}"
            signatures.add(sig)
            for key in ("wall_material_id", "roof_material_id", "insulation_id", "glazing_id"):
                assert isinstance(getattr(cand_design, key), str) and getattr(cand_design, key)
            assert c["title"] and c["palette_id"] and isinstance(c["changes"], list)

        kinds = {c["kind"] for c in cands}
        assert {"baseline", "recommended", "alternative"} <= kinds


def test_ranking_prefers_warmer_comfortable_envelope_in_cold_climate():
    preds = [
        # baseline: cold and leaky
        {"min_indoor_temp_c": 1.0, "max_indoor_temp_c": 6.0, "mean_indoor_temp_c": 3.0,
         "total_heat_loss_kwh": 60.0, "thermal_damping_ratio": 0.45, "comfortable_percent": 0.0},
        # warm, comfortable, efficient
        {"min_indoor_temp_c": 17.0, "max_indoor_temp_c": 23.0, "mean_indoor_temp_c": 20.0,
         "total_heat_loss_kwh": 22.0, "thermal_damping_ratio": 0.70, "comfortable_percent": 92.0},
        # middling
        {"min_indoor_temp_c": 10.0, "max_indoor_temp_c": 17.0, "mean_indoor_temp_c": 13.0,
         "total_heat_loss_kwh": 35.0, "thermal_damping_ratio": 0.58, "comfortable_percent": 25.0},
    ]
    order, scores, breakdowns = rank_predictions(preds, "cold")
    assert order[0] == 1 and order[-1] == 0
    assert scores[1] > scores[2] > scores[0]
    assert len(breakdowns) == 3
    assert all(0.0 <= s <= 1.0001 for s in scores)
    # deterministic tie-break by index when all predictions are identical
    tied = [dict(preds[0]) for _ in preds]
    order2, _, _ = rank_predictions(tied, "cold")
    assert order2 == [0, 1, 2]


def test_ranking_hot_climate_penalises_overheating():
    preds = [
        {"min_indoor_temp_c": 33.0, "max_indoor_temp_c": 45.0, "mean_indoor_temp_c": 39.0,
         "total_heat_loss_kwh": 20.0, "thermal_damping_ratio": 0.40, "comfortable_percent": 0.0},
        {"min_indoor_temp_c": 27.0, "max_indoor_temp_c": 33.0, "mean_indoor_temp_c": 30.0,
         "total_heat_loss_kwh": 18.0, "thermal_damping_ratio": 0.70, "comfortable_percent": 35.0},
    ]
    order, scores, _ = rank_predictions(preds, "hot")
    assert order[0] == 1
    assert scores[1] > scores[0]


# ---------------------------------------------------------------------------
# Surrogate runtime
# ---------------------------------------------------------------------------

def test_surrogate_unavailable_errors_are_clean(tmp_path):
    status = surrogate_status(tmp_path)
    assert status["available"] is False
    assert "reason" in status
    with pytest.raises(SurrogateUnavailableError) as exc:
        load_surrogate_model(tmp_path, use_cache=False)
    assert exc.value.code == "SURROGATE_UNAVAILABLE"


def test_surrogate_feature_order_mismatch_is_rejected(tmp_path):
    (tmp_path / "metadata.json").write_text(
        json.dumps({"feature_names": list(reversed(FEATURE_NAMES)), "target_names": TARGET_NAMES}),
        encoding="utf-8",
    )
    with pytest.raises(SurrogatePredictionError):
        SurrogateModel.load(tmp_path)


def test_trained_surrogate_artefacts_and_dataset_contract():
    if not (DEFAULT_MODEL_DIR / "metadata.json").exists():
        pytest.skip("Surrogate not trained yet; run train_surrogate_xgboost.py --generate")
    status = surrogate_status(DEFAULT_MODEL_DIR)
    assert status["available"] is True, status.get("reason")
    assert status["label_source"] == "real_elmer_transient_runs"
    assert status["n_samples"] >= 12
    assert status["xgboost_installed"] is True
    model = load_surrogate_model(DEFAULT_MODEL_DIR, use_cache=False)
    d = _design()
    pred = model.predict(extract_design_features(d, _climate("ladakh"), get_verified_materials_catalog()))
    assert set(pred.keys()) == set(TARGET_NAMES)
    assert all(isinstance(v, float) and v == v for v in pred.values())
    assert -80.0 <= pred["min_indoor_temp_c"] <= 90.0
    assert 0.0 <= pred["comfortable_percent"] <= 100.0
    assert 0.0 <= pred["thermal_damping_ratio"] <= 0.95
    assert pred["max_indoor_temp_c"] >= pred["min_indoor_temp_c"] - 1e-6

    if DATASET_PATH.exists():
        data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        assert data["label_source"].startswith("Real Elmer FEM transient simulations")
        assert len(data["samples"]) == status["n_samples"]
        for s in data["samples"][:5]:
            assert list(s["features"].keys()) == FEATURE_NAMES
            assert set(s["targets"].keys()) == set(TARGET_NAMES)
            assert s["simulation"]["status"] == "completed"
            assert "Elmer" in s["simulation"]["engine"]
            assert s["simulation"]["solver_version"]
            assert s["simulation"]["hourly_points"] == 24


# ---------------------------------------------------------------------------
# Hybrid optimizer orchestration (stubbed Elmer, real candidate/ranking code)
# ---------------------------------------------------------------------------

class _FakeSurrogate:
    metadata = {
        "model_name": "fake test surrogate",
        "model_version": "test-v1",
        "trained_at": "2026-01-01 00:00:00 UTC",
        "n_samples": 999,
        "xgboost_version": "test",
        "metrics": {"cv_overall": {"mean_r2": 0.99}},
    }

    def predict_rows(self, rows):
        out = []
        for row in rows:
            # deterministic monotone-ish pseudo predictions derived from real features
            ua = row[FEATURE_NAMES.index("total_envelope_ua_w_k")]
            alpha = row[FEATURE_NAMES.index("alpha_wall_area_m2")]
            ex = row[FEATURE_NAMES.index("front_solar_exposure")]
            comfort = max(0.0, min(100.0, 100.0 - ua * 0.4 + ex * 0.3))
            mean = 5.0 + ex * 0.8 - ua * 0.02 + alpha * 0.05
            out.append({
                "min_indoor_temp_c": round(mean - 4.0, 4),
                "max_indoor_temp_c": round(mean + 5.0, 4),
                "mean_indoor_temp_c": round(mean, 4),
                "total_heat_loss_kwh": round(ua * 0.35 + 10.0, 4),
                "thermal_damping_ratio": round(0.55 + alpha * 0.001, 4),
                "comfortable_percent": round(comfort, 2),
            })
        return out


class _FakeThermal:
    def __init__(self, elmer_result: ThermalSimulationResult):
        self.elmer_result = elmer_result
        self.requests = []

    def execute_simulation(self, req):
        self.requests.append(req)
        return self.elmer_result


def test_hybrid_optimizer_orchestrates_screen_rank_verify_and_labels_estimates(monkeypatch):
    bundle = json.loads(FIXTURE.read_text(encoding="utf-8"))
    elmer_result = ThermalSimulationResult(**copy.deepcopy(bundle["baseline"]["elmer_result"]))
    fake_thermal = _FakeThermal(elmer_result)
    monkeypatch.setattr("backend.optimization_service.load_surrogate_model", lambda *a, **k: _FakeSurrogate())

    d = _design(location_id="ladakh")
    svc = HybridOptimizationService(thermal_service=fake_thermal)
    out = svc.optimize(d, climate_override=_climate("ladakh"), top_n=8, verify=True)

    assert out["screened_candidates"] >= 10
    assert out["shortlist_size"] == 8
    assert len(out["shortlist"]) == 8
    assert out["surrogate"]["is_estimate"] is True
    assert "never" in out["surrogate"]["disclaimer"].lower()
    assert out["baseline"] is not None and out["baseline"]["is_baseline"] is True
    assert out["shortlist"][0]["rank"] == 1
    assert out["shortlist"][0]["selected_for_elmer_verification"] is True
    assert all(not c["selected_for_elmer_verification"] for c in out["shortlist"][1:])
    assert "not a verified simulation" in out["shortlist"][0]["estimate_label"].lower()
    scores = [c["score"] for c in out["shortlist"]]
    assert scores == sorted(scores, reverse=True)
    assert out["selected_candidate_id"] == out["shortlist"][0]["candidate_id"]

    # The winner sent to Elmer is exactly the top-ranked candidate design.
    assert len(fake_thermal.requests) == 1
    winner_design = fake_thermal.requests[0].design
    assert winner_design.model_dump(mode="json") == out["shortlist"][0]["design"]
    assert fake_thermal.requests[0].simulation_type == "transient"
    assert winner_design.length_m == d.length_m and winner_design.width_m == d.width_m

    ver = out["verification"]
    assert ver is not None and ver["verified_by_elmer"] is True
    assert ver["engine"] == elmer_result.engine_used
    assert ver["metrics"]["min_indoor_temp_c"] == pytest.approx(elmer_result.min_indoor_temp_c, abs=0.01)
    assert ver["metrics"]["total_heat_loss_kwh"] == pytest.approx(elmer_result.total_heat_loss_kwh, abs=0.01)
    assert set(ver["surrogate_residuals"].keys()) == set(TARGET_NAMES)
    assert "screening residual only" in ver["surrogate_residual_note"].lower()
    assert out["objective"]["weights"] and abs(sum(out["objective"]["weights"].values()) - 1.0) < 1e-9

    # verify=False skips Elmer entirely.
    fake_thermal.requests.clear()
    out2 = svc.optimize(d, climate_override=_climate("ladakh"), top_n=5, verify=False)
    assert out2["verification"] is None
    assert fake_thermal.requests == []


def test_report_code_never_reads_surrogate_or_optimizer_output():
    backend = Path(__file__).resolve().parents[1]
    for name in ("report_pdf.py", "analysis_service.py"):
        src = (backend / name).read_text(encoding="utf-8")
        for forbidden in ("surrogate_service", "surrogate_features", "optimization_service", "xgboost"):
            assert forbidden not in src, f"{name} must not depend on Phase 6 surrogate ({forbidden})"


# ---------------------------------------------------------------------------
# API wiring
# ---------------------------------------------------------------------------

def test_optimize_status_endpoint_and_api_client_contract():
    client = TestClient(_get_app())
    res = client.get("/api/analysis/optimize/status")
    assert res.status_code == 200
    body = res.json()
    for key in ("available", "model_name", "xgboost_installed", "disclaimer", "report_policy", "target_names"):
        assert key in body
    assert "never" in body["report_policy"].lower()


def test_optimize_endpoint_returns_result_and_maps_unavailable(monkeypatch):
    from backend import main as backend_main

    app = _get_app()
    client = TestClient(app)

    captured = {}

    def fake_optimize(design, rooms, db, climate_override, top_n, verify):
        captured.update({"design": design, "rooms": rooms, "top_n": top_n, "verify": verify})
        return {"optimization_id": "opt_test", "shortlist": [], "selected_candidate_id": "cand_x", "verification": None}

    monkeypatch.setattr(backend_main.optimization_service, "optimize", fake_optimize)
    payload = {"design": _design().model_dump(mode="json"), "top_n": 5, "verify": True}
    res = client.post("/api/analysis/optimize", json=payload)
    assert res.status_code == 200, res.text
    assert res.json()["optimization_id"] == "opt_test"
    assert captured["design"].id == "phase6_test_shelter"
    assert captured["top_n"] == 5 and captured["verify"] is True

    def unavailable(*args, **kwargs):
        raise SurrogateUnavailableError("no trained surrogate artefacts")

    monkeypatch.setattr(backend_main.optimization_service, "optimize", unavailable)
    res2 = client.post("/api/analysis/optimize", json=payload)
    assert res2.status_code == 503
    assert res2.json()["detail"]["error_code"] == "SURROGATE_UNAVAILABLE"


def test_phase6_frontend_panel_is_wired_and_labels_estimates():
    import re

    frontend = Path(__file__).resolve().parents[2] / "frontend" / "src"
    results = (frontend / "components" / "results" / "ResultsPage.tsx").read_text(encoding="utf-8")
    panel_raw = (frontend / "components" / "results" / "HybridOptimizerPanel.tsx").read_text(encoding="utf-8")
    panel = re.sub(r"\s+", " ", panel_raw.lower())
    panel_without_tags = re.sub(r"<[^>]+>", " ", panel_raw).lower()
    panel_text = re.sub(r"\s+", " ", panel_without_tags)
    api = (frontend / "services" / "api.ts").read_text(encoding="utf-8")
    assert "HybridOptimizerPanel" in results
    assert "/analysis/optimize/status" in api
    assert "/analysis/optimize" in api
    assert "surrogate estimate" in panel
    assert "never written into the 6-page pdf report" in panel_text
    assert "Elmer verified" in panel_raw
    assert "screening only" in panel or "screening-only" in panel


def _get_app():
    from backend.main import app
    return app
