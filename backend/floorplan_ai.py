"""AI-assisted floor plan detection and building understanding.

Two optional vision models sit around the deterministic OpenCV dimension
engine (``floorplan_service.py``); they never replace it or invent dimensions:

* **YOLO26** (Ultralytics) detects architectural objects on the plan
  (wall / door / window / room / dimension / stair) using a floor-plan
  fine-tuned checkpoint when present (``backend/models/floorplan_yolo26.pt``),
  otherwise the generic ``yolo26n.pt`` COCO checkpoint is reported as
  ``domain_trained=False``.
* **Qwen2.5-VL** reads the plan like an architect and returns a structured
  JSON building understanding: building type, rooms with suggested
  roles/bboxes, entrances, windows, features, visible text, orientation notes
  and uncertainties.  Three interchangeable backends are supported:

  - ``llamacpp_gguf`` (auto-selected when present): local Qwen2.5-VL-3B
    Q4_K_M GGUF run through ``backend/models/llama.cpp/llama-mtmd-cli``
    (``backend/scripts/setup_qwen_gguf.ps1``).  Practical on a CPU-only PC
    with ~3 GB free RAM at inference time.
  - ``transformers_local``: ``Qwen/Qwen2.5-VL-3B-Instruct`` via Hugging Face
    Transformers (needs torch and ~7 GB+ RAM/GPU).
  - ``openai_compatible``: any OpenAI-compatible server (Ollama, vLLM, ...)
    via ``AASHRAY_QWEN_VL_BASE_URL``.

Every dependency is imported lazily.  If a model/package is missing, the
pipeline degrades cleanly to the other model plus a deterministic CV fallback
so the upload endpoint keeps working.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR / "models"
LLAMACPP_DIR = MODELS_DIR / "llama.cpp"
GGUF_DIR = MODELS_DIR / "qwen2.5-vl-3b"
DEFAULT_GGUF_MODEL = GGUF_DIR / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
DEFAULT_MMPROJ = GGUF_DIR / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"

YOLO_FLOORPLAN_CLASSES = ["wall", "door", "window", "room", "dimension", "stair"]
ROOM_ROLE_ALIASES = {
    "living": "living", "living room": "living", "lounge": "living", "hall": "living",
    "bedroom": "bedroom", "bed room": "bedroom", "master bedroom": "bedroom", "kids room": "bedroom",
    "kitchen": "kitchen", "kitchenette": "kitchen", "dining": "kitchen",
    "bathroom": "bathroom", "bath": "bathroom", "toilet": "bathroom", "wc": "bathroom", "washroom": "bathroom",
    "store": "store", "store room": "store", "storage": "store", "utility": "store",
    "garage": "store", "pantry": "store", "corridor": "store", "veranda": "store",
}

_YOLO_LOCK = threading.Lock()
_QWEN_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _clamp(value: Any, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return lo


def _role_from_text(text: Any) -> str:
    raw = str(text or "").strip().lower()
    if not raw:
        return "other"
    if raw in ROOM_ROLE_ALIASES:
        return ROOM_ROLE_ALIASES[raw]
    for key, role in ROOM_ROLE_ALIASES.items():
        if key in raw:
            return role
    return "other"


def _pkg_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def _find_llamacpp_binary(explicit: Optional[str] = None) -> Optional[str]:
    """Locates the llama.cpp multimodal CLI used by the GGUF Qwen2.5-VL backend."""
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(LLAMACPP_DIR / "llama-mtmd-cli.exe")
    candidates.append(LLAMACPP_DIR / "llama-mtmd-cli")
    if LLAMACPP_DIR.exists():
        candidates.extend(sorted(LLAMACPP_DIR.rglob("llama-mtmd-cli.exe")))
        candidates.extend(sorted(LLAMACPP_DIR.rglob("llama-mtmd-cli")))
    for candidate in candidates:
        try:
            if candidate.exists() and candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    for name in ("llama-mtmd-cli.exe", "llama-mtmd-cli"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Finds the most complete JSON object in noisy CLI output (logs + answer)."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    candidates: List[Tuple[int, Dict[str, Any]]] = []
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(text[start:])
            if isinstance(obj, dict):
                candidates.append((start, obj))
            idx = start + max(1, int(end))
        except Exception:
            idx = start + 1
    schema_keys = {
        "summary", "rooms", "building_type", "storeys", "windows",
        "entrances", "features", "text_found", "uncertainties",
    }
    good = [(pos, obj) for pos, obj in candidates if schema_keys & set(obj.keys())]
    if not good:
        return None
    good.sort(key=lambda item: (len(schema_keys & set(item[1].keys())), item[0]))
    return good[-1][1]


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _extract_llamacpp_text(stdout: str, stderr: str = "") -> str:
    """Returns the assistant answer from llama-mtmd-cli stdout (which may include logs)."""
    clean_out = _ANSI_RE.sub("", stdout or "")
    obj = _extract_json_object(clean_out)
    if obj is None:
        obj = _extract_json_object(_ANSI_RE.sub("", stderr or ""))
    if obj is not None:
        return json.dumps(obj, ensure_ascii=False)
    # No schema-like JSON yet: strip obvious log lines and let parse_qwen_json try.
    lines = [ln for ln in clean_out.splitlines() if not ln.startswith(("llama_", "load_", "print_info", "main:", "srv "))]
    return "\n".join(lines).strip()


def image_bgr_from_bytes(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def _image_to_data_uri(img_bgr: np.ndarray, max_side: int = 1280) -> str:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Unable to PNG-encode floor plan for Qwen2.5-VL.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# YOLO26 architectural object detection
# ---------------------------------------------------------------------------

class YOLO26FloorPlanService:
    """Lazy, thread-safe wrapper around Ultralytics YOLO26."""

    def __init__(self) -> None:
        self._model = None
        self._weights_path: Optional[str] = None
        self._error: Optional[str] = None

    def _candidate_weights(self) -> List[Tuple[str, bool]]:
        """Returns (path, is_floorplan_domain_checkpoint) in priority order."""
        candidates: List[Tuple[str, bool]] = []
        env_path = (os.getenv("AASHRAY_YOLO26_MODEL") or "").strip()
        if env_path:
            candidates.append((env_path, True))
        candidates.append((str(MODELS_DIR / "floorplan_yolo26.pt"), True))
        candidates.append((str(MODELS_DIR / "yolo26n.pt"), False))
        return candidates

    def status(self) -> Dict[str, Any]:
        installed = importlib.util.find_spec("ultralytics") is not None and importlib.util.find_spec("torch") is not None
        weights = None
        for path, is_domain in self._candidate_weights():
            if Path(path).exists():
                weights = {"path": path, "domain_trained": is_domain}
                break
        return {
            "available": bool(installed) or self._model is not None,
            "installed": bool(installed),
            "loaded": self._model is not None,
            "weights": weights or {
                "path": str(MODELS_DIR / "yolo26n.pt"),
                "domain_trained": False,
                "source": "ultralytics_download_on_first_use",
            },
            "floorplan_checkpoint": str(MODELS_DIR / "floorplan_yolo26.pt"),
            "domain_trained": False if not weights else weights["domain_trained"],
            "device": (os.getenv("AASHRAY_YOLO26_DEVICE") or "cpu").strip() or "cpu",
            "conf_threshold": float(os.getenv("AASHRAY_YOLO26_CONF", "0.25")),
            "ultralytics_version": _pkg_version("ultralytics"),
            "torch_version": _pkg_version("torch"),
            "error": self._error,
        }

    def _load(self):
        if self._model is not None:
            return self._model
        with _YOLO_LOCK:
            if self._model is not None:
                return self._model
            try:
                from ultralytics import YOLO
            except Exception as exc:  # pragma: no cover - depends on environment
                self._error = f"ultralytics/torch not installed: {exc}"
                raise RuntimeError(self._error) from exc
            last_exc: Optional[Exception] = None
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            for path, is_domain in self._candidate_weights():
                if not is_domain and not Path(path).exists():
                    # Generic YOLO26 checkpoint is downloaded by Ultralytics on first use.
                    try:
                        model = YOLO(path)
                    except Exception as exc:  # pragma: no cover - network dependent
                        last_exc = exc
                        continue
                elif Path(path).exists():
                    model = YOLO(path)
                else:
                    continue
                self._model = model
                self._weights_path = path
                self._error = None
                return model
            self._error = f"Unable to load YOLO26 weights: {last_exc}"
            raise RuntimeError(self._error)

    @property
    def domain_trained(self) -> bool:
        if not self._weights_path:
            return False
        return Path(self._weights_path).resolve() == (MODELS_DIR / "floorplan_yolo26.pt").resolve() or bool(
            os.getenv("AASHRAY_YOLO26_MODEL")
        )

    def detect(self, img_bgr: np.ndarray, conf: Optional[float] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        conf = float(conf if conf is not None else os.getenv("AASHRAY_YOLO26_CONF", "0.25"))
        device = (os.getenv("AASHRAY_YOLO26_DEVICE") or "cpu").strip() or "cpu"
        try:
            model = self._load()
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            results = model.predict(source=rgb, imgsz=640, conf=conf, verbose=False, device=device)
            result = results[0]
            names = getattr(result, "names", {}) or getattr(model, "names", {})
            h, w = img_bgr.shape[:2]
            detections: List[Dict[str, Any]] = []
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                for coords, score, cls_idx in zip(xyxy, confs, classes):
                    x1, y1, x2, y2 = [float(v) for v in coords]
                    label = names.get(int(cls_idx), str(cls_idx)) if isinstance(names, dict) else names[int(cls_idx)]
                    detections.append({
                        "class_name": str(label),
                        "confidence": round(float(score), 4),
                        "bbox_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "bbox_norm": [
                            round(_clamp(x1 / w), 4), round(_clamp(y1 / h), 4),
                            round(_clamp(x2 / w), 4), round(_clamp(y2 / h), 4),
                        ],
                        "area_px": round(max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)), 1),
                    })
            counts: Dict[str, int] = {}
            for det in detections:
                counts[det["class_name"]] = counts.get(det["class_name"], 0) + 1
            return {
                "available": True,
                "model": "YOLO26",
                "weights": self._weights_path or str(MODELS_DIR / "yolo26n.pt"),
                "device": device,
                "domain_trained": self.domain_trained,
                "classes": list(names.values()) if isinstance(names, dict) else list(names),
                "conf_threshold": conf,
                "detections": detections,
                "counts": counts,
                "elapsed_ms": int(round((time.perf_counter() - t0) * 1000)),
                "error": None,
            }
        except Exception as exc:
            self._error = str(exc)
            return {
                "available": False,
                "model": "YOLO26",
                "weights": self._weights_path or self.status().get("weights", {}).get("path"),
                "device": device,
                "domain_trained": False,
                "classes": [],
                "conf_threshold": conf,
                "detections": [],
                "counts": {},
                "elapsed_ms": int(round((time.perf_counter() - t0) * 1000)),
                "error": str(exc),
            }


YOLO26_SERVICE = YOLO26FloorPlanService()


def run_yolo26(img_bgr: np.ndarray, conf: Optional[float] = None) -> Dict[str, Any]:
    return YOLO26_SERVICE.detect(img_bgr, conf=conf)


def draw_yolo_detections(img_bgr: np.ndarray, yolo_result: Dict[str, Any]) -> np.ndarray:
    """Returns a copy of the plan with YOLO26 boxes drawn (for AI evidence preview)."""
    out = img_bgr.copy()
    palette = {
        "wall": (44, 110, 160), "door": (40, 160, 70), "window": (200, 130, 20),
        "room": (75, 90, 190), "dimension": (150, 60, 150), "stair": (60, 140, 180),
    }
    h, w = out.shape[:2]
    thickness = max(1, int(round(min(h, w) / 320)))
    for det in yolo_result.get("detections") or []:
        x1, y1, x2, y2 = det.get("bbox_px", [0, 0, 0, 0])
        color = palette.get(det.get("class_name", ""), (120, 120, 120))
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness + 1)
        label = f"{det.get('class_name', 'obj')} {float(det.get('confidence', 0.0)):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly = max(th + 4, int(y1))
        cv2.rectangle(out, (int(x1), ly - th - 4), (int(x1) + tw + 6, ly), color, -1)
        cv2.putText(out, label, (int(x1) + 3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Qwen2.5-VL building understanding
# ---------------------------------------------------------------------------

QWEN_SCHEMA_PROMPT = """You are an expert architect reviewing a 2D architectural floor plan image for a climate-responsive shelter design tool.
Analyse ONLY what is visible in the image (walls, partitions, door arcs, windows, stairs, room labels, dimension text, furniture/fixtures, north arrow).
Do not invent rooms or dimensions that are not visible. If something is unclear, list it under "uncertainties".

Return STRICT JSON only (no markdown fences, no prose outside JSON) with this exact schema:
{
  "building_type": "string (e.g. single-storey residence, community shelter)",
  "storeys": 1,
  "summary": "2-4 sentence architect-level description of the plan layout",
  "rooms": [
    {"name": "string", "role": "living|bedroom|kitchen|bathroom|store|other", "approx_bbox_norm": [x1, y1, x2, y2], "evidence": "short visual cue"}
  ],
  "entrances": [{"location": "string", "facing": "north|south|east|west|unknown"}],
  "windows": {"count": 0, "locations": ["string"], "facade_notes": "string"},
  "features": ["notable architectural/thermal features"],
  "text_found": ["dimension labels or room names read from the drawing"],
  "orientation_notes": "any north arrow / entrance / facade clues visible (or 'none visible')",
  "uncertainties": ["what you could not verify"],
  "confidence": 0.0
}
Coordinates in approx_bbox_norm are fractions of image width/height with origin at the TOP-LEFT of the image.
Storeys and confidence are numbers; window count is a number. Use [] for empty lists."""


class QwenVLService:
    """Thread-safe Qwen2.5-VL client.

    Three interchangeable backends (chosen in this order unless configured):
    * OpenAI-compatible server (``AASHRAY_QWEN_VL_BASE_URL`` - Ollama, vLLM, llama-server)
    * llama.cpp GGUF CLI (``backend/models/llama.cpp/llama-mtmd-cli.exe`` with
      Qwen2.5-VL-3B Q4_K_M + mmproj; low RAM, practical on CPU-only machines)
    * local Hugging Face Transformers (``Qwen/Qwen2.5-VL-3B-Instruct``; needs torch + RAM/GPU)
    """

    def __init__(self) -> None:
        self._model = None
        self._processor = None
        self._model_id: Optional[str] = None
        self._load_error: Optional[str] = None
        self._last_error: Optional[str] = None
        self._backend_used: Optional[str] = None

    # -- configuration ----------------------------------------------------
    @staticmethod
    def config() -> Dict[str, Any]:
        base_url = (os.getenv("AASHRAY_QWEN_VL_BASE_URL") or "").strip().rstrip("/")
        model_id = (os.getenv("AASHRAY_QWEN_VL_MODEL") or "Qwen/Qwen2.5-VL-3B-Instruct").strip()
        mode = (os.getenv("AASHRAY_QWEN_VL_MODE") or "auto").strip().lower()
        return {
            "mode": mode,
            "model_id": model_id,
            "base_url": base_url or None,
            "api_key": (os.getenv("AASHRAY_QWEN_VL_API_KEY") or "").strip() or None,
            "max_new_tokens": int(os.getenv("AASHRAY_QWEN_VL_MAX_NEW_TOKENS", "768")),
            "timeout_s": float(os.getenv("AASHRAY_QWEN_VL_TIMEOUT_S", "300")),
            "local_enabled": _env_bool("AASHRAY_QWEN_VL_ENABLED", True),
            "auto_download": _env_bool("AASHRAY_QWEN_VL_AUTO_DOWNLOAD", False),
            "dtype": (os.getenv("AASHRAY_QWEN_VL_DTYPE") or "bfloat16").strip().lower(),
            "max_pixels": int(os.getenv("AASHRAY_QWEN_VL_MAX_PIXELS", "802816")),  # ~896x896 vision tokens
            "backend": (os.getenv("AASHRAY_QWEN_VL_BACKEND") or "auto").strip().lower(),  # auto|llamacpp|transformers
            "gguf_model": (os.getenv("AASHRAY_QWEN_VL_GGUF_MODEL") or str(DEFAULT_GGUF_MODEL)).strip(),
            "mmproj": (os.getenv("AASHRAY_QWEN_VL_MMPROJ") or str(DEFAULT_MMPROJ)).strip(),
            "llamacpp_bin": (os.getenv("AASHRAY_QWEN_VL_LLAMACPP_BIN") or "").strip() or None,
            "llamacpp_threads": int(os.getenv("AASHRAY_QWEN_VL_THREADS", "0") or 0),
            "ctx_size": int(os.getenv("AASHRAY_QWEN_VL_CTX", "8192")),
        }

    @staticmethod
    def _llamacpp_status(cfg: Dict[str, Any]) -> Dict[str, Any]:
        binary = _find_llamacpp_binary(cfg.get("llamacpp_bin"))
        model_ok = Path(cfg["gguf_model"]).exists()
        mmproj_ok = Path(cfg["mmproj"]).exists()
        missing: List[str] = []
        if not binary:
            missing.append("llama-mtmd-cli")
        if not model_ok:
            missing.append(Path(cfg["gguf_model"]).name)
        if not mmproj_ok:
            missing.append(Path(cfg["mmproj"]).name)
        return {
            "ready": not missing,
            "binary": binary,
            "model": cfg["gguf_model"],
            "mmproj": cfg["mmproj"],
            "missing": missing,
        }

    @staticmethod
    def is_cached(model_id: str) -> bool:
        """True only when the snapshot has weights, not merely a cached config.

        A partially downloaded snapshot (for example config.json only) must not
        be treated as ready, otherwise loading would block on an implicit download.
        """
        try:
            local_dir = Path(model_id)
            if local_dir.exists() and local_dir.is_dir():
                for name in (
                    "model.safetensors.index.json", "model.safetensors",
                    "pytorch_model.bin.index.json", "pytorch_model.bin",
                ):
                    if (local_dir / name).exists():
                        return True
                return False
        except OSError:
            pass
        try:
            from huggingface_hub import try_to_load_from_cache

            index_hit = try_to_load_from_cache(repo_id=model_id, filename="model.safetensors.index.json")
            if isinstance(index_hit, str) and Path(index_hit).exists():
                with open(index_hit, "r", encoding="utf-8") as fh:
                    index = json.load(fh)
                shards = sorted(set((index.get("weight_map") or {}).values()))
                if not shards:
                    return False
                for shard in shards:
                    hit = try_to_load_from_cache(repo_id=model_id, filename=shard)
                    if not (isinstance(hit, str) and Path(hit).exists()):
                        return False
                return True
            for filename in ("model.safetensors", "pytorch_model.bin"):
                hit = try_to_load_from_cache(repo_id=model_id, filename=filename)
                if isinstance(hit, str) and Path(hit).exists():
                    return True
            return False
        except Exception:
            return False

    @staticmethod
    def _selected_backend(cfg: Dict[str, Any]) -> str:
        configured = (cfg.get("backend") or "auto").lower()
        if configured in {"llamacpp", "gguf"}:
            return "llamacpp_gguf"
        if configured in {"transformers", "hf", "local"}:
            return "transformers_local"
        if configured in {"openai", "remote", "openai_compatible", "server"}:
            return "openai_compatible"
        # Server first, then an explicit local (merged/adapted) model, then the lightweight GGUF CLI, then transformers.
        if cfg.get("base_url"):
            return "openai_compatible"
        model_ref = str(cfg.get("model_id") or "")
        try:
            if model_ref and Path(model_ref).exists():
                return "transformers_local"
        except OSError:
            pass
        if QwenVLService._llamacpp_status(cfg)["ready"]:
            return "llamacpp_gguf"
        return "transformers_local"

    def status(self) -> Dict[str, Any]:
        cfg = self.config()
        has_transformers = importlib.util.find_spec("transformers") is not None
        has_torch = importlib.util.find_spec("torch") is not None
        backend = self._selected_backend(cfg)
        remote = backend == "openai_compatible"
        llamacpp = self._llamacpp_status(cfg)
        cached = self.is_cached(cfg["model_id"])
        if cfg["mode"] == "off":
            state = "disabled"
        elif remote:
            state = "remote_configured" if cfg["base_url"] else "needs_setup"
        elif backend == "llamacpp_gguf":
            if not cfg["local_enabled"]:
                state = "disabled"
            elif llamacpp["ready"]:
                state = "cached"
            else:
                state = "needs_setup"
        elif self._model is not None:
            state = "loaded"
        elif not cfg["local_enabled"]:
            state = "disabled"
        elif has_transformers and has_torch and cached:
            state = "cached"
        elif has_transformers and has_torch and cfg["auto_download"]:
            state = "downloadable"
        else:
            state = "needs_setup"
        model_label = (
            Path(cfg["gguf_model"]).name
            if backend == "llamacpp_gguf"
            else cfg["model_id"]
        )
        return {
            "available": state in {"remote_configured", "loaded", "cached", "downloadable"},
            "state": state,
            "provider": backend,
            "backend": backend,
            "model_id": cfg["model_id"],
            "model": model_label,
            "base_url": cfg["base_url"],
            "installed": bool(has_transformers and has_torch),
            "cached": cached if backend != "llamacpp_gguf" else llamacpp["ready"],
            "loaded": self._model is not None or self._backend_used == "llamacpp_gguf",
            "auto_download": bool(cfg["auto_download"]),
            "local_enabled": bool(cfg["local_enabled"]),
            "max_new_tokens": cfg["max_new_tokens"],
            "dtype": cfg["dtype"] if backend == "transformers_local" else ("gguf-q4_k_m" if backend == "llamacpp_gguf" else "remote"),
            "llamacpp": llamacpp,
            "gguf_model": cfg["gguf_model"] if backend == "llamacpp_gguf" else None,
            "mmproj": cfg["mmproj"] if backend == "llamacpp_gguf" else None,
            "transformers_version": _pkg_version("transformers"),
            "torch_version": _pkg_version("torch"),
            "error": self._load_error or self._last_error,
        }

    # -- local transformers backend ---------------------------------------
    def _load_local(self, cfg: Dict[str, Any]):
        if self._model is not None and self._model_id == cfg["model_id"]:
            return self._model, self._processor
        with _QWEN_LOCK:
            if self._model is not None and self._model_id == cfg["model_id"]:
                return self._model, self._processor
            try:
                import torch
                from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            except Exception as exc:  # pragma: no cover - environment dependent
                self._load_error = f"transformers/torch not installed: {exc}"
                raise RuntimeError(self._load_error) from exc

            if not cfg["auto_download"] and not self.is_cached(cfg["model_id"]):
                self._load_error = (
                    f"Qwen2.5-VL model '{cfg['model_id']}' is not in the Hugging Face cache. "
                    "Enable AASHRAY_QWEN_VL_AUTO_DOWNLOAD=1 for first use or configure "
                    "AASHRAY_QWEN_VL_BASE_URL (Ollama/vLLM OpenAI-compatible server)."
                )
                raise RuntimeError(self._load_error)

            dtype = getattr(torch, "bfloat16", torch.float32) if cfg["dtype"] == "bfloat16" else torch.float32
            last_exc: Optional[Exception] = None
            attempts = [(dtype, "dtype"), (dtype, "torch_dtype"), (torch.float32, "dtype")]
            for attempt_dtype, dtype_kw in attempts:
                try:
                    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                        cfg["model_id"], low_cpu_mem_usage=True, **{dtype_kw: attempt_dtype}
                    )
                    model.to("cpu")
                    model.eval()
                    processor = AutoProcessor.from_pretrained(cfg["model_id"])
                    image_processor = getattr(processor, "image_processor", None)
                    if image_processor is not None and cfg.get("max_pixels"):
                        try:
                            image_processor.min_pixels = 28 * 28 * 4
                            image_processor.max_pixels = int(cfg["max_pixels"])
                        except Exception:
                            pass
                    self._model = model
                    self._processor = processor
                    self._model_id = cfg["model_id"]
                    self._load_error = None
                    return model, processor
                except Exception as exc:
                    last_exc = exc
            self._load_error = f"Unable to load Qwen2.5-VL locally: {last_exc}"
            raise RuntimeError(self._load_error)

    def _infer_local(self, img_bgr: np.ndarray, prompt: str, cfg: Dict[str, Any]) -> str:
        import torch
        model, processor = self._load_local(cfg)
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": pil},
                {"type": "text", "text": prompt},
            ],
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[pil], return_tensors="pt")
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=cfg["max_new_tokens"],
                do_sample=False,
            )
        prompt_len = inputs["input_ids"].shape[1]
        trimmed = generated[:, prompt_len:]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return (decoded[0] if decoded else "").strip()

    # -- llama.cpp GGUF backend (Qwen2.5-VL-3B Q4_K_M + mmproj) -------------
    def _infer_llamacpp(self, img_bgr: np.ndarray, prompt: str, cfg: Dict[str, Any]) -> str:
        info = self._llamacpp_status(cfg)
        if not info["ready"]:
            raise RuntimeError(
                "llama.cpp Qwen2.5-VL backend is not ready (missing: "
                + ", ".join(info["missing"])
                + "). Run backend/scripts/setup_qwen_gguf.ps1 or set AASHRAY_QWEN_VL_BASE_URL "
                "to an OpenAI-compatible Qwen2.5-VL server."
            )
        binary = str(info["binary"])
        model_path = str(info["model"])
        mmproj_path = str(info["mmproj"])
        with tempfile.TemporaryDirectory(prefix="aashray_qwen_") as tmp:
            img_path = os.path.join(tmp, "floorplan.png")
            Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).save(img_path, format="PNG")
            cmd = [
                binary,
                "-m", model_path,
                "--mmproj", mmproj_path,
                "--image", img_path,
                "-p", prompt,
                "-n", str(cfg["max_new_tokens"]),
                "-c", str(cfg["ctx_size"]),
                "-ngl", "0",
                "--temp", "0",
                "--top-k", "1",
                "--seed", "42",
                "--no-warmup",
                "--log-colors", "off",
            ]
            if cfg["llamacpp_threads"] > 0:
                cmd += ["-t", str(cfg["llamacpp_threads"])]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=cfg["timeout_s"],
                    cwd=str(Path(binary).parent),
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Qwen2.5-VL (llama.cpp) timed out after {cfg['timeout_s']:.0f}s. "
                    "Raise AASHRAY_QWEN_VL_TIMEOUT_S or lower AASHRAY_QWEN_VL_MAX_NEW_TOKENS."
                ) from exc
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        text = _extract_llamacpp_text(stdout, stderr)
        if proc.returncode != 0 and not _extract_json_object(_ANSI_RE.sub("", stdout)):
            detail = _ANSI_RE.sub("", (stderr or stdout)).strip()[-600:]
            raise RuntimeError(f"llama-mtmd-cli exited with code {proc.returncode}: {detail}")
        return text

    # -- remote OpenAI-compatible backend ---------------------------------
    def _infer_remote(self, img_bgr: np.ndarray, prompt: str, cfg: Dict[str, Any]) -> str:
        import httpx
        data_uri = _image_to_data_uri(img_bgr)
        url = cfg["base_url"].rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if cfg["api_key"]:
            headers["Authorization"] = f"Bearer {cfg['api_key']}"
        payload = {
            "model": cfg["model_id"],
            "temperature": 0,
            "max_tokens": cfg["max_new_tokens"],
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        with httpx.Client(timeout=cfg["timeout_s"]) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return "".join(part.get("text", "") for part in content if isinstance(part, dict)).strip()
        return str(content).strip()

    # -- public API --------------------------------------------------------
    def understand(self, img_bgr: np.ndarray, context: Optional[str] = None,
                   mode: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cfg = self.config()
        requested = (mode or "auto").strip().lower()
        backend = self._selected_backend(cfg)
        result: Dict[str, Any] = {
            "available": False,
            "provider": backend,
            "model": (
                Path(cfg["gguf_model"]).name if backend == "llamacpp_gguf" else cfg["model_id"]
            ),
            "status": "skipped" if requested == "off" else "unavailable",
            "understanding": None,
            "raw_text": None,
            "elapsed_ms": 0,
            "error": None,
        }
        if requested == "off" or cfg["mode"] == "off":
            result["elapsed_ms"] = 0
            return result
        if requested == "cv":
            result["status"] = "cv_only"
            return result

        prompt = QWEN_SCHEMA_PROMPT
        if context:
            prompt += "\n\nDeterministic OpenCV pre-analysis (use only as cross-check, trust the image): " + context

        try:
            with _QWEN_LOCK:
                if backend == "openai_compatible":
                    if not cfg["base_url"]:
                        raise RuntimeError(
                            "AASHRAY_QWEN_VL_BACKEND=openai requires AASHRAY_QWEN_VL_BASE_URL "
                            "(for example http://localhost:11434/v1 for Ollama)."
                        )
                    raw = self._infer_remote(img_bgr, prompt, cfg)
                elif backend == "llamacpp_gguf":
                    if not cfg["local_enabled"]:
                        raise RuntimeError(
                            "Local Qwen2.5-VL is disabled. Set AASHRAY_QWEN_VL_ENABLED=1 or configure "
                            "AASHRAY_QWEN_VL_BASE_URL for an OpenAI-compatible Qwen2.5-VL server."
                        )
                    raw = self._infer_llamacpp(img_bgr, prompt, cfg)
                else:
                    if not cfg["local_enabled"]:
                        raise RuntimeError(
                            "Local Qwen2.5-VL is disabled. Set AASHRAY_QWEN_VL_ENABLED=1 or configure "
                            "AASHRAY_QWEN_VL_BASE_URL for an OpenAI-compatible Qwen2.5-VL server."
                        )
                    raw = self._infer_local(img_bgr, prompt, cfg)
                self._backend_used = backend
            parsed = parse_qwen_json(raw)
            result.update({
                "available": True,
                "provider": backend,
                "status": "ok" if parsed.get("_parsed") else "partial",
                "understanding": normalise_understanding(parsed),
                "raw_text": raw[:6000],
            })
            if not parsed.get("_parsed"):
                result["error"] = "Qwen2.5-VL response was not strict JSON; stored raw text."
            self._last_error = None
        except Exception as exc:
            self._last_error = str(exc)
            result["status"] = "unavailable"
            result["error"] = str(exc)
        result["elapsed_ms"] = int(round((time.perf_counter() - t0) * 1000))
        return result


QWEN_VL_SERVICE = QwenVLService()


def parse_qwen_json(raw: str) -> Dict[str, Any]:
    """Robustly extracts the JSON object from a VLM response."""
    text = (raw or "").strip()
    if not text:
        return {"_parsed": False}
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return {**obj, "_parsed": True}
    except Exception:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            if isinstance(obj, dict):
                return {**obj, "_parsed": True}
        except Exception:
            pass
    return {"_parsed": False, "summary": text[:1200]}


def _normalise_bbox(value: Any) -> Optional[List[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    # Accept pixel-like coordinates (>1.5) defensively by normalising against max extent.
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        scale = max(abs(x1), abs(y1), abs(x2), abs(y2))
        x1, y1, x2, y2 = x1 / scale, y1 / scale, x2 / scale, y2 / scale
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [round(_clamp(x1), 4), round(_clamp(y1), 4), round(_clamp(x2), 4), round(_clamp(y2), 4)]


def normalise_understanding(data: Dict[str, Any]) -> Dict[str, Any]:
    """Coerces arbitrary VLM JSON into the stable AASHRAY schema."""
    rooms_in = data.get("rooms") if isinstance(data.get("rooms"), list) else []
    rooms: List[Dict[str, Any]] = []
    for idx, room in enumerate(rooms_in):
        if isinstance(room, str):
            room = {"name": room}
        if not isinstance(room, dict):
            continue
        name = str(room.get("name") or room.get("label") or f"Room {idx + 1}").strip()
        role = _role_from_text(room.get("role"))
        if role == "other":
            role = _role_from_text(name)
        entry: Dict[str, Any] = {"name": name, "role": role}
        bbox = _normalise_bbox(room.get("approx_bbox_norm") or room.get("bbox") or room.get("bbox_norm"))
        if bbox:
            entry["approx_bbox_norm"] = bbox
        if room.get("evidence"):
            entry["evidence"] = str(room["evidence"])[:240]
        if idx < 16:
            rooms.append(entry)

    windows_in = data.get("windows") if isinstance(data.get("windows"), dict) else {}
    try:
        window_count = int(windows_in.get("count", 0) or 0)
    except (TypeError, ValueError):
        window_count = 0
    entrances_in = data.get("entrances") if isinstance(data.get("entrances"), list) else []
    entrances = []
    for ent in entrances_in[:8]:
        if isinstance(ent, str):
            entrances.append({"location": ent, "facing": "unknown"})
        elif isinstance(ent, dict):
            entrances.append({
                "location": str(ent.get("location") or ent.get("name") or "Entrance")[:160],
                "facing": str(ent.get("facing") or "unknown").lower()[:24],
            })

    def _str_list(value: Any, limit: int = 16) -> List[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        return [str(v).strip()[:240] for v in value if str(v).strip()][:limit]

    try:
        storeys = int(data.get("storeys", 1) or 1)
    except (TypeError, ValueError):
        storeys = 1
    try:
        confidence = _clamp(data.get("confidence", 0.0))
    except Exception:
        confidence = 0.0

    return {
        "building_type": str(data.get("building_type") or "Unspecified building").strip()[:160],
        "storeys": max(1, min(storeys, 20)),
        "summary": str(data.get("summary") or "").strip()[:1500],
        "rooms": rooms,
        "entrances": entrances,
        "windows": {
            "count": max(0, window_count),
            "locations": _str_list(windows_in.get("locations"), 12),
            "facade_notes": str(windows_in.get("facade_notes") or "").strip()[:400],
        },
        "features": _str_list(data.get("features")),
        "text_found": _str_list(data.get("text_found"), 24),
        "orientation_notes": str(data.get("orientation_notes") or "none visible").strip()[:400],
        "uncertainties": _str_list(data.get("uncertainties")),
        "confidence": round(float(confidence), 3),
        "parsed": bool(data.get("_parsed", True)),
    }


def build_cv_understanding(cv_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic fallback 'building understanding' derived from OpenCV output."""
    rooms = cv_analysis.get("rooms") or []
    has_dims = bool(cv_analysis.get("has_dimensions"))
    length_m = cv_analysis.get("length_m")
    width_m = cv_analysis.get("width_m")
    room_bits = []
    for r in rooms[:12]:
        area = r.get("area_m2")
        label = str(r.get("name") or r.get("role") or "Room")
        room_bits.append(f"{label} ({area:.1f} m2)" if isinstance(area, (int, float)) else label)
    if has_dims and length_m and width_m:
        source = cv_analysis.get("dimension_source")
        if source == "auto_estimate" or cv_analysis.get("needs_review"):
            size_text = (
                f"approx. {length_m:.2f} m x {width_m:.2f} m "
                "(auto-estimated from drawing proportions; needs verification)."
            )
        elif source == "printed_labels":
            size_text = f"approx. {length_m:.2f} m x {width_m:.2f} m (read from printed plan labels)."
        elif source == "scale_ratio":
            size_text = f"approx. {length_m:.2f} m x {width_m:.2f} m (derived from drawing scale)."
        else:
            size_text = f"approx. {length_m:.2f} m x {width_m:.2f} m (calibrated by user/reference)."
    else:
        size_text = "uncalibrated plan: real-world metres require a user reference measurement or drawing scale."
    summary = (
        f"Single-storey plan with {len(rooms) if rooms else 'an undetected'} room region(s) from OpenCV wall segmentation; "
        f"{size_text}"
    )
    return {
        "building_type": "Floor plan (deterministic CV interpretation)",
        "storeys": 1,
        "summary": summary,
        "rooms": [
            {
                "name": str(r.get("name") or r.get("role") or f"Room {i + 1}"),
                "role": _role_from_text(r.get("role")),
                **({"approx_bbox_norm": _normalise_bbox([
                    r.get("x_norm", 0), r.get("y_norm", 0),
                    float(r.get("x_norm", 0)) + float(r.get("w_norm", 1)),
                    float(r.get("y_norm", 0)) + float(r.get("h_norm", 1)),
                ])} if r.get("x_norm") is not None else {}),
                "evidence": f"OpenCV wall-connected component; area_fraction={r.get('area_fraction')}",
            }
            for i, r in enumerate(rooms[:16])
        ],
        "entrances": [],
        "windows": {"count": 0, "locations": [], "facade_notes": "Not inferred without a vision-language model."},
        "features": [
            f"Detected room regions: {len(rooms)}",
            f"Dimension calibration: {'applied' if has_dims else 'not applied'}",
        ],
        "text_found": [],
        "orientation_notes": "none visible (plan top wall is treated as the main glazed facade by convention)",
        "uncertainties": ["Room labels and semantics require architect review" if rooms else "No rooms segmented"],
        "confidence": 0.35,
        "parsed": True,
    }


def _image_bbox_to_envelope(
    bbox: List[float],
    cv_analysis: Optional[Dict[str, Any]],
) -> Optional[List[float]]:
    """Converts a full-image normalised bbox into envelope-normalised coordinates.

    Qwen2.5-VL reports boxes relative to the whole image, while the OpenCV room
    segmentation is relative to the detected building envelope.  Without this
    transform IoU matching would silently compare incompatible coordinate frames.
    """
    if not cv_analysis:
        return list(bbox)
    outer = cv_analysis.get("outer_box") or {}
    if not isinstance(outer, dict) or not outer:
        return list(bbox)
    try:
        img_w = float(cv_analysis.get("image_width") or 0)
        img_h = float(cv_analysis.get("image_height") or 0)
        ox, oy = float(outer.get("x", 0)), float(outer.get("y", 0))
        bw, bh = float(outer.get("width", 0)), float(outer.get("height", 0))
    except (TypeError, ValueError):
        return list(bbox)
    if img_w <= 0 or img_h <= 0 or bw <= 0 or bh <= 0:
        return list(bbox)
    x1, y1, x2, y2 = bbox
    ex1 = _clamp(((x1 * img_w) - ox) / bw)
    ey1 = _clamp(((y1 * img_h) - oy) / bh)
    ex2 = _clamp(((x2 * img_w) - ox) / bw)
    ey2 = _clamp(((y2 * img_h) - oy) / bh)
    if ex2 - ex1 < 0.02 or ey2 - ey1 < 0.02:
        return None
    return [round(ex1, 4), round(ey1, 4), round(ex2, 4), round(ey2, 4)]


def attach_vlm_room_hints(
    rooms: List[Dict[str, Any]],
    understanding: Optional[Dict[str, Any]],
    cv_analysis: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Matches Qwen2.5-VL suggested room boxes to OpenCV rooms and adds non-binding hints.

    The detected room geometry and role assignments are never overwritten; the
    hints only help the architect during the mandatory review step.
    """
    if not rooms or not isinstance(understanding, dict):
        return rooms
    vlm_rooms: List[Dict[str, Any]] = []
    for cand in understanding.get("rooms") or []:
        bbox = cand.get("approx_bbox_norm") if isinstance(cand, dict) else None
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        env_box = _image_bbox_to_envelope([float(v) for v in bbox], cv_analysis)
        if env_box is None:
            continue
        vlm_rooms.append({**cand, "_match_bbox": env_box})
    if not vlm_rooms:
        return rooms
    for room in rooms:
        try:
            rx1 = float(room.get("x_norm", 0.0))
            ry1 = float(room.get("y_norm", 0.0))
            rx2 = rx1 + float(room.get("w_norm", 1.0))
            ry2 = ry1 + float(room.get("h_norm", 1.0))
        except (TypeError, ValueError):
            continue
        best_iou, best = 0.0, None
        for cand in vlm_rooms:
            x1, y1, x2, y2 = cand["_match_bbox"]
            ix1, iy1, ix2, iy2 = max(rx1, x1), max(ry1, y1), min(rx2, x2), min(ry2, y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = max(1e-9, (rx2 - rx1) * (ry2 - ry1) + (x2 - x1) * (y2 - y1) - inter)
            iou = inter / union
            if iou > best_iou:
                best_iou, best = iou, cand
        if best and best_iou >= 0.15:
            room["vlm_role_hint"] = best.get("role", "other")
            room["vlm_name_hint"] = best.get("name")
            room["vlm_iou"] = round(best_iou, 3)
    return rooms


def draw_ai_preview(
    img_bgr: np.ndarray,
    ai_bundle: Optional[Dict[str, Any]],
    max_side: int = 1400,
) -> np.ndarray:
    """Draws YOLO26 boxes (solid) and Qwen2.5-VL room boxes (labelled) for evidence."""
    bundle = ai_bundle or {}
    out = img_bgr.copy()
    yolo = bundle.get("yolo26") or {}
    if yolo.get("available") and yolo.get("detections"):
        out = draw_yolo_detections(out, yolo)
    h, w = out.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280)))
    understanding = bundle.get("understanding") or {}
    vlm_rooms = understanding.get("rooms") if isinstance(understanding, dict) else []
    for room in vlm_rooms or []:
        bbox = room.get("approx_bbox_norm") if isinstance(room, dict) else None
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1 = max(0, min(w - 1, int(round(float(bbox[0]) * w))))
        y1 = max(0, min(h - 1, int(round(float(bbox[1]) * h))))
        x2 = max(0, min(w - 1, int(round(float(bbox[2]) * w))))
        y2 = max(0, min(h - 1, int(round(float(bbox[3]) * h))))
        color = (168, 72, 150)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{room.get('name', 'Room')} [{room.get('role', 'other')}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ly = max(th + 6, min(h - 2, y1))
        cv2.rectangle(out, (x1, ly - th - 6), (min(w - 1, x1 + tw + 8), ly), color, -1)
        cv2.putText(out, label, (x1 + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    if vlm_rooms:
        legend = "Qwen2.5-VL room suggestions (dashed = understanding, non-binding)"
        (lw, lh), _ = cv2.getTextSize(legend, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (6, 6), (min(w - 2, lw + 18), lh + 16), (255, 255, 255), -1)
        cv2.rectangle(out, (6, 6), (min(w - 2, lw + 18), lh + 16), (168, 72, 150), 1)
        cv2.putText(out, legend, (12, 6 + lh + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 30, 60), 1, cv2.LINE_AA)
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        out = cv2.resize(out, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return out


def persistable_ai_bundle(ai_bundle: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Trims the AI bundle so it fits comfortably inside the floor plan layout_json column."""
    if not isinstance(ai_bundle, dict):
        return None
    yolo = dict(ai_bundle.get("yolo26") or {})
    dets = list(yolo.get("detections") or [])
    if len(dets) > 60:
        dets = sorted(dets, key=lambda d: -float(d.get("confidence", 0.0)))[:60]
        yolo["detections_truncated"] = True
    yolo["detections"] = dets
    qwen = dict(ai_bundle.get("qwen_vl") or {})
    raw_text = qwen.get("raw_text")
    if raw_text:
        qwen["raw_text"] = str(raw_text)[:2500]
    return {
        "enabled": bool(ai_bundle.get("enabled")),
        "mode": ai_bundle.get("mode"),
        "yolo26": yolo,
        "qwen_vl": qwen,
        "understanding": ai_bundle.get("understanding"),
        "understanding_source": ai_bundle.get("understanding_source"),
        "elapsed_ms": ai_bundle.get("elapsed_ms"),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _cv_context(cv_analysis: Dict[str, Any], yolo_result: Dict[str, Any]) -> str:
    bits = [
        f"cv_has_dimensions={bool(cv_analysis.get('has_dimensions'))}",
        f"cv_length_m={cv_analysis.get('length_m')}",
        f"cv_width_m={cv_analysis.get('width_m')}",
        f"cv_room_count={len(cv_analysis.get('rooms') or [])}",
    ]
    if yolo_result.get("available") and yolo_result.get("domain_trained"):
        counts = yolo_result.get("counts") or {}
        bits.append("yolo26_counts=" + json.dumps(counts, ensure_ascii=False))
    return "; ".join(bits)


def fallback_understanding(cv_analysis: Dict[str, Any], reason: Optional[str] = None) -> Dict[str, Any]:
    u = build_cv_understanding(cv_analysis)
    if reason:
        u["uncertainties"] = list(u.get("uncertainties") or []) + [reason]
    return u


def run_floorplan_ai(img_bgr: np.ndarray, cv_analysis: Dict[str, Any], ai_mode: Optional[str] = None) -> Dict[str, Any]:
    """Runs YOLO26 + Qwen2.5-VL (+ CV fallback) and returns the merged AI bundle.

    ``ai_mode``: ``auto`` (default) | ``off`` | ``cv`` (skip Qwen) |
    ``qwen`` (force Qwen attempt if configured).  YOLO26 always runs unless off.
    """
    mode = (ai_mode or os.getenv("AASHRAY_FLOORPLAN_AI_MODE") or "auto").strip().lower()
    t0 = time.perf_counter()
    if mode == "off":
        return {
            "enabled": False,
            "mode": "off",
            "yolo26": {"available": False, "skipped": True, "detections": [], "counts": {}},
            "qwen_vl": {"available": False, "status": "skipped", "understanding": None},
            "understanding": None,
            "understanding_source": "disabled",
            "elapsed_ms": 0,
        }

    yolo = run_yolo26(img_bgr)
    qwen = QWEN_VL_SERVICE.understand(img_bgr, context=_cv_context(cv_analysis, yolo), mode=mode)

    if qwen.get("available") and qwen.get("understanding"):
        source = "qwen2.5-vl"
        understanding = dict(qwen["understanding"])
        understanding["_meta"] = {
            "source": "qwen2.5-vl",
            "provider": qwen.get("provider"),
            "model": qwen.get("model"),
            "cached_model": False,
        }
    else:
        reason = None
        if qwen.get("error"):
            reason = f"Qwen2.5-VL unavailable: {qwen['error']}"
        understanding = fallback_understanding(cv_analysis, reason)
        source = "cv_fallback"
        understanding["_meta"] = {
            "source": "cv_fallback",
            "provider": qwen.get("provider"),
            "model": qwen.get("model"),
            "reason": qwen.get("error"),
        }

    understanding["source"] = source
    return {
        "enabled": True,
        "mode": mode,
        "yolo26": yolo,
        "qwen_vl": qwen,
        "understanding": understanding,
        "understanding_source": source,
        "elapsed_ms": int(round((time.perf_counter() - t0) * 1000)),
    }


def floorplan_ai_status() -> Dict[str, Any]:
    return {
        "yolo26": YOLO26_SERVICE.status(),
        "qwen_vl": QWEN_VL_SERVICE.status(),
        "mode": (os.getenv("AASHRAY_FLOORPLAN_AI_MODE") or "auto"),
    }
