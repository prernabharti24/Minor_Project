"""Sun/climate strategy, room layout extraction and climate-responsive material planning.

This module powers Pages 2-4 of the AASHRAY report and the floor-plan review step:

* ``detect_rooms_from_floorplan`` - deterministic OpenCV room segmentation of an
  uploaded 2D floor plan into an editable layout JSON.
* ``classify_climate`` / ``analyse_sun`` - climate class and solar orientation study
  using the NOAA solar-position helpers in :mod:`thermal_simulation.solar_geometry`.
* ``build_material_strategy`` - verified heat-storage (cold) or heat-reflection (hot)
  material palette for walls, roof, insulation, glazing and finishes.
* ``build_layout_plan`` - ideal room placement in the *same outer footprint* together
  with a complete modified :class:`ShelterDesign` for the second (after) Elmer run.

All room coordinates are in metres in plan view:
``x`` runs left -> right across the facade length (0..length_m),
``y`` runs back -> front (0 at the rear wall, width_m at the front/glazed facade).
The front facade azimuth is ``design.orientation_deg`` (0=N, 90=E, 180=S, 270=W).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .material_service import get_verified_materials_catalog, validate_material_for_simulation
from .thermal_simulation.solar_geometry import (
    climate_day_of_year,
    climate_sun_times,
    facade_solar_exposure,
    solar_position,
)

# ---------------------------------------------------------------------------
# Room program (used for ideal zoning and for labelling detected rooms)
# ---------------------------------------------------------------------------

ROOM_PROGRAM: List[Dict[str, Any]] = [
    {
        "role": "living",
        "name": "Living Room",
        "weight": 0.28,
        "preferred_band_share": 0.54,
        "zone": "primary_habitable",
        "guidance": "Place on the most favourable solar side (sun-facing in cold climates, shaded in hot climates) with the largest window area; this is the main occupied daytime space.",
    },
    {
        "role": "bedroom",
        "name": "Bedroom",
        "weight": 0.24,
        "preferred_band_share": 0.46,
        "zone": "primary_habitable",
        "guidance": "Keep in the same favourable band as the living room; in cold regions a south-facing wall can host a smaller window for morning/afternoon gain while heavy walls retain night-time heat.",
    },
    {
        "role": "kitchen",
        "name": "Kitchen",
        "weight": 0.18,
        "preferred_band_share": 0.38,
        "zone": "buffer_service",
        "guidance": "Use as a thermal buffer on the harsh side (cold side in cold regions, sunny/hot side in hot regions); cooking heat is useful in winter and cross-ventilation with the store removes cooking gains in summer.",
    },
    {
        "role": "bathroom",
        "name": "Bathroom",
        "weight": 0.12,
        "preferred_band_share": 0.24,
        "zone": "buffer_service",
        "guidance": "Group wet areas on the buffer side with vents away from the sleeping zone; compact footprint reduces envelope exposure and pipe runs.",
    },
    {
        "role": "store",
        "name": "Store / Buffer",
        "weight": 0.18,
        "preferred_band_share": 0.38,
        "zone": "buffer_service",
        "guidance": "Acts as an air-lock / thermal vestibule between the harsh exterior and habitable rooms; excellent on the entrance side and for cold or dusty winds.",
    },
]

ROLE_LABELS = {p["role"]: p["name"] for p in ROOM_PROGRAM}
VALID_ROLES = set(ROLE_LABELS.keys())


# ---------------------------------------------------------------------------
# Phase 1 - room extraction from a 2D floor-plan image
# ---------------------------------------------------------------------------

ROOM_LABEL_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("bathroom", (r"toilet", r"wash\s*room", r"bath\s*room", r"bath", r"wc", r"lavatory", r"shower")),
    ("kitchen", (r"dining(?:\s*room)?", r"kitchen(?:ette)?", r"breakfast")),
    ("bedroom", (r"master\s*bed\s*room", r"guest\s*room", r"bed\s*room", r"bedroom", r"study(?:\s*room)?", r"kids?\s*room", r"children\s*room")),
    ("living", (r"living\s*room", r"living", r"sitting\s*room", r"lounge", r"drawing\s*room", r"hall(?:way)?")),
    ("store", (r"utility(?:\s*room)?", r"store\s*room", r"storage", r"store", r"pantry", r"garage", r"veranda", r"corridor", r"porch", r"balcony")),
]

_AREA_TOKEN_RE = re.compile(r"(?:m\s*[²2³3]|sq\.?\s*(?:m|ft)|square\s+(?:m|met|feet|foot))", re.IGNORECASE)


def _room_metric_ready(box_width_m: Optional[float], box_height_m: Optional[float]) -> bool:
    return bool(box_width_m and box_height_m and box_width_m > 0 and box_height_m > 0)


def _attach_room_metric_fields(
    room: Dict[str, Any],
    box_width_m: Optional[float],
    box_height_m: Optional[float],
) -> Dict[str, Any]:
    """Adds metric room geometry when the plan is calibrated.

    ``box_width_m`` is the horizontal (x / frontage) envelope span and
    ``box_height_m`` the vertical (y / depth) span, so room ``w_m`` is the
    horizontal size and ``h_m`` the vertical size.
    """
    if not _room_metric_ready(box_width_m, box_height_m):
        return room
    bw_m, bh_m = float(box_width_m), float(box_height_m)
    x_norm = float(room.get("x_norm", 0.0))
    y_norm = float(room.get("y_norm", 0.0))
    w_norm = float(room.get("w_norm", 1.0))
    h_norm = float(room.get("h_norm", 1.0))
    room["x_m"] = round(x_norm * bw_m, 2)
    room["y_m"] = round(y_norm * bh_m, 2)
    room["w_m"] = round(w_norm * bw_m, 2)
    room["h_m"] = round(h_norm * bh_m, 2)
    room["area_m2"] = round(float(room.get("area_fraction", w_norm * h_norm)) * bw_m * bh_m, 2)
    return room


def _keep_long_components(mask: np.ndarray, axis: str, min_len: int) -> np.ndarray:
    """Keeps connected components whose horizontal/vertical extent is >= min_len."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for lab in range(1, n):
        length = stats[lab, cv2.CC_STAT_WIDTH] if axis == "h" else stats[lab, cv2.CC_STAT_HEIGHT]
        if length >= min_len:
            out[labels == lab] = 255
    return out


def _room_wall_mask(roi: np.ndarray) -> np.ndarray:
    """Extracts structural walls and bridges door gaps along each wall direction.

    Long straight horizontal / vertical walls are isolated with directional
    morphological openings, short fragments (door swings, furniture, text) are
    dropped, and gaps up to ~10% of the room dimension are closed along the wall
    direction so interior doors no longer merge neighbouring rooms.
    """
    rh, rw = roi.shape[:2]
    mask = (roi > 0).astype(np.uint8) * 255
    # Seal the ROI border so the outer envelope behaves as a continuous wall.
    seal_t = max(2, int(round(min(rw, rh) * 0.01)))
    cv2.rectangle(mask, (0, 0), (rw - 1, rh - 1), 255, seal_t)

    klen_h = max(15, int(round(rw * 0.03)))
    klen_v = max(15, int(round(rh * 0.03)))
    h_raw = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen_h, 1)))
    v_raw = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, klen_v)))

    seg_h = max(20, int(round(rw * 0.045)))
    seg_v = max(20, int(round(rh * 0.045)))
    h_kept = _keep_long_components(h_raw, "h", seg_h)
    v_kept = _keep_long_components(v_raw, "v", seg_v)

    gap_h = max(9, int(round(rw * 0.10)))
    gap_v = max(9, int(round(rh * 0.10)))
    h_bridged = cv2.morphologyEx(h_kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (gap_h, 1)))
    v_bridged = cv2.morphologyEx(v_kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, gap_v)))

    # Re-connect wall junctions (T-joints) after directional processing.
    h_ext = cv2.dilate(h_bridged, cv2.getStructuringElement(cv2.MORPH_RECT, ((gap_h // 2) * 2 + 1, 1)))
    v_ext = cv2.dilate(v_bridged, cv2.getStructuringElement(cv2.MORPH_RECT, (1, (gap_v // 2) * 2 + 1)))
    junction = cv2.bitwise_and(h_ext, v_ext)

    walls = cv2.bitwise_or(cv2.bitwise_or(h_bridged, v_bridged), junction)
    return cv2.dilate(walls, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)


def detect_rooms_from_floorplan(
    binary: np.ndarray,
    outer_box: Tuple[int, int, int, int],
    box_width_m: Optional[float],
    box_height_m: Optional[float],
) -> List[Dict[str, Any]]:
    """Segment enclosed rooms inside the detected building envelope.

    Returns a list of room dictionaries with normalised polygon/rectangle geometry
    (relative to the envelope), metric dimensions when calibration is available
    (``x_m``/``y_m``/``w_m``/``h_m``/``area_m2``), and an editable ``role``/``name``
    placeholder for the architect review step.  If segmentation fails or the plan
    is a single open space, one whole-envelope room is returned so the review UI
    always has an editable layout.
    """
    ox, oy, bw, bh = outer_box
    ih, iw = binary.shape[:2]
    x0, y0 = max(0, int(ox)), max(0, int(oy))
    x1, y1 = min(iw, int(ox + bw)), min(ih, int(oy + bh))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return [_envelope_room(box_width_m, box_height_m)]

    roi = binary[y0:y1, x0:x1]
    rw, rh = x1 - x0, y1 - y0
    walls = _room_wall_mask(roi)
    free = cv2.bitwise_not(walls)
    # Remove tiny speckles inside rooms (furniture symbols, text)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, open_k)
    free = cv2.morphologyEx(free, cv2.MORPH_CLOSE, open_k)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(free, connectivity=4)
    roi_area = float(rw * rh)
    margin = max(2, int(round(min(rw, rh) * 0.008)))
    candidates: List[Dict[str, Any]] = []
    for lab in range(1, n_labels):
        area_px = float(stats[lab, cv2.CC_STAT_AREA])
        if area_px < 0.02 * roi_area:
            continue
        cx, cy, cw, ch = (
            int(stats[lab, cv2.CC_STAT_LEFT]),
            int(stats[lab, cv2.CC_STAT_TOP]),
            int(stats[lab, cv2.CC_STAT_WIDTH]),
            int(stats[lab, cv2.CC_STAT_HEIGHT]),
        )
        if cw < 0.06 * rw or ch < 0.06 * rh:
            continue
        comp = (labels == lab).astype(np.uint8) * 255
        # Reject components that leak to the ROI border (outside/corridor/open plan)
        border_strip = np.concatenate([
            comp[:margin, :].ravel(), comp[-margin:, :].ravel(),
            comp[:, :margin].ravel(), comp[:, -margin:].ravel(),
        ])
        if float(np.mean(border_strip > 0)) > 0.25:
            continue
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True).reshape(-1, 2)
        if len(approx) < 3:
            approx = np.array([[cx, cy], [cx + cw, cy], [cx + cw, cy + ch], [cx, cy + ch]])
        poly_norm = [[round(float(px) / rw, 4), round(float(py) / rh, 4)] for px, py in approx]
        area_frac = area_px / roi_area
        candidates.append({
            "x_norm": round(cx / rw, 4),
            "y_norm": round(cy / rh, 4),
            "w_norm": round(cw / rw, 4),
            "h_norm": round(ch / rh, 4),
            "polygon_norm": poly_norm,
            "centroid_norm": [
                round(float(centroids[lab][0]) / rw, 4),
                round(float(centroids[lab][1]) / rh, 4),
            ],
            "area_fraction": round(area_frac, 4),
            "area_m2": None,
            "source": "detected",
        })

    if not candidates:
        return [_envelope_room(box_width_m, box_height_m)]

    candidates.sort(key=lambda r: r["area_fraction"], reverse=True)
    # A single free-space component covering the whole envelope is an undivided
    # open plan (or a one-room shelter): expose it as one envelope room.
    if len(candidates) == 1 and candidates[0]["area_fraction"] >= 0.80:
        return [_envelope_room(box_width_m, box_height_m)]

    # Assign provisional roles by area rank (editable by the architect, and
    # overridden by printed room labels via ``label_rooms_from_tokens``).
    ordered_roles = ["living", "bedroom", "kitchen", "bathroom", "store"]
    for idx, room in enumerate(candidates):
        role = ordered_roles[idx] if idx < len(ordered_roles) else "store"
        room["id"] = f"room_{idx + 1}"
        room["role"] = role
        room["role_auto_assigned"] = True
        room["role_source"] = "area_rank"
        room["name"] = ROLE_LABELS[role]
        _attach_room_metric_fields(room, box_width_m, box_height_m)
    return candidates


def _envelope_room(box_width_m: Optional[float], box_height_m: Optional[float]) -> Dict[str, Any]:
    room: Dict[str, Any] = {
        "id": "room_1",
        "role": "living",
        "role_auto_assigned": True,
        "role_source": "fallback_envelope",
        "name": "Main Space (single zone)",
        "source": "fallback_envelope",
        "x_norm": 0.0,
        "y_norm": 0.0,
        "w_norm": 1.0,
        "h_norm": 1.0,
        "polygon_norm": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        "centroid_norm": [0.5, 0.5],
        "area_fraction": 1.0,
        "area_m2": round(box_width_m * box_height_m, 2) if _room_metric_ready(box_width_m, box_height_m) else None,
    }
    return _attach_room_metric_fields(room, box_width_m, box_height_m)


# ---------------------------------------------------------------------------
# OCR room labels -> room names and roles (additive to deterministic geometry)
# ---------------------------------------------------------------------------

def _clean_room_label(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9&/\- ]+", " ", str(text or ""))
    return re.sub(r"\s+", " ", cleaned).strip()


def _display_room_label(text: str) -> str:
    words = []
    for word in _clean_room_label(text).split(" "):
        if not word:
            continue
        if word.upper() in {"WC", "AC", "UP", "DN"}:
            words.append(word.upper())
        else:
            words.append(word[:1].upper() + word[1:].lower())
    return " ".join(words)


def role_from_room_label(text: str) -> Optional[str]:
    """Maps a printed room label (e.g. ``GUEST ROOM``, ``UTILITY``) to a program role."""
    norm = _clean_room_label(text).lower()
    if not norm:
        return None
    for role, patterns in ROOM_LABEL_RULES:
        for pat in patterns:
            if re.search(rf"(?<![a-z]){pat}(?![a-z])", norm):
                return role
    return None


def label_rooms_from_tokens(
    rooms: List[Dict[str, Any]],
    tokens: Optional[List[Dict[str, Any]]],
    outer_box: Optional[Tuple[int, int, int, int]],
    min_confidence: float = 0.45,
) -> List[Dict[str, Any]]:
    """Assigns OCR-printed room names/roles to the segmented rooms they sit in.

    Only tokens whose centre lies inside the building envelope, that do not look
    like an area/dimension label, and that map to a known room keyword are used.
    Geometry (and dimensions) are never changed here; unmatched rooms keep their
    provisional area-rank labels.
    """
    if not rooms or not tokens or not outer_box:
        return rooms
    try:
        ox, oy, bw, bh = [float(v) for v in outer_box]
    except (TypeError, ValueError):
        return rooms
    if bw <= 0 or bh <= 0:
        return rooms

    room_rects: List[Tuple[float, float, float, float, float]] = []
    for room in rooms:
        rx1 = float(room.get("x_norm", 0.0))
        ry1 = float(room.get("y_norm", 0.0))
        rx2 = rx1 + float(room.get("w_norm", 1.0))
        ry2 = ry1 + float(room.get("h_norm", 1.0))
        room_rects.append((ox + rx1 * bw, oy + ry1 * bh, ox + rx2 * bw, oy + ry2 * bh, (rx2 - rx1) * (ry2 - ry1)))

    best_for_room: Dict[int, Dict[str, Any]] = {}
    for tok in tokens or []:
        try:
            text = str(tok.get("text") or "").strip()
            conf = float(tok.get("confidence") or 0.0)
            bbox = tok.get("bbox")
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue
        if not text or conf < min_confidence:
            continue
        if _AREA_TOKEN_RE.search(text):
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if not (ox + 0.005 * bw <= cx <= ox + 0.995 * bw and oy + 0.005 * bh <= cy <= oy + 0.995 * bh):
            continue
        role = role_from_room_label(text)
        if role is None:
            continue

        # Prefer the smallest room containing the label centre.
        idx: Optional[int] = None
        best_area = float("inf")
        for i, (px1, py1, px2, py2, rel_area) in enumerate(room_rects):
            pad_x, pad_y = 0.01 * bw, 0.01 * bh
            if px1 - pad_x <= cx <= px2 + pad_x and py1 - pad_y <= cy <= py2 + pad_y:
                if rel_area < best_area:
                    best_area, idx = rel_area, i
        if idx is None:
            # Otherwise snap to the nearest room within 12% of the envelope size.
            best_d: Optional[float] = None
            for i, (px1, py1, px2, py2, _) in enumerate(room_rects):
                dx = max(px1 - cx, 0.0, cx - px2)
                dy = max(py1 - cy, 0.0, cy - py2)
                dist = math.hypot(dx, dy)
                if best_d is None or dist < best_d:
                    best_d, idx = dist, i
            if idx is None or (best_d is not None and best_d > 0.12 * max(bw, bh)):
                continue
        current = best_for_room.get(idx)
        if current is None or conf > current["confidence"]:
            best_for_room[idx] = {"role": role, "text": text, "confidence": conf}

    for idx, info in best_for_room.items():
        room = rooms[idx]
        display = _display_room_label(info["text"]) or ROLE_LABELS.get(info["role"], info["role"].title())
        room["name"] = display
        room["role"] = info["role"]
        room["role_source"] = "ocr_label"
        room["label_text"] = " ".join(str(info["text"]).split())
        room["label_confidence"] = round(float(info["confidence"]), 2)
        # Still flagged for mandatory architect review (detected, not user-confirmed).
        room["role_auto_assigned"] = True
    return rooms


def normalise_reviewed_rooms(
    rooms: Optional[List[Dict[str, Any]]],
    length_m: float,
    width_m: float,
) -> List[Dict[str, Any]]:
    """Normalise architect-reviewed or auto-detected rooms to metric plan coordinates.

    Accepts the structure returned by ``detect_rooms_from_floorplan`` (normalised) or
    already-metric rooms (``x_m`` etc., as produced by the optimizer).  Unknown roles
    are clamped to ``store``.  Always returns at least one room covering the footprint.
    """
    if not rooms:
        return [_envelope_room(length_m, width_m) | {
            "x_m": 0.0, "y_m": 0.0, "w_m": length_m, "h_m": width_m,
            "polygon_m": [[0.0, 0.0], [length_m, 0.0], [length_m, width_m], [0.0, width_m]],
        }]
    out: List[Dict[str, Any]] = []
    for idx, raw in enumerate(rooms):
        role = str(raw.get("role") or "store").lower()
        if role not in VALID_ROLES:
            role = "store"
        if "x_m" in raw and "w_m" in raw:
            x_m = max(0.0, min(length_m, float(raw["x_m"])))
            y_m = max(0.0, min(width_m, float(raw["y_m"])))
            w_m = max(0.05, min(length_m - x_m, float(raw["w_m"])))
            h_m = max(0.05, min(width_m - y_m, float(raw["h_m"])))
            poly_m = raw.get("polygon_m")
        else:
            x_n = max(0.0, min(1.0, float(raw.get("x_norm", 0.0))))
            y_n = max(0.0, min(1.0, float(raw.get("y_norm", 0.0))))
            w_n = max(0.02, min(1.0 - x_n, float(raw.get("w_norm", 1.0))))
            h_n = max(0.02, min(1.0 - y_n, float(raw.get("h_norm", 1.0))))
            x_m, y_m, w_m, h_m = x_n * length_m, y_n * width_m, w_n * length_m, h_n * width_m
            poly_n = raw.get("polygon_norm") or []
            poly_m = [[round(float(px) * length_m, 3), round(float(py) * width_m, 3)] for px, py in poly_n] if poly_n else None
        if not poly_m:
            poly_m = [[x_m, y_m], [x_m + w_m, y_m], [x_m + w_m, y_m + h_m], [x_m, y_m + h_m]]
        area = float(raw.get("area_m2") or (w_m * h_m))
        entry = {
            "id": str(raw.get("id") or f"room_{idx + 1}"),
            "role": role,
            "name": str(raw.get("name") or ROLE_LABELS[role]),
            "source": str(raw.get("source") or "reviewed"),
            "x_m": round(x_m, 3),
            "y_m": round(y_m, 3),
            "w_m": round(w_m, 3),
            "h_m": round(h_m, 3),
            "area_m2": round(area, 2),
            "polygon_m": poly_m,
            "centroid_m": [round(x_m + w_m / 2.0, 3), round(y_m + h_m / 2.0, 3)],
        }
        # Keep non-binding AI provenance / hints through review round-trips.
        if raw.get("vlm_role_hint"):
            entry["vlm_role_hint"] = str(raw["vlm_role_hint"])
        if raw.get("vlm_name_hint"):
            entry["vlm_name_hint"] = str(raw["vlm_name_hint"])
        if raw.get("vlm_iou") is not None:
            try:
                entry["vlm_iou"] = round(float(raw["vlm_iou"]), 3)
            except (TypeError, ValueError):
                pass
        if raw.get("role_auto_assigned") is not None:
            entry["role_auto_assigned"] = bool(raw.get("role_auto_assigned"))
        if raw.get("role_source"):
            entry["role_source"] = str(raw["role_source"])
        if raw.get("label_text"):
            entry["label_text"] = str(raw["label_text"])
        out.append(entry)
    return out


def ensure_program_rooms(rooms: List[Dict[str, Any]], length_m: float, width_m: float) -> List[Dict[str, Any]]:
    """Guarantee at least one room and a stable set of metric coordinates."""
    if not rooms:
        return normalise_reviewed_rooms(None, length_m, width_m)
    return rooms


def _rect_room(idx: int, prog: Dict[str, Any], source: str, x: float, y: float, w: float, h: float, zone_note: str = "") -> Dict[str, Any]:
    x, y = round(x, 3), round(y, 3)
    w, h = round(w, 3), round(h, 3)
    return {
        "id": f"{source}_room_{idx + 1}",
        "role": prog["role"],
        "name": prog["name"],
        "source": source,
        "zone": prog["zone"],
        "zone_note": zone_note,
        "x_m": x,
        "y_m": y,
        "w_m": w,
        "h_m": h,
        "area_m2": round(w * h, 2),
        "polygon_m": [[x, y], [round(x + w, 3), y], [round(x + w, 3), round(y + h, 3)], [x, round(y + h, 3)]],
        "centroid_m": [round(x + w / 2.0, 3), round(y + h / 2.0, 3)],
    }


# ---------------------------------------------------------------------------
# Phase 2 - climate classification, sun / orientation study, material strategy
# ---------------------------------------------------------------------------

def classify_climate(climate: Dict[str, Any]) -> Dict[str, Any]:
    temps = [float(t) for t in (climate.get("hourly_outdoor_temp") or [])[:24]]
    if not temps:
        temps = [15.0]
    mean_t = sum(temps) / len(temps)
    min_t, max_t = min(temps), max(temps)
    heating_degree_h = sum(max(0.0, 18.0 - t) for t in temps)
    cooling_degree_h = sum(max(0.0, t - 27.0) for t in temps)
    if mean_t <= 16.0 or heating_degree_h > cooling_degree_h * 1.15:
        climate_class = "cold"
        label = "Cold / heating-dominated"
        strategy = "heat_storage"
    elif cooling_degree_h >= heating_degree_h or mean_t >= 27.0:
        climate_class = "hot"
        label = "Hot / cooling-dominated"
        strategy = "heat_reflection"
    else:
        climate_class = "temperate"
        label = "Temperate / mixed-mode"
        strategy = "balanced_mass_insulation"
    return {
        "climate_class": climate_class,
        "label": label,
        "strategy": strategy,
        "is_cold": climate_class == "cold",
        "is_hot": climate_class == "hot",
        "mean_outdoor_c": round(mean_t, 2),
        "min_outdoor_c": round(min_t, 2),
        "max_outdoor_c": round(max_t, 2),
        "diurnal_swing_c": round(max_t - min_t, 2),
        "heating_degree_hours_c": round(heating_degree_h, 1),
        "cooling_degree_hours_c": round(cooling_degree_h, 1),
        "design_day": climate.get("design_day"),
        "comfort_band_c": [18.0, 27.0],
    }


def analyse_sun(climate: Dict[str, Any], design: Any) -> Dict[str, Any]:
    """Solar geometry + facade exposure for the climate design day and orientation."""
    sun = climate_sun_times(climate)
    lat = float(sun["latitude"])
    lon = float(sun["longitude"])
    tz = float(sun.get("timezone_offset_hours", 5.5))
    doy = int(sun["day_of_year"])
    daytime = float(sun.get("daylight_hours", 0.0))
    if daytime > 0.0:
        noon_hour = (float(sun["sunrise_hour"]) + daytime / 2.0) % 24.0
        noon_pos = solar_position(lat, lon, doy, noon_hour, tz)
    else:
        noon_hour = 12.0
        noon_pos = {"altitude_deg": 0.0, "azimuth_deg": 0.0}
    sun["solar_noon_hour"] = round(noon_hour, 3)
    sun["peak_altitude_deg"] = noon_pos["altitude_deg"]
    sun["noon_azimuth_deg"] = noon_pos["azimuth_deg"]

    orientation = float(design.orientation_deg) % 360.0
    front_az = orientation
    back_az = (orientation + 180.0) % 360.0
    right_az = (orientation + 90.0) % 360.0
    left_az = (orientation - 90.0) % 360.0

    def _exposure(az: float) -> Dict[str, float]:
        return facade_solar_exposure(climate, az, doy)

    sides = {
        "front": {"azimuth_deg": front_az, "cardinal": _cardinal(front_az), "exposure": _exposure(front_az)["front"]},
        "back": {"azimuth_deg": back_az, "cardinal": _cardinal(back_az), "exposure": _exposure(back_az)["front"]},
        "right": {"azimuth_deg": right_az, "cardinal": _cardinal(right_az), "exposure": _exposure(right_az)["front"]},
        "left": {"azimuth_deg": left_az, "cardinal": _cardinal(left_az), "exposure": _exposure(left_az)["front"]},
    }
    compass = {
        "N": _exposure(0.0)["front"],
        "E": _exposure(90.0)["front"],
        "S": _exposure(180.0)["front"],
        "W": _exposure(270.0)["front"],
    }
    best_cardinal = max(compass, key=compass.get)
    least_cardinal = min(compass, key=compass.get)
    best_side = max(sides, key=lambda k: sides[k]["exposure"])
    least_side = min(sides, key=lambda k: sides[k]["exposure"])

    profile = classify_climate(climate)
    # Standard recommendation for Indian latitudes: habitable glazing faces the equator
    # (south) in heating-dominated climates and north in cooling-dominated climates.
    if profile["is_cold"]:
        recommended_orientation = 180.0
        recommended_cardinal = "S"
        why = "Face the main window facade due South (180 deg) to capture low-angle winter sun while high walls and heavy mass retain the heat overnight."
    elif profile["is_hot"]:
        recommended_orientation = 0.0
        recommended_cardinal = "N"
        why = "Face the main window facade due North (0 deg) to avoid direct solar gain; east/west and south walls act as thermal buffers with reflective finishes."
    else:
        recommended_orientation = 180.0 if compass["S"] >= compass["N"] else 0.0
        recommended_cardinal = "S" if recommended_orientation == 180.0 else "N"
        why = "Use equator-facing glazing with shading overhangs and heavy mass to exploit winter gain while limiting summer overheating."

    # The habitable band is always placed on the side that faces the climate-appropriate
    # orientation (sun-facing in cold regions, shaded/equator-opposite in hot regions),
    # regardless of which way the existing upload is currently rotated.
    preferred_side = min(
        sides, key=lambda k: _angle_diff(float(sides[k]["azimuth_deg"]), recommended_orientation)
    )
    buffer_side = _opposite_side(preferred_side)

    return {
        **sun,
        "orientation_deg": orientation,
        "facade_exposure": {k: round(float(v["exposure"]), 3) for k, v in sides.items()},
        "facade_sides": sides,
        "compass_exposure": {k: round(float(v), 3) for k, v in compass.items()},
        "best_cardinal": best_cardinal,
        "least_cardinal": least_cardinal,
        "best_side": best_side,
        "least_side": least_side,
        "preferred_side": preferred_side,
        "buffer_side": buffer_side,
        "recommended_orientation_deg": recommended_orientation,
        "recommended_cardinal": recommended_cardinal,
        "recommendation_reason": why,
        "window_advice": (
            "Maximise glazing on the preferred facade (up to ~20-25% of floor area), insulate night shutters and keep the buffer side airtight."
            if profile["is_cold"]
            else "Keep glazing modest and shaded on the preferred facade; use low-SHGC glass, external shading and night cross-ventilation for flushing stored heat."
        ),
    }


def _cardinal(az: float) -> str:
    az = az % 360.0
    for name, center in (("N", 0.0), ("E", 90.0), ("S", 180.0), ("W", 270.0)):
        if abs(((az - center + 180.0) % 360.0) - 180.0) <= 45.0:
            return name
    return "N"


def _opposite_side(side: str) -> str:
    return {"front": "back", "back": "front", "left": "right", "right": "left"}[side]


def _angle_diff(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


_FALLBACK_MATERIALS: Dict[str, Dict[str, Any]] = {
    "adobe_mud": {"name": "Adobe / Sun-Dried Mud Brick (300mm)", "conductivity_w_mk": 0.52, "density_kg_m3": 1650.0, "specific_heat_j_kgk": 1100.0, "thickness_m": 0.3, "solar_source": "AASHRAY verified materials DB"},
    "rammed_earth": {"name": "Stabilized Rammed Earth (350mm)", "conductivity_w_mk": 0.82, "density_kg_m3": 1950.0, "specific_heat_j_kgk": 1180.0, "thickness_m": 0.35},
    "mud_straw_timber": {"name": "Mud-Plastered Poplar / Timber & Straw Roof (150mm)", "conductivity_w_mk": 0.35, "density_kg_m3": 1200.0, "specific_heat_j_kgk": 1300.0, "thickness_m": 0.15},
    "xps_100": {"name": "Extruded Polystyrene XPS (100mm)", "conductivity_w_mk": 0.029, "density_kg_m3": 35.0, "specific_heat_j_kgk": 1450.0, "thickness_m": 0.1},
    "straw_woodwool": {"name": "Compressed Straw / Wood-Wool Board (50mm)", "conductivity_w_mk": 0.058, "density_kg_m3": 280.0, "specific_heat_j_kgk": 1800.0, "thickness_m": 0.05},
    "double_low_e": {"name": "Double Glazed Low-E Argon IGU", "u_value": 1.6, "shgc": 0.55, "thickness_m": 0.02},
    "double_clear": {"name": "Double Glazed Air Cavity IGU", "u_value": 2.8, "shgc": 0.7, "thickness_m": 0.02},
    "single_clear": {"name": "Single Glazed Clear Float Glass", "u_value": 5.7, "shgc": 0.82, "thickness_m": 0.004},
}


def _lookup_material(catalog: Optional[Dict[str, Any]], group: str, material_id: str) -> Dict[str, Any]:
    items = (catalog or {}).get(group) or []
    if isinstance(items, dict):
        items = list(items.values())
    for m in items:
        if isinstance(m, dict) and m.get("id") == material_id:
            return m
    return dict(_FALLBACK_MATERIALS.get(material_id, {"name": material_id}))


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _prop_txt(value: Any, digits: int = 2, suffix: str = "") -> str:
    v = _safe_float(value)
    return f"{v:.{digits}f}{suffix}" if v is not None else "n/a"


def _short_name(name: Any) -> str:
    text = str(name or "")
    for sep in (" — ", " – ", " - "):
        if sep in text:
            text = text.split(sep)[0]
    return text.strip() or str(name or "")


def _attach_thermal_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    """Adds property-derived heat metrics (per m2 and per m3) to a material summary."""
    k = _safe_float(m.get("conductivity_w_mk"))
    rho = _safe_float(m.get("density_kg_m3"))
    cp = _safe_float(m.get("specific_heat_j_kgk"))
    t = _safe_float(m.get("thickness_m"))
    if k and rho and cp:
        vol = rho * cp  # J/(m3 K)
        if m.get("volumetric_heat_capacity_kj_m3k") is None:
            m["volumetric_heat_capacity_kj_m3k"] = round(vol / 1000.0, 1)
        if m.get("thermal_diffusivity_mm2_s") is None:
            m["thermal_diffusivity_mm2_s"] = round(k / vol * 1e6, 3)
        if m.get("thermal_effusivity_j_m2k_s05") is None:
            m["thermal_effusivity_j_m2k_s05"] = round(math.sqrt(k * vol), 1)
        if t and m.get("areal_heat_capacity_kj_m2k") is None:
            m["areal_heat_capacity_kj_m2k"] = round(t * vol / 1000.0, 1)
    return m


def _mat_summary(catalog: Optional[Dict[str, Any]], group: str, material_id: str) -> Dict[str, Any]:
    info = _lookup_material(catalog, group, material_id)
    k = _safe_float(info.get("conductivity_w_mk"))
    t = _safe_float(info.get("thickness_m"))
    rho = _safe_float(info.get("density_kg_m3"))
    cp = _safe_float(info.get("specific_heat_j_kgk"))
    r_val = _safe_float(info.get("thermal_resistance_m2k_w"))
    if r_val is None and k and t:
        r_val = t / k
    recs = info.get("property_records") or {}
    k_rec = recs.get("thermal_conductivity") or {}
    u_raw = info.get("u_value_w_m2k") if info.get("u_value_w_m2k") is not None else info.get("u_value")
    u_val = _safe_float(u_raw)
    if u_val is None and r_val is not None and r_val > 0 and group in ("wall_materials", "roof_materials"):
        r_films = 0.17 if group == "wall_materials" else 0.14
        u_val = round(1.0 / (r_val + r_films), 2)
    eps = _safe_float(info.get("thermal_absorptance"))
    if eps is None:
        eps = _safe_float(info.get("emissivity"))
    summary = {
        "material_id": material_id,
        "name": info.get("name", material_id),
        "material_family": info.get("material_family") or info.get("category"),
        "thickness_m": t,
        "conductivity_w_mk": k,
        "density_kg_m3": rho,
        "specific_heat_j_kgk": cp,
        "r_value_m2k_w": round(float(r_val), 3) if r_val is not None else None,
        "u_value_w_m2k": u_val,
        "shgc": _safe_float(info.get("shgc")),
        "solar_absorptance": _safe_float(info.get("solar_absorptance")),
        "thermal_absorptance": eps,
        "thermal_mass_rating": info.get("thermal_mass_rating"),
        "source_name": info.get("source_name") or k_rec.get("source_name") or recs.get("source_name"),
        "reference": info.get("reference") or k_rec.get("reference") or k_rec.get("source_reference"),
        "verification_status": info.get("verification_status", "verified"),
    }
    return _attach_thermal_metrics(summary)


# ---------------------------------------------------------------------------
# Property-driven material selection (uses the verified materials database)
# ---------------------------------------------------------------------------

_LAYER_SPECS: Dict[str, Dict[str, str]] = {
    "wall": {"group": "wall_materials", "role": "wall", "attr": "wall_material_id", "label": "Exterior wall"},
    "roof": {"group": "roof_materials", "role": "roof", "attr": "roof_material_id", "label": "Roof"},
    "insulation": {"group": "insulation_materials", "role": "insulation", "attr": "insulation_id", "label": "Insulation"},
    "glazing": {"group": "glazing_types", "role": "glazing", "attr": "glazing_id", "label": "Glazing"},
}

# Score weights per climate class. Every metric is derived from verified database
# properties (not from material IDs), normalised across the valid candidates.
_WALL_WEIGHTS: Dict[str, Dict[str, float]] = {
    "cold": {"r_value": 0.35, "areal_heat_capacity": 0.40, "thermal_effusivity": 0.15, "solar_absorptance": 0.10},
    "hot": {"r_value": 0.35, "areal_heat_capacity": 0.25, "solar_reflectance": 0.35, "thermal_absorptance": 0.05},
    "temperate": {"r_value": 0.35, "areal_heat_capacity": 0.40, "alpha_balance": 0.15, "thermal_absorptance": 0.10},
}
_ROOF_WEIGHTS: Dict[str, Dict[str, float]] = {
    "cold": {"r_value": 0.40, "areal_heat_capacity": 0.35, "solar_absorptance": 0.20, "thermal_absorptance": 0.05},
    "hot": {"r_value": 0.45, "areal_heat_capacity": 0.25, "solar_reflectance": 0.25, "thermal_absorptance": 0.05},
    "temperate": {"r_value": 0.45, "areal_heat_capacity": 0.30, "alpha_balance": 0.15, "thermal_absorptance": 0.10},
}
_INSULATION_WEIGHTS: Dict[str, float] = {"r_value": 1.0}
_KEEP_EXISTING_RATIO = 0.85


def _weights_for(layer: str, climate_class: str) -> Dict[str, float]:
    if layer == "glazing":
        if climate_class == "hot":
            return {"u_value_inverse": 0.7, "shgc_low": 0.3}
        if climate_class == "cold":
            return {"u_value_inverse": 0.85, "shgc": 0.15}
        return {"u_value_inverse": 0.8, "shgc": 0.2}
    if layer == "insulation":
        return dict(_INSULATION_WEIGHTS)
    table = _ROOF_WEIGHTS if layer == "roof" else _WALL_WEIGHTS
    return dict(table.get(climate_class, table["temperate"]))


def _metric_value(m: Dict[str, Any], metric: str) -> float:
    if metric == "r_value":
        v = _safe_float(m.get("r_value_m2k_w"))
        return v if v is not None else 0.0
    if metric == "areal_heat_capacity":
        v = _safe_float(m.get("areal_heat_capacity_kj_m2k"))
        return v if v is not None else 0.0
    if metric == "thermal_effusivity":
        v = _safe_float(m.get("thermal_effusivity_j_m2k_s05"))
        return v if v is not None else 0.0
    if metric == "solar_absorptance":
        v = _safe_float(m.get("solar_absorptance"))
        return v if v is not None else 0.65
    if metric == "solar_reflectance":
        return 1.0 - _metric_value(m, "solar_absorptance")
    if metric == "alpha_balance":
        return max(0.0, 1.0 - abs(_metric_value(m, "solar_absorptance") - 0.55) / 0.50)
    if metric == "thermal_absorptance":
        v = _safe_float(m.get("thermal_absorptance"))
        return v if v is not None else 0.90
    if metric == "u_value_inverse":
        v = _safe_float(m.get("u_value_w_m2k"))
        return -v if v is not None else 0.0
    if metric == "shgc":
        v = _safe_float(m.get("shgc"))
        return v if v is not None else 0.60
    if metric == "shgc_low":
        return 1.0 - _metric_value(m, "shgc")
    raise KeyError(metric)


def _score_candidates(candidates: List[Dict[str, Any]], weights: Dict[str, float]) -> tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    norm: Dict[str, Dict[str, float]] = {}
    for metric in weights:
        vals = {c["material_id"]: _metric_value(c, metric) for c in candidates}
        lo, hi = min(vals.values()), max(vals.values())
        norm[metric] = {mid: ((v - lo) / (hi - lo) if hi > lo else 1.0) for mid, v in vals.items()}
    scores = {
        c["material_id"]: round(sum(weights[m] * norm[m][c["material_id"]] for m in weights), 4)
        for c in candidates
    }
    return scores, norm


def _valid_candidates(catalog: Optional[Dict[str, Any]], group: str, role: str) -> List[Dict[str, Any]]:
    items = (catalog or {}).get(group) or []
    if isinstance(items, dict):
        items = list(items.values())
    out: List[Dict[str, Any]] = []
    seen = set()
    for m in items:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        if group == "insulation_materials" and m.get("id") == "none":
            continue
        if str(m.get("id")) in seen:
            continue
        if validate_material_for_simulation(m, role):
            continue
        seen.add(str(m.get("id")))
        out.append(_mat_summary(catalog, group, str(m["id"])))
    return out


def _select_layer_material(
    layer: str,
    existing_id: str,
    climate_class: str,
    catalog: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    spec = _LAYER_SPECS[layer]
    group, role = spec["group"], spec["role"]
    candidates = _valid_candidates(catalog, group, role)
    if not candidates:
        catalog = get_verified_materials_catalog()
        candidates = _valid_candidates(catalog, group, role)
    weights = _weights_for(layer, climate_class)
    existing_summary = _mat_summary(catalog, group, existing_id or "")
    if not candidates:
        return {
            "summary": existing_summary, "score": None, "kept_existing": True,
            "existing_id": existing_id, "existing_score": None,
            "best_id": existing_id, "best_score": None, "weights": weights,
            "candidates_evaluated": 0, "source": "fallback_existing", "components": {},
        }
    scores, norm = _score_candidates(candidates, weights)
    best = max(candidates, key=lambda c: (scores[c["material_id"]], c["material_id"]))
    best_id = best["material_id"]
    best_score = scores[best_id]
    existing_score = scores.get(existing_id)
    kept = bool(existing_id in scores and existing_score is not None and existing_score >= _KEEP_EXISTING_RATIO * best_score)
    if kept:
        chosen = next(c for c in candidates if c["material_id"] == existing_id)
        chosen_score = existing_score
    else:
        chosen, chosen_score = best, best_score
    chosen = dict(chosen)
    return {
        "summary": chosen,
        "score": chosen_score,
        "kept_existing": kept,
        "existing_id": existing_id,
        "existing_score": existing_score,
        "best_id": best_id,
        "best_score": best_score,
        "weights": weights,
        "candidates_evaluated": len(candidates),
        "source": "retained_from_design" if kept else "property_selected",
        "components": {m: round(norm[m][chosen["material_id"]], 3) for m in weights},
    }


def build_material_strategy(
    design: Any,
    climate: Dict[str, Any],
    sun: Dict[str, Any],
    materials_catalog: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Property-driven, climate-responsive material palette.

    Every candidate comes from the verified materials database and is scored on
    its measured thermal properties (R-value, areal heat capacity, thermal
    effusivity/diffusivity, solar absorptance, thermal emissivity, U-value, SHGC).
    The user's existing material is kept when its score is within 15% of the best
    candidate, so the modified design only changes what the physics supports.
    """
    profile = classify_climate(climate)
    cc = profile["climate_class"]
    catalog = materials_catalog if materials_catalog else get_verified_materials_catalog()

    selections: Dict[str, Dict[str, Any]] = {}
    existing: Dict[str, Dict[str, Any]] = {}
    for layer, spec in _LAYER_SPECS.items():
        existing_id = str(getattr(design, spec["attr"], "") or "")
        selections[layer] = _select_layer_material(layer, existing_id, cc, catalog)
        existing[layer] = _mat_summary(catalog, spec["group"], existing_id)

    rec = {layer: selections[layer]["summary"] for layer in selections}
    wall, roof, insul, glaz = rec["wall"], rec["roof"], rec["insulation"], rec["glazing"]
    wall_short = _short_name(wall.get("name"))
    roof_short = _short_name(roof.get("name"))
    insul_short = _short_name(insul.get("name"))
    glaz_short = _short_name(glaz.get("name"))

    alpha = _safe_float(wall.get("solar_absorptance"))
    if alpha is None:
        alpha = 0.65
    eps = _safe_float(wall.get("thermal_absorptance"))
    if eps is None:
        eps = 0.90
    r_wall = wall.get("r_value_m2k_w")
    r_insul = insul.get("r_value_m2k_w")
    r_roof = roof.get("r_value_m2k_w")
    cap_wall = wall.get("areal_heat_capacity_kj_m2k")
    u_glaz = glaz.get("u_value_w_m2k")
    shgc_glaz = glaz.get("shgc")
    diff_wall = wall.get("thermal_diffusivity_mm2_s")
    eff_wall = wall.get("thermal_effusivity_j_m2k_s05")

    adv = getattr(design, "advanced_settings", None)
    if isinstance(adv, dict):
        existing_ach = float(adv.get("infiltration_rate_ach", 1.0) or 1.0)
    else:
        existing_ach = float(getattr(adv, "infiltration_rate_ach", 1.0) or 1.0)
    ach_target = {"cold": 0.6, "hot": 0.6, "temperate": 0.8}.get(cc, 0.8)
    ach = round(max(0.2, min(existing_ach, ach_target)), 2)

    if cc == "cold":
        strategy_name = "cold_heat_storage"
        summary = (
            f"Cold-climate strategy: store heat. Property scoring selects {wall_short} walls "
            f"(R {_prop_txt(r_wall)} m²K/W, {_prop_txt(cap_wall, 0)} kJ/m²K storage, α {alpha:.2f}), "
            f"{insul_short} insulation (R {_prop_txt(r_insul)} m²K/W), {roof_short} roof and {glaz_short} glazing "
            f"(U {_prop_txt(u_glaz)}, SHGC {_prop_txt(shgc_glaz)}): dense walls bank weak winter sun; insulation and "
            f"low-U glazing hold it in."
        )
        principle = (
            f"Solar absorptance (α) sets how much sun becomes heat, effusivity (√(k·ρ·cp)) how fast the surface draws it in, "
            f"and diffusivity (k/(ρ·cp)) how fast it crosses the wall. {wall_short} has α {alpha:.2f}, effusivity "
            f"{_prop_txt(eff_wall, 0)} J/(m²K·s^0.5), diffusivity {_prop_txt(diff_wall, 3)} mm²/s and stores "
            f"{_prop_txt(cap_wall, 0)} kJ/m² per K, so it banks winter sun and releases it slowly indoors. "
            f"{insul_short} (R {_prop_txt(r_insul)} m²K/W) cuts conductive loss and {glaz_short} glazing "
            f"(U {_prop_txt(u_glaz)}, SHGC {_prop_txt(shgc_glaz)}) traps solar gain while limiting night loss."
        )
        finish_note = (
            f"Finish advice: dark earth/lime-mud plaster on sun-facing walls raises absorptance towards 0.78 "
            f"(design advice only; Elmer uses the selected wall's database α = {alpha:.2f})."
        )
    elif cc == "hot":
        strategy_name = "hot_heat_reflection"
        summary = (
            f"Hot-climate strategy: reflect heat. Property scoring selects {wall_short} walls "
            f"(α {alpha:.2f}, R {_prop_txt(r_wall)} m²K/W, {_prop_txt(cap_wall, 0)} kJ/m²K storage), "
            f"{insul_short} insulation (R {_prop_txt(r_insul)} m²K/W), {roof_short} roof and {glaz_short} glazing "
            f"(U {_prop_txt(u_glaz)}, SHGC {_prop_txt(shgc_glaz)}): low absorption and insulation keep heat out, mass "
            f"delays the rest, and ε {eps:.2f} radiates it at night."
        )
        principle = (
            f"Solar absorptance (α) sets how much sun a wall absorbs, diffusivity (k/(ρ·cp)) how fast that heat reaches rooms, "
            f"and thermal emittance (ε) how fast the surface radiates stored heat back out at night. {wall_short} has α "
            f"{alpha:.2f}, R {_prop_txt(r_wall)} m²K/W, {_prop_txt(cap_wall, 0)} kJ/m²K heat storage, diffusivity "
            f"{_prop_txt(diff_wall, 3)} mm²/s and ε {eps:.2f}; {insul_short} (R {_prop_txt(r_insul)} m²K/W) blocks inward "
            f"conduction and {glaz_short} glazing (U {_prop_txt(u_glaz)}, SHGC {_prop_txt(shgc_glaz)}) limits window gain."
        )
        finish_note = (
            f"Finish advice: white lime wash or reflective mineral paint on sun-facing walls lowers absorptance towards 0.35 "
            f"(design advice only; Elmer uses the selected wall's database α = {alpha:.2f})."
        )
    else:
        strategy_name = "balanced_mass_insulation"
        summary = (
            f"Temperate strategy: balance mass and insulation. Property scoring selects {wall_short} walls "
            f"(R {_prop_txt(r_wall)} m²K/W, {_prop_txt(cap_wall, 0)} kJ/m²K storage, α {alpha:.2f}), "
            f"{insul_short} insulation (R {_prop_txt(r_insul)} m²K/W), {roof_short} roof and {glaz_short} glazing "
            f"(U {_prop_txt(u_glaz)}, SHGC {_prop_txt(shgc_glaz)}): mass stores cool-day gains and delays warm-day heat; "
            f"insulation and low-SHGC glazing hold winter warmth in."
        )
        principle = (
            f"A mixed climate needs both storage and rejection. {wall_short} has R {_prop_txt(r_wall)} m²K/W, "
            f"{_prop_txt(cap_wall, 0)} kJ/m²K heat storage, α {alpha:.2f} and diffusivity {_prop_txt(diff_wall, 3)} mm²/s, "
            f"storing daytime gain on cool days and delaying it on warm ones. {insul_short} (R {_prop_txt(r_insul)} m²K/W) "
            f"retains winter heat and {glaz_short} glazing (U {_prop_txt(u_glaz)}, SHGC {_prop_txt(shgc_glaz)}) balances "
            f"winter retention against summer gain."
        )
        finish_note = (
            f"Finish advice: light earth or lime plaster (α ≈ 0.50) balances winter absorption and summer reflection "
            f"(design advice only; Elmer uses the selected wall's database α = {alpha:.2f})."
        )

    def _layer_action(layer: str) -> str:
        sel = selections[layer]
        chosen = sel["summary"]
        ex = existing[layer]
        ch_name = _short_name(chosen.get("name"))
        ex_name = _short_name(ex.get("name"))
        if layer == "wall":
            if sel["kept_existing"]:
                return (f"Keep {ch_name} walls (score {sel['score']:.2f}, within 15% of best): R {_prop_txt(chosen.get('r_value_m2k_w'))}, "
                        f"{_prop_txt(chosen.get('areal_heat_capacity_kj_m2k'), 0)} kJ/m²K, α {_prop_txt(chosen.get('solar_absorptance'), 2)}.")
            return (f"Wall: {ch_name} instead of {ex_name} — R {_prop_txt(chosen.get('r_value_m2k_w'))} vs "
                    f"{_prop_txt(ex.get('r_value_m2k_w'))} m²K/W, {_prop_txt(chosen.get('areal_heat_capacity_kj_m2k'), 0)} vs "
                    f"{_prop_txt(ex.get('areal_heat_capacity_kj_m2k'), 0)} kJ/m²K, α {_prop_txt(chosen.get('solar_absorptance'), 2)} vs "
                    f"{_prop_txt(ex.get('solar_absorptance'), 2)} (score {sel['score']:.2f}).")
        if layer == "roof":
            if sel["kept_existing"]:
                return (f"Keep {ch_name} roof (score {sel['score']:.2f}): R {_prop_txt(chosen.get('r_value_m2k_w'))} m²K/W, "
                        f"α {_prop_txt(chosen.get('solar_absorptance'), 2)}.")
            return (f"Roof: {ch_name} instead of {ex_name} — R {_prop_txt(chosen.get('r_value_m2k_w'))} vs "
                    f"{_prop_txt(ex.get('r_value_m2k_w'))} m²K/W, α {_prop_txt(chosen.get('solar_absorptance'), 2)} vs "
                    f"{_prop_txt(ex.get('solar_absorptance'), 2)}.")
        if layer == "insulation":
            if sel["kept_existing"]:
                return f"Keep {ch_name} insulation (R {_prop_txt(chosen.get('r_value_m2k_w'))} m²K/W) on walls and roof."
            if str(ex.get("material_id") or "").lower() == "none" or not (ex.get("r_value_m2k_w") or 0) > 0:
                return (f"Add {ch_name} insulation (R {_prop_txt(chosen.get('r_value_m2k_w'))} m²K/W) as a continuous layer; "
                        f"the current design has none.")
            return (f"Insulation: {ch_name} instead of {ex_name} — R {_prop_txt(ex.get('r_value_m2k_w'))} to "
                    f"{_prop_txt(chosen.get('r_value_m2k_w'))} m²K/W, raising total wall R from "
                    f"{_prop_txt((r_wall or 0) + (existing['insulation'].get('r_value_m2k_w') or 0))} to "
                    f"{_prop_txt((r_wall or 0) + (r_insul or 0))} m²K/W.")
        # glazing
        if sel["kept_existing"]:
            return (f"Keep {ch_name} glazing (U {_prop_txt(chosen.get('u_value_w_m2k'))}, SHGC {_prop_txt(chosen.get('shgc'))}) "
                    f"and seal the envelope to {ach:.1f} ACH.")
        return (f"Glazing: {ch_name} instead of {ex_name} — U {_prop_txt(chosen.get('u_value_w_m2k'))} vs "
                f"{_prop_txt(ex.get('u_value_w_m2k'))} W/m²K, SHGC {_prop_txt(chosen.get('shgc'))} vs "
                f"{_prop_txt(ex.get('shgc'))}; seal the envelope to {ach:.1f} ACH.")

    actions = [
        _layer_action("wall"),
        _layer_action("roof"),
        _layer_action("insulation"),
        _layer_action("glazing"),
        finish_note,
    ]

    return {
        "strategy": strategy_name,
        "strategy_name": profile["label"],
        "climate_class": cc,
        "summary": summary,
        "principle": principle,
        "actions": actions,
        "finish_note": finish_note,
        "solar_absorptance": round(float(alpha), 3),
        "thermal_absorptance": round(float(eps), 3),
        "infiltration_rate_ach": ach,
        "recommended": rec,
        "existing": existing,
        "selection_basis": {
            "method": "verified_property_score",
            "description": (
                "Each verified material in the group is scored on climate-relevant properties from the "
                "materials database; the existing material is kept when its score is within 15% of the best candidate."
            ),
            "climate_class": cc,
            "keep_existing_ratio": _KEEP_EXISTING_RATIO,
            "layers": {
                layer: {
                    "existing_id": sel.get("existing_id"),
                    "existing_score": sel.get("existing_score"),
                    "selected_id": sel["summary"].get("material_id"),
                    "selected_score": sel.get("score"),
                    "kept_existing": bool(sel.get("kept_existing")),
                    "best_id": sel.get("best_id"),
                    "best_score": sel.get("best_score"),
                    "source": sel.get("source"),
                    "candidates_evaluated": sel.get("candidates_evaluated"),
                    "weights": sel.get("weights"),
                    "score_components": sel.get("components") or {},
                }
                for layer, sel in selections.items()
            },
        },
        "orientation": {
            "recommended_deg": sun["recommended_orientation_deg"],
            "recommended_cardinal": sun["recommended_cardinal"],
            "reason": sun["recommendation_reason"],
        },
    }


# ---------------------------------------------------------------------------
# Phase 3 - ideal room placement in the same outer footprint
# ---------------------------------------------------------------------------

def _split_axis(prog_weights: List[Tuple[Dict[str, Any], float]], total: float, axis_start: float) -> List[Tuple[Dict[str, Any], float, float]]:
    out: List[Tuple[Dict[str, Any], float, float]] = []
    pos = axis_start
    for idx, (prog, w) in enumerate(prog_weights):
        if idx == len(prog_weights) - 1:
            length = axis_start + total - pos
        else:
            length = total * w
        out.append((prog, pos, length))
        pos += length
    return out


_SIDE_TEXT = {
    "front": "front side (top edge)",
    "back": "back side (bottom edge)",
    "left": "left side",
    "right": "right side",
}
_CARDINAL_WORD = {"N": "north", "E": "east", "S": "south", "W": "west"}
_ROOM_BRIEF_KEYS = (
    "material_id", "name", "material_family", "thickness_m", "conductivity_w_mk", "density_kg_m3",
    "specific_heat_j_kgk", "r_value_m2k_w", "u_value_w_m2k", "shgc", "solar_absorptance",
    "thermal_absorptance", "areal_heat_capacity_kj_m2k", "thermal_diffusivity_mm2_s",
    "thermal_effusivity_j_m2k_s05", "verification_status",
)


def _room_material_brief(summary: Dict[str, Any]) -> Dict[str, Any]:
    brief = {k: summary.get(k) for k in _ROOM_BRIEF_KEYS if summary.get(k) is not None}
    return _attach_thermal_metrics(brief)


def _room_material_rationale(
    room: Dict[str, Any],
    climate_class: str,
    materials: Dict[str, Dict[str, Any]],
    primary_side: str,
    primary: Dict[str, Any],
) -> str:
    wall = materials.get("wall") or {}
    insul = materials.get("insulation") or {}
    glaz = materials.get("glazing") or {}
    roof = materials.get("roof") or {}
    room_name = str(room.get("name") or ROLE_LABELS.get(str(room.get("role") or ""), "This room"))
    side_txt = _SIDE_TEXT.get(primary_side, primary_side)
    cardinal = str(primary.get("cardinal") or "")
    cardinal_word = _CARDINAL_WORD.get(cardinal, cardinal)
    az = _prop_txt(primary.get("azimuth_deg"), 0)
    score = _prop_txt(primary.get("exposure"), 2)
    wall_name = _short_name(wall.get("name"))
    insul_name = _short_name(insul.get("name"))
    roof_name = _short_name(roof.get("name"))
    glaz_name = _short_name(glaz.get("name"))
    alpha_txt = _prop_txt(wall.get("solar_absorptance"), 2)
    eps_txt = _prop_txt(wall.get("thermal_absorptance"), 2)
    cap_txt = _prop_txt(wall.get("areal_heat_capacity_kj_m2k"), 0)
    r_txt = _prop_txt(wall.get("r_value_m2k_w"))
    diff_txt = _prop_txt(wall.get("thermal_diffusivity_mm2_s"), 3)
    eff_txt = _prop_txt(wall.get("thermal_effusivity_j_m2k_s05"), 0)
    props = (f"α {alpha_txt}, heat storage {cap_txt} kJ/m²K, R {r_txt} m²K/W, ε {eps_txt}, "
             f"thermal diffusivity {diff_txt} mm²/s")
    insul_txt = f"{insul_name} insulation (R {_prop_txt(insul.get('r_value_m2k_w'))} m²K/W)"
    glaz_txt = f"{glaz_name} glazing (U {_prop_txt(glaz.get('u_value_w_m2k'))} W/m²K, SHGC {_prop_txt(glaz.get('shgc'))})"
    roof_txt = f"The {roof_name} roof (R {_prop_txt(roof.get('r_value_m2k_w'))} m²K/W, α {_prop_txt(roof.get('solar_absorptance'), 2)}) covers this room."
    zone = str(room.get("zone") or ("primary_habitable" if room.get("role") in ("living", "bedroom") else "buffer_service"))
    if climate_class == "cold":
        if zone == "primary_habitable":
            return (
                f"{room_name} sits on the {side_txt} facing {cardinal_word} ({az}°, sun score {score}), the sun-facing side chosen for "
                f"habitable rooms. The {wall_name} wall ({props}) absorbs the low winter sun and its mass stores the heat, releasing "
                f"it slowly indoors after sunset (effusivity {eff_txt} J/(m²K·s^0.5) means the surface takes heat up quickly). "
                f"{insul_txt} holds that stored heat in, and {glaz_txt} admits solar gain with less night loss."
            )
        return (
            f"{room_name} sits on the buffer {side_txt} facing {cardinal_word} ({az}°, sun score {score}) and shields the habitable "
            f"rooms from the cold side. The {wall_name} wall ({props}) plus {insul_txt} resists heat loss through this colder face, "
            f"and its low thermal diffusivity slows any temperature change on its way to the rooms. {roof_txt}"
        )
    if climate_class == "hot":
        if zone == "primary_habitable":
            return (
                f"{room_name} sits on the {side_txt} facing {cardinal_word} ({az}°, sun score {score}), the less-sunlit side chosen for "
                f"habitable rooms. The {wall_name} wall ({props}) keeps absorbed sun low and its surface radiates stored heat back out "
                f"at night; {insul_txt} blocks inward conduction and {glaz_txt} limits solar gain through windows. {roof_txt}"
            )
        return (
            f"{room_name} sits on the buffer {side_txt} facing {cardinal_word} ({az}°, sun score {score}), the side that takes the "
            f"strongest sun and heat. The {wall_name} wall ({props}) reflects more sunlight than a dark surface and its thermal mass "
            f"delays the rest; {insul_txt} blocks conducted heat, and surface emissivity (ε {eps_txt}) lets the wall radiate stored heat "
            f"away at night. {roof_txt}"
        )
    if zone == "primary_habitable":
        return (
            f"{room_name} sits on the {side_txt} facing {cardinal_word} ({az}°, sun score {score}), the preferred mixed-season side. "
            f"The {wall_name} wall ({props}) stores useful solar gain on cool days and delays it on warm days; {insul_txt} holds winter "
            f"heat in, and {glaz_txt} balances winter retention with summer heat rejection."
        )
    return (
        f"{room_name} sits on the buffer {side_txt} facing {cardinal_word} ({az}°, sun score {score}) as an air-lock and thermal "
        f"buffer. The {wall_name} wall ({props}) with {insul_txt} damps temperature swings from this face, and {glaz_txt} keeps heat "
        f"loss and solar gain in check. {roof_txt}"
    )


def build_room_material_plan(
    rooms: Optional[List[Dict[str, Any]]],
    length_m: float,
    width_m: float,
    sun: Optional[Dict[str, Any]],
    profile: Optional[Dict[str, Any]],
    material_strategy: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Attach per-room sun exposure, material summary and property-based thermal rationale.

    Elmer models the shelter as one air zone with one envelope build-up, so the
    wall/roof/insulation/glazing selected by the material strategy apply to every
    room.  This plan explains how that build-up performs on the façade each room
    actually touches (sun-facing habitable band vs buffer band).
    """
    if not rooms:
        return rooms or []
    rec = (material_strategy or {}).get("recommended") or {}
    if not rec:
        return rooms
    climate_class = str((profile or {}).get("climate_class") or (material_strategy or {}).get("climate_class") or "temperate")
    materials = {layer: _room_material_brief(rec.get(layer) or {}) for layer in ("wall", "roof", "insulation", "glazing")}
    L, W = float(length_m), float(width_m)
    sun = sun or {}
    facade_sides = sun.get("facade_sides") or {}
    preferred = sun.get("preferred_side")
    buffer_side = sun.get("buffer_side")
    tol_m = max(0.08, 0.02 * min(L, W))
    for room in rooms:
        try:
            x = float(room.get("x_m", 0.0))
            y = float(room.get("y_m", 0.0))
            w = float(room.get("w_m", L))
            h = float(room.get("h_m", W))
        except (TypeError, ValueError):
            continue
        exposed_names: List[str] = []
        if x <= tol_m:
            exposed_names.append("left")
        if x + w >= L - tol_m:
            exposed_names.append("right")
        if y <= tol_m:
            exposed_names.append("back")
        if y + h >= W - tol_m:
            exposed_names.append("front")
        if not exposed_names:
            exposed_names = [preferred or "front"]
        zone = str(room.get("zone") or ("primary_habitable" if room.get("role") in ("living", "bedroom") else "buffer_service"))
        primary_side = preferred if zone == "primary_habitable" else buffer_side
        if primary_side not in exposed_names:
            def _exposure(side: str) -> float:
                return _safe_float((facade_sides.get(side) or {}).get("exposure")) or 0.0
            primary_side = max(exposed_names, key=_exposure) if facade_sides else exposed_names[0]
        exposed_info = []
        for side in exposed_names:
            info = facade_sides.get(side) or {}
            exposed_info.append({
                "side": side,
                "cardinal": info.get("cardinal"),
                "azimuth_deg": round(float(info["azimuth_deg"]), 1) if info.get("azimuth_deg") is not None else None,
                "sun_score": round(float(info["exposure"]), 3) if info.get("exposure") is not None else None,
            })
        primary_info = facade_sides.get(primary_side) or {}
        room["zone"] = zone
        room["sun_exposure"] = {
            "primary_side": primary_side,
            "primary_cardinal": primary_info.get("cardinal"),
            "primary_azimuth_deg": round(float(primary_info["azimuth_deg"]), 1) if primary_info.get("azimuth_deg") is not None else None,
            "primary_sun_score": round(float(primary_info["exposure"]), 3) if primary_info.get("exposure") is not None else None,
            "exposed_sides": exposed_info,
        }
        room["materials"] = {layer: dict(brief) for layer, brief in materials.items()}
        room["material_rationale"] = _room_material_rationale(room, climate_class, materials, str(primary_side), primary_info)
    return rooms


def _rect_overlap_area(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ax0, ay0 = float(a.get("x_m", 0.0)), float(a.get("y_m", 0.0))
    aw, ah = float(a.get("w_m", 0.0)), float(a.get("h_m", 0.0))
    bx0, by0 = float(b.get("x_m", 0.0)), float(b.get("y_m", 0.0))
    bw, bh = float(b.get("w_m", 0.0)), float(b.get("h_m", 0.0))
    ox = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    oy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    return ox * oy


def _rooms_have_overlaps(rooms: List[Dict[str, Any]]) -> bool:
    if len(rooms) < 2:
        return False
    for i, a in enumerate(rooms):
        for b in rooms[i + 1:]:
            if _rect_overlap_area(a, b) > 0.01:
                return True
    return False


def _squarify_rects(weights: List[float], x: float, y: float, w: float, h: float) -> List[Tuple[float, float, float, float]]:
    """Area-weighted squarified treemap partition of a rectangle.

    Returns one ``(x, y, rw, rh)`` rectangle per weight, in the same order as
    ``weights``.  The rectangles tile the input rectangle exactly (up to 1 mm
    rounding) and keep room aspect ratios as close to square as possible.
    """
    n = len(weights)
    if n == 0:
        return []
    if w <= 0 or h <= 0:
        return [(x, y, max(0.0, w), max(0.0, h))] * n
    safe = [max(1e-6, float(wt)) for wt in weights]
    total = sum(safe)
    scale = (w * h) / total
    areas = [wt * scale for wt in safe]
    rects: List[Optional[Tuple[float, float, float, float]]] = [None] * n
    cx, cy, cw, ch = x, y, w, h

    def _worst(row: List[float]) -> float:
        s = sum(row)
        side = min(cw, ch)
        mx, mn = max(row), min(row)
        if s <= 0 or mn <= 0 or side <= 0:
            return 1e18
        return max((side * side * mx) / (s * s), (s * s) / (side * side * mn))

    idx = 0
    while idx < n:
        row = [areas[idx]]
        j = idx + 1
        while j < n:
            trial = row + [areas[j]]
            if _worst(trial) <= _worst(row):
                row = trial
                j += 1
            else:
                break
        row_sum = sum(row)
        if cw >= ch:
            rw = row_sum / ch if ch > 0 else 0.0
            yy = cy
            for k, a in enumerate(row, start=idx):
                rh = a / rw if rw > 0 else 0.0
                rects[k] = (cx, yy, rw, rh)
                yy += rh
            cx += rw
            cw -= rw
        else:
            rh = row_sum / cw if cw > 0 else 0.0
            xx = cx
            for k, a in enumerate(row, start=idx):
                rw = a / rh if rh > 0 else 0.0
                rects[k] = (xx, cy, rw, rh)
                xx += rw
            cy += rh
            ch -= rh
        idx = j
    out: List[Tuple[float, float, float, float]] = []
    for rect in rects:
        rx, ry, rw, rh = rect or (x, y, w, h)
        out.append((rx, ry, rw, rh))
    return out


def _apply_partition_rect(room: Dict[str, Any], rect: Tuple[float, float, float, float]) -> Dict[str, Any]:
    """Write a clean, edge-aligned rectangle + polygon back onto a room dict."""
    rx, ry, rw, rh = rect
    x0 = round(rx, 3)
    y0 = round(ry, 3)
    x1 = round(rx + rw, 3)
    y1 = round(ry + rh, 3)
    if x1 <= x0:
        x1 = round(x0 + 0.001, 3)
    if y1 <= y0:
        y1 = round(y0 + 0.001, 3)
    w = round(x1 - x0, 3)
    h = round(y1 - y0, 3)
    room["x_m"], room["y_m"] = x0, y0
    room["w_m"], room["h_m"] = w, h
    room["area_m2"] = round(w * h, 2)
    room["polygon_m"] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    room["centroid_m"] = [round(x0 + w / 2.0, 3), round(y0 + h / 2.0, 3)]
    return room


def clean_overlapping_rooms(rooms: List[Dict[str, Any]], length_m: float, width_m: float) -> List[Dict[str, Any]]:
    """Re-fit overlapping detector/review rooms into a clean partition of the footprint.

    Keeps every room (id, role, name, provenance) and preserves the reading
    order of their original positions on the upload.  Non-overlapping reviewed
    plans are returned unchanged.
    """
    if not rooms or not _rooms_have_overlaps(rooms):
        return rooms
    L, W = float(length_m), float(width_m)
    weights = [max(1e-4, float(r.get("area_m2") or (float(r.get("w_m", 0.0)) * float(r.get("h_m", 0.0))))) for r in rooms]
    # Reading order: left-to-right columns on landscape plans, top-to-bottom
    # rows on portrait plans; y in uploaded rooms runs from the top edge.
    def _pos(i: int) -> Tuple[float, float, int]:
        r = rooms[i]
        cx = float(r.get("x_m", 0.0)) + float(r.get("w_m", 0.0)) / 2.0
        cy = float(r.get("y_m", 0.0)) + float(r.get("h_m", 0.0)) / 2.0
        return (cx, cy, i) if L >= W else (cy, cx, i)

    order = sorted(range(len(rooms)), key=_pos)
    rects = _squarify_rects([weights[i] for i in order], 0.0, 0.0, L, W)
    out: List[Optional[Dict[str, Any]]] = [None] * len(rooms)
    for rect, orig_i in zip(rects, order):
        room = dict(rooms[orig_i])
        _apply_partition_rect(room, rect)
        room["boundary_normalised"] = True
        out[orig_i] = room
    return [r for r in out if r is not None]


def _clean_proposed_room_entry(r: Dict[str, Any], idx: int) -> Dict[str, Any]:
    rr = dict(r)
    rr["id"] = f"proposed_room_{idx + 1}"
    rr["source_room_id"] = r.get("id")
    rr["source"] = "proposed"
    rr["zone"] = "primary_habitable" if rr.get("role") in ("living", "bedroom") else "buffer_service"
    return rr


def _build_proposed_rooms_from_existing(
    existing: List[Dict[str, Any]],
    length_m: float,
    width_m: float,
    sun: Dict[str, Any],
    profile: Dict[str, Any],
    material_strategy: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Re-zone the uploaded rooms inside the unchanged footprint.

    Every uploaded room is kept (same name/role and relative size) and placed
    by its thermal role: living/bedroom in the preferred solar band, service
    and store rooms in the buffer band on the opposite side.  If the upload has
    fewer than five rooms, the missing standard programme rooms are added so an
    under-described plan still gets a complete zoning proposal.
    """
    L, W = float(length_m), float(width_m)
    base: List[Dict[str, Any]] = []
    for idx, r in enumerate(existing):
        rr = _clean_proposed_room_entry(r, idx)
        rr["_weight"] = max(0.05, float(r.get("area_m2") or (float(r.get("w_m", 0.0)) * float(r.get("h_m", 0.0)))))
        base.append(rr)
    avg_existing = (sum(r["_weight"] for r in base) / len(base)) if base else (L * W / 5.0)
    present_roles = {r.get("role") for r in base}
    for p in ROOM_PROGRAM:
        if len(base) >= 5:
            break
        if p["role"] in present_roles:
            continue
        rr = {
            "id": "",
            "role": p["role"],
            "name": p["name"],
            "source": "proposed",
            "zone": p["zone"],
            "guidance": p.get("guidance", ""),
        }
        added = _clean_proposed_room_entry(rr, len(base))
        added["_weight"] = max(0.05, avg_existing * (float(p.get("weight", 0.18)) / 0.2))
        base.append(added)
        present_roles.add(p["role"])

    pref = str(sun.get("preferred_side") or "front")
    buf_side = str(sun.get("buffer_side") or {"front": "back", "back": "front", "left": "right", "right": "left"}.get(pref, "back"))
    side_word = {"front": "Front (top)", "back": "Back (bottom)", "left": "Left", "right": "Right"}
    rec_card = str(sun.get("recommended_cardinal") or "").strip()
    pref_note = f"{side_word.get(pref, pref)} band · sun-facing" + (f" ({rec_card})" if rec_card else "")
    buf_note = f"{side_word.get(buf_side, buf_side)} band · buffer side"

    hab = [r for r in base if r["zone"] == "primary_habitable"]
    buf = [r for r in base if r["zone"] != "primary_habitable"]
    rect_by_key: Dict[int, Tuple[float, float, float, float]] = {}

    if hab and buf:
        hab_weight = sum(r["_weight"] for r in hab)
        total_weight = hab_weight + sum(r["_weight"] for r in buf)
        band_frac = min(0.70, max(0.30, hab_weight / total_weight if total_weight > 0 else 0.55))
        if pref in ("front", "back"):
            band_d = W * band_frac
            if pref == "front":
                pref_rect = (0.0, W - band_d, L, band_d)
                buf_rect = (0.0, 0.0, L, W - band_d)
            else:
                pref_rect = (0.0, 0.0, L, band_d)
                buf_rect = (0.0, band_d, L, W - band_d)
            horizontal = True
        else:
            band_w = L * band_frac
            if pref == "right":
                pref_rect = (L - band_w, 0.0, band_w, W)
                buf_rect = (0.0, 0.0, L - band_w, W)
            else:
                pref_rect = (0.0, 0.0, band_w, W)
                buf_rect = (band_w, 0.0, L - band_w, W)
            horizontal = False

        def _order_for_band(group: List[Dict[str, Any]], horizontal_band: bool) -> List[int]:
            ids = list(range(len(group)))
            if horizontal_band:
                # Left-to-right across the facade; rooms without an upload
                # position keep programme order and follow the mapped rooms.
                return sorted(ids, key=lambda i: (
                    group[i].get("x_m") is None, float(group[i].get("x_m") or 0.0),
                    -(float(group[i].get("y_m") or 0.0)), i))
            # For left/right bands keep top-to-bottom visual order: uploaded
            # y runs from the top, proposed y runs from the rear (bottom).
            return sorted(ids, key=lambda i: (
                group[i].get("x_m") is None, -float(group[i].get("y_m") or 0.0),
                float(group[i].get("x_m") or 0.0), i))

        for group, rect, horizontal_band, note in ((hab, pref_rect, horizontal, pref_note),
                                                   (buf, buf_rect, horizontal, buf_note)):
            order = _order_for_band(group, horizontal_band)
            rects = _squarify_rects([group[i]["_weight"] for i in order], *rect)
            for rect_i, local_i in zip(rects, order):
                room = group[local_i]
                _apply_partition_rect(room, rect_i)
                room["zone_note"] = note
                rect_by_key[id(room)] = rect_i
    else:
        # Degenerate upload (all rooms in one zone): keep the cleaned partition.
        weights = [r["_weight"] for r in base]
        rects = _squarify_rects(weights, 0.0, 0.0, L, W)
        for room, rect in zip(base, rects):
            _apply_partition_rect(room, rect)
            room["zone_note"] = pref_note if room["zone"] == "primary_habitable" else buf_note

    guid_map = {p["role"]: p["guidance"] for p in ROOM_PROGRAM}
    out: List[Dict[str, Any]] = []
    for idx, room in enumerate(base):
        room.pop("_weight", None)
        room["guidance"] = guid_map.get(room.get("role", ""), "")
        room.pop("x_norm", None); room.pop("y_norm", None)
        room.pop("w_norm", None); room.pop("h_norm", None)
        room.pop("polygon_norm", None); room.pop("centroid_norm", None)
        out.append(room)
    if material_strategy:
        out = build_room_material_plan(out, L, W, sun, profile, material_strategy)
    return out


def build_proposed_rooms(
    length_m: float,
    width_m: float,
    sun: Dict[str, Any],
    profile: Dict[str, Any],
    material_strategy: Optional[Dict[str, Any]] = None,
    existing_rooms: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Zoned room programme in the unchanged outer footprint.

    With no uploaded rooms this is the standard five-room programme: the
    preferred band (55% of the footprint) sits against the favourable solar
    side and holds the Living Room + Bedroom; the service band against the
    harsh side buffers cold winds or solar heat with Kitchen, Bathroom and
    Store.  When ``existing_rooms`` are supplied, every uploaded room is kept
    and re-placed by the same solar zoning rule (missing standard rooms are
    added only when the upload has fewer than five rooms).  When
    ``material_strategy`` is supplied, each room also carries its sun exposure,
    envelope material summary and property-based thermal rationale.
    """
    if existing_rooms:
        return _build_proposed_rooms_from_existing(
            existing_rooms, length_m, width_m, sun, profile, material_strategy
        )

    preferred = sun["preferred_side"]
    habitable = [p for p in ROOM_PROGRAM if p["zone"] == "primary_habitable"]
    services = [p for p in ROOM_PROGRAM if p["zone"] == "buffer_service"]
    band_frac = 0.55
    rooms: List[Dict[str, Any]] = []
    idx = 0

    if preferred in ("front", "back"):
        band_d = width_m * band_frac
        pref_y = width_m - band_d if preferred == "front" else 0.0
        buf_y = 0.0 if preferred == "front" else band_d
        pref_note = f"{'front' if preferred == 'front' else 'rear'} band facing the favourable solar side"
        buf_note = f"{'front' if preferred == 'front' else 'rear'} band on the buffer (opposite) side"
        for prog, x, w in _split_axis([(p, p["preferred_band_share"]) for p in habitable], length_m, 0.0):
            rooms.append(_rect_room(idx, prog, "proposed", x, pref_y, w, band_d, pref_note))
            idx += 1
        for prog, x, w in _split_axis([(p, p["preferred_band_share"]) for p in services], length_m, 0.0):
            rooms.append(_rect_room(idx, prog, "proposed", x, buf_y, w, width_m - band_d, buf_note))
            idx += 1
    else:
        band_w = length_m * band_frac
        pref_x = length_m - band_w if preferred == "right" else 0.0
        buf_x = 0.0 if preferred == "right" else band_w
        pref_note = f"{'right' if preferred == 'right' else 'left'} band facing the favourable solar side"
        buf_note = f"{'right' if preferred == 'right' else 'left'} band on the buffer (opposite) side"
        for prog, y, d in _split_axis([(p, p["preferred_band_share"]) for p in habitable], width_m, 0.0):
            rooms.append(_rect_room(idx, prog, "proposed", pref_x, y, band_w, d, pref_note))
            idx += 1
        for prog, y, d in _split_axis([(p, p["preferred_band_share"]) for p in services], width_m, 0.0):
            rooms.append(_rect_room(idx, prog, "proposed", buf_x, y, length_m - band_w, d, buf_note))
            idx += 1

    # Attach rationale + program guidance to every proposed room.
    guid_map = {p["role"]: p["guidance"] for p in ROOM_PROGRAM}
    for r in rooms:
        r["zone"] = next(p["zone"] for p in ROOM_PROGRAM if p["role"] == r["role"])
        r["guidance"] = guid_map.get(r["role"], "")
    if material_strategy:
        rooms = build_room_material_plan(rooms, length_m, width_m, sun, profile, material_strategy)
    return rooms


def build_modified_design(design: Any, profile: Dict[str, Any], material_strategy: Dict[str, Any]) -> Any:
    from .models import ShelterDesign

    d = design.model_dump()
    d["id"] = f"{design.id}_optimized"
    d["name"] = f"{design.name} (Climate-Optimized)"
    d["wall_material_id"] = material_strategy["recommended"]["wall"]["material_id"]
    d["roof_material_id"] = material_strategy["recommended"]["roof"]["material_id"]
    d["insulation_id"] = material_strategy["recommended"]["insulation"]["material_id"]
    d["glazing_id"] = material_strategy["recommended"]["glazing"]["material_id"]
    d["orientation_deg"] = float(material_strategy["orientation"]["recommended_deg"])
    adv = d.setdefault("advanced_settings", {})
    # The simulation must use the selected material's own database properties
    # (solar absorptance alpha and thermal absorptance/emissivity epsilon), so the
    # modified design carries no override that could contradict the chosen wall.
    if adv.get("solar_absorptance_override") is not None:
        adv["solar_absorptance_override_removed"] = adv.get("solar_absorptance_override")
        adv["solar_absorptance_override"] = None
    adv["infiltration_rate_ach"] = min(float(adv.get("infiltration_rate_ach", 1.0)), float(material_strategy["infiltration_rate_ach"]))
    return ShelterDesign(**d)


def build_layout_plan(
    design: Any,
    climate: Dict[str, Any],
    materials_catalog: Optional[Dict[str, Any]] = None,
    detected_rooms: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Phase 2+3 bundle: climate profile, sun study, room strategy, material strategy."""
    L, W = float(design.length_m), float(design.width_m)
    profile = classify_climate(climate)
    sun = analyse_sun(climate, design)
    material_strategy = build_material_strategy(design, climate, sun, materials_catalog)
    modified_design = build_modified_design(design, profile, material_strategy)

    existing_rooms = normalise_reviewed_rooms(detected_rooms, L, W)
    existing_rooms = ensure_program_rooms(existing_rooms, L, W)
    existing_overlaps_cleaned = bool(_rooms_have_overlaps(existing_rooms))
    if existing_overlaps_cleaned:
        existing_rooms = clean_overlapping_rooms(existing_rooms, L, W)
    proposed_rooms = build_proposed_rooms(
        L, W, sun, profile, material_strategy,
        existing_rooms=existing_rooms if detected_rooms else None,
    )

    modifications: List[str] = []
    if detected_rooms:
        if existing_overlaps_cleaned:
            modifications.append(
                f"Retained all {len(existing_rooms)} rooms from the uploaded floor plan; overlapping detector boxes were re-fitted into clean, non-overlapping boundaries inside the same outer footprint."
            )
        else:
            modifications.append(
                "Retained the uploaded floor plan's outer footprint; interior room assignments are reviewed against the solar zoning below."
            )
    else:
        modifications.append(
            "No interior rooms were supplied from the upload, so the existing plan is evaluated as a single undivided "
            "open envelope and the proposal introduces the solar-zoned room programme inside the same outer footprint."
        )

    def _band_names(zone: str) -> str:
        counts: Dict[str, int] = {}
        for rr in proposed_rooms:
            if rr.get("zone") != zone:
                continue
            nm = str(rr.get("name") or rr.get("role") or "Room")
            counts[nm] = counts.get(nm, 0) + 1
        parts = [nm if c == 1 else f"{nm} x{c}" for nm, c in counts.items()]
        if not parts:
            return "Habitable rooms" if zone == "primary_habitable" else "Service rooms"
        return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]

    hab_names = _band_names("primary_habitable")
    buf_names = _band_names("buffer_service")
    modifications.append(
        f"{hab_names} are grouped in the {sun['preferred_side']} band facing the favourable solar side "
        f"({sun['preferred_side']} azimuth {round(float(sun['facade_sides'][sun['preferred_side']]['azimuth_deg']),1)} deg)."
    )
    buffer_reason = (
        "absorb cold winds before they reach habitable rooms"
        if profile["is_cold"]
        else "buffer hot winds and solar heat before they reach habitable rooms"
        if profile["is_hot"]
        else "buffer seasonal heat and cold while acting as an entrance air-lock"
    )
    modifications.append(
        f"{buf_names} form a service buffer on the {sun['buffer_side']} side to {buffer_reason}."
    )
    if float(design.orientation_deg) % 360.0 != float(sun["recommended_orientation_deg"]):
        modifications.append(
            f"Re-orient the main glazed facade from {float(design.orientation_deg):.0f} deg to {sun['recommended_orientation_deg']:.0f} deg (due {sun['recommended_cardinal']}) on the {sun['preferred_side']} band for {profile['climate_class']} conditions."
        )
    rec = material_strategy.get("recommended") or {}
    if rec:
        mod_parts = []
        for layer in ("wall", "roof", "insulation", "glazing"):
            sel = (material_strategy.get("selection_basis", {}).get("layers") or {}).get(layer) or {}
            m = rec.get(layer) or {}
            verb = "keep" if sel.get("kept_existing") else "switch to"
            mod_parts.append(f"{verb} {_short_name(m.get('name'))} ({layer})")
        modifications.append(
            "Envelope materials selected by verified-property scoring: " + "; ".join(mod_parts)
            + f". The modified Elmer run uses each selected material's own database properties "
              f"(wall α = {_prop_txt(rec.get('wall', {}).get('solar_absorptance'), 2)}, "
              f"ε = {_prop_txt(rec.get('wall', {}).get('thermal_absorptance'), 2)}); no separate solar-absorptance override is applied."
        )
    modifications.append("Outer footprint dimensions (length x width x height) are unchanged, so the proposal stays within the surveyed plot.")

    return {
        "footprint": {"length_m": L, "width_m": W, "area_m2": round(L * W, 2), "note": "Outer footprint kept identical between existing and modified plans."},
        "climate_profile": profile,
        "sun_analysis": sun,
        "material_strategy": material_strategy,
        "existing_rooms": existing_rooms,
        "proposed_rooms": proposed_rooms,
        "existing_room_count": len(existing_rooms),
        "proposed_room_count": len(proposed_rooms),
        "existing_rooms_program": _program_summary(existing_rooms),
        "proposed_rooms_program": _program_summary(proposed_rooms),
        "room_guidance": [
            {"role": p["role"], "name": p["name"], "zone": p["zone"], "guidance": p["guidance"]}
            for p in ROOM_PROGRAM
        ],
        "modifications": modifications,
        "modified_design": modified_design.model_dump(mode="json"),
    }


def _program_summary(rooms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in rooms:
        out.append({
            "id": r["id"], "role": r["role"], "name": r["name"],
            "area_m2": r["area_m2"], "zone": r.get("zone", ""),
            "x_m": r["x_m"], "y_m": r["y_m"], "w_m": r["w_m"], "h_m": r["h_m"],
        })
    return out
