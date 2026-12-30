"""Shared parsing helpers for the CubiCasa5K floor-plan dataset.

CubiCasa5K (https://github.com/cubicasa/cubicasa5k) ships 5,000 real floor
plans.  Each plan folder contains rasterised floor plans (``F1_scaled.png`` /
``F1_original.png``) and ``model.svg`` with dense polygon annotations:

* ``<g id="Wall" class="Wall External">`` (walls, including windows/doors as
  nested groups in the same wall band)
* ``<g id="Door" class="Door Swing ...">``
* ``<g id="Window" class="Window Regular">``
* ``<g class="Space Bedroom">`` / ``<g class="Space LivingRoom">`` etc.
  (83 CubiCasa room categories, including ``Outdoor`` / ``StairWell``)
* ``<g class="Stairs">`` / ``Flight`` / ``Winding`` stair geometry (when
  present in newer annotations; older plans use ``Space StairWell``)

The helpers here only *read* the upstream data (no upstream code is copied).
Licence: CubiCasa5K is released for non-commercial use (CC BY-NC 4.0 per the
GitHub LICENSE / CC BY-NC-SA 4.0 per Zenodo metadata).  Attribution belongs to
Kalervo et al., "CubiCasa5K: A Dataset and an Improved Multi-Task Model for
Floorplan Image Analysis" (2019).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Fixed AASHRAY YOLO class order - must match floorplan_ai.py / dataset.yaml.
CLASS_NAMES: List[str] = ["wall", "door", "window", "room", "dimension", "stair"]
CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

SPLIT_NAMES: Tuple[str, str, str] = ("train", "val", "test")

# Space types that are not enclosed rooms.
NON_ROOM_SPACE_TYPES = {"Outdoor", "Background", "Wall", "Railing", "Stairs"}
# Space types excluded from the VLM "rooms" answer (no meaningful room to name).
VLM_EXCLUDED_ROOM_TYPES = NON_ROOM_SPACE_TYPES | {"StairWell", "Undefined"}
# Space types excluded from the YOLO "room" class (stairwell is mapped to stair).
YOLO_EXCLUDED_ROOM_TYPES = NON_ROOM_SPACE_TYPES | {"StairWell"}

# CubiCasa room category -> AASHRAY schema role (living|bedroom|kitchen|bathroom|store|other).
_ROOM_ROLE_OVERRIDES: Dict[str, str] = {
    "LivingRoom": "living", "Lounge": "living", "Den": "living", "Hall": "living",
    "HallWay": "living", "Entry": "living", "DraughtLobby": "living", "Reception": "living",
    "Conservatory": "living", "SunRoom": "living", "Loft": "living", "RecreationRoom": "living",
    "MediaRoom": "living", "Alcove": "living", "Nook": "living", "Bar": "living",
    "Bedroom": "bedroom",
    "Kitchen": "kitchen", "Dining": "kitchen", "EatingArea": "kitchen", "ServingArea": "kitchen",
    "Bath": "bathroom", "Sauna": "bathroom", "HotTub": "bathroom",
    "Storage": "store", "Closet": "store", "Pantry": "store", "Utility": "store",
    "Garage": "store", "CarPort": "store", "Basement": "store", "Attic": "store",
    "TechnicalRoom": "store", "ServiceRoom": "store", "Garbage": "store",
}

# CubiCasa room category -> natural display name used in VLM answers.
_ROOM_DISPLAY_OVERRIDES: Dict[str, str] = {
    "LivingRoom": "Living Room",
    "HallWay": "Hallway",
    "DraughtLobby": "Lobby",
    "Dining": "Dining Room",
    "EatingArea": "Dining Area",
    "Bath": "Bathroom",
    "CarPort": "Carport",
    "HotTub": "Hot Tub",
    "Sauna": "Sauna",
    "WC": "WC",
    "Closet": "Closet",
    "Storage": "Storage",
    "Entry": "Entry",
    "Kitchen": "Kitchen",
    "Bedroom": "Bedroom",
    "OpenToBelow": "Open To Below",
    "Below150cm": "Low Headroom Area",
    "TechnicalRoom": "Technical Room",
    "ServiceRoom": "Service Room",
    "DressingRoom": "Dressing Room",
    "ExerciseRoom": "Exercise Room",
    "RecreationRoom": "Recreation Room",
    "ConferenceRoom": "Conference Room",
    "MeetingRoom": "Meeting Room",
    "MediaRoom": "Media Room",
    "RetailSpace": "Retail Space",
    "SwimmingPool": "Swimming Pool",
    "UserDefined": "User Defined Room",
    "Sanctuary": "Sanctuary",
    "ServingArea": "Serving Area",
    "Utility": "Utility Room",
    "Undefined": "Room",
}

_WORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
_TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")


# ---------------------------------------------------------------------------
# Dataset root / split discovery
# ---------------------------------------------------------------------------

def _looks_like_root(path: Path) -> bool:
    try:
        return path.is_dir() and any(path.glob("*/*/model.svg"))
    except OSError:
        return False


def find_dataset_root(raw: Path | str) -> Path:
    """Locates the extracted CubiCasa5K root containing ``<category>/<id>/model.svg``."""
    raw_path = Path(raw).expanduser().resolve()
    if not raw_path.exists():
        raise FileNotFoundError(f"CubiCasa5K path does not exist: {raw_path}")
    direct = [raw_path, raw_path / "cubicasa5k", raw_path / "CubiCasa5K", raw_path / "CubiCasa5k"]
    for cand in direct:
        if _looks_like_root(cand):
            return cand
    # Bounded breadth-first search for Kaggle/Zenodo layouts with extra nesting.
    frontier = [(raw_path, 0)]
    seen = set()
    while frontier:
        cur, depth = frontier.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        if _looks_like_root(cur):
            return cur
        if depth >= 4:
            continue
        try:
            children = [p for p in cur.iterdir() if p.is_dir() and not p.name.startswith(".")]
        except OSError:
            continue
        # Skip obvious archive/parts/virtual-env directories first.
        children.sort(key=lambda p: (p.name.lower() in {"__macosx", ".parts"}, p.name))
        frontier.extend((child, depth + 1) for child in children[:40])
    raise FileNotFoundError(
        f"Could not find CubiCasa5K floor-plan folders (category/id/model.svg) under {raw_path}. "
        "Extract cubicasa5k.zip first (python backend/training/download_cubicasa5k.py --dest ...)."
    )


def default_raw_dir() -> Path:
    env = os.environ.get("CUBICASA5K_DIR")
    if env:
        return Path(env)
    if os.name == "nt" and Path("D:/").exists():
        return Path("D:/datasets/cubicasa5k")
    return Path.home() / "datasets" / "cubicasa5k"


@dataclass(frozen=True)
class Sample:
    folder: str          # relative posix folder, e.g. "high_quality/1245"
    split: str           # train | val | test
    category: str        # e.g. "high_quality"
    svg_path: Path
    image_path: Path

    @property
    def sample_id(self) -> str:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", self.folder).strip("_")
        return f"cub_{slug}"

    @property
    def group(self) -> str:
        return self.category


def load_split_map(root: Path) -> Dict[str, str]:
    """Reads the upstream train.txt / val.txt / test.txt folder lists."""
    mapping: Dict[str, str] = {}
    for split in SPLIT_NAMES:
        txt = root / f"{split}.txt"
        if not txt.exists():
            continue
        try:
            lines = txt.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            folder = line.strip().strip("/").replace("\\", "/")
            if not folder:
                continue
            if folder.startswith(root.name + "/"):
                folder = folder[len(root.name) + 1:]
            # Some mirrors prefix the path with an extra top-level directory.
            parts = folder.split("/")
            if not (root / folder / "model.svg").exists():
                for start in range(1, len(parts)):
                    sub = "/".join(parts[start:])
                    if (root / sub / "model.svg").exists():
                        folder = sub
                        break
            if (root / folder / "model.svg").exists():
                mapping.setdefault(folder, split)
    return mapping


def _fallback_split(folder: str) -> str:
    digest = hashlib.sha1(folder.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def discover_samples(root: Path, splits: Optional[Sequence[str]] = None) -> List[Sample]:
    """Returns sorted CubiCasa5K samples with split assignment."""
    root = find_dataset_root(root)
    split_map = load_split_map(root)
    wanted = set(splits) if splits else set(SPLIT_NAMES)
    samples: List[Sample] = []
    for svg in sorted(root.glob("*/*/model.svg")):
        folder = svg.parent.relative_to(root).as_posix()
        split = split_map.get(folder) or _fallback_split(folder)
        if split not in wanted:
            continue
        img = svg.parent / "F1_scaled.png"
        if not img.exists():
            img = svg.parent / "F1_original.png"
        if not img.exists():
            continue
        category = folder.split("/")[0]
        samples.append(Sample(folder=folder, split=split, category=category, svg_path=svg, image_path=img))
    return samples


def subsample_evenly(samples: Sequence[Sample], max_n: Optional[int]) -> List[Sample]:
    """Deterministic, category-balanced subset (for smoke runs or quick experiments)."""
    if not max_n or max_n <= 0 or len(samples) <= max_n:
        return sorted(samples, key=lambda s: s.folder)
    by_group: Dict[str, List[Sample]] = {}
    for s in sorted(samples, key=lambda x: x.folder):
        by_group.setdefault(s.group, []).append(s)
    groups = sorted(by_group)
    # Per-category evenly spaced candidate stream (at most max_n entries each).
    streams: Dict[str, List[Sample]] = {}
    for g in groups:
        arr = by_group[g]
        if len(arr) > max_n:
            if max_n == 1:
                idxs = [0]
            else:
                idxs = sorted({int(round(i * (len(arr) - 1) / (max_n - 1))) for i in range(max_n)})
            streams[g] = [arr[i] for i in idxs]
        else:
            streams[g] = list(arr)
    picked: List[Sample] = []
    pointers = {g: 0 for g in groups}
    while len(picked) < max_n:
        progressed = False
        for g in groups:
            pos = pointers[g]
            if pos >= len(streams[g]):
                continue
            picked.append(streams[g][pos])
            pointers[g] = pos + 1
            progressed = True
            if len(picked) >= max_n:
                break
        if not progressed:
            break
    return sorted(picked, key=lambda s: s.folder)


# ---------------------------------------------------------------------------
# SVG parsing
# ---------------------------------------------------------------------------

def _local(tag: Any) -> str:
    return str(tag).split("}")[-1]


# Group classes that carry drawable CubiCasa annotations (used to skip empty floors).
_GEOMETRY_CLASSES = {"Wall", "Door", "Window", "Space", "Stairs", "Flight", "Winding"}
_GEOMETRY_IDS = {"Wall", "Door", "Window", "Stairs"}


def _mat_identity() -> Tuple[float, float, float, float, float, float]:
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mat_mul(
    m1: Tuple[float, float, float, float, float, float],
    m2: Tuple[float, float, float, float, float, float],
) -> Tuple[float, float, float, float, float, float]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _mat_apply(m: Tuple[float, float, float, float, float, float], x: float, y: float) -> Tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _parse_transform(value: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    if not value:
        return _mat_identity()
    acc = _mat_identity()
    for name, args_raw in _TRANSFORM_RE.findall(value):
        nums = [float(v) for v in _NUM_RE.findall(args_raw)]
        if name == "matrix" and len(nums) >= 6:
            t = (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
        elif name == "translate" and nums:
            t = (1.0, 0.0, 0.0, 1.0, nums[0], nums[1] if len(nums) > 1 else 0.0)
        elif name == "scale" and nums:
            sx = nums[0]
            sy = nums[1] if len(nums) > 1 else sx
            t = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif name == "rotate" and nums:
            ang = math.radians(nums[0])
            ca, sa = math.cos(ang), math.sin(ang)
            t = (ca, sa, -sa, ca, 0.0, 0.0)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                t = _mat_mul(_mat_mul((1.0, 0.0, 0.0, 1.0, cx, cy), t), (1.0, 0.0, 0.0, 1.0, -cx, -cy))
        elif name in ("skewX", "skewY") and nums:
            k = math.tan(math.radians(nums[0]))
            t = (1.0, k, 0.0, 1.0, 0.0, 0.0) if name == "skewX" else (1.0, 0.0, k, 1.0, 0.0, 0.0)
        else:
            continue
        acc = _mat_mul(acc, t)
    return acc


def _parse_viewbox(root: ET.Element) -> Tuple[float, float, float, float]:
    vb = root.get("viewBox")
    if vb:
        nums = [float(v) for v in _NUM_RE.findall(vb)]
        if len(nums) == 4 and nums[2] > 0 and nums[3] > 0:
            return nums[0], nums[1], nums[2], nums[3]
    def _dim(name: str) -> float:
        raw = root.get(name) or ""
        nums = _NUM_RE.findall(raw)
        return float(nums[0]) if nums else 0.0
    w, h = _dim("width"), _dim("height")
    if w > 0 and h > 0:
        return 0.0, 0.0, w, h
    raise ValueError("SVG has neither viewBox nor width/height")


@dataclass
class Poly:
    points: List[Tuple[float, float]]  # pixel coordinates in the F1_scaled.png raster (raw SVG space)
    box_norm: List[float]              # clipped normalized [x1, y1, x2, y2] w.r.t. raster width/height


@dataclass
class ElementItem:
    class_name: str
    subtype: str
    polys: List[Poly]


@dataclass
class SpaceItem:
    subtype: str          # CubiCasa room type, e.g. "LivingRoom" / "Outdoor" / "StairWell"
    qualifier: str        # extra class tokens, e.g. "Lobby" / "WalkIn"
    class_name: str
    poly: Poly


@dataclass
class ParsedFloorplan:
    width: float
    height: float
    floor_count: int
    walls: List[ElementItem] = field(default_factory=list)
    doors: List[ElementItem] = field(default_factory=list)
    windows: List[ElementItem] = field(default_factory=list)
    spaces: List[SpaceItem] = field(default_factory=list)
    stair_polys: List[Poly] = field(default_factory=list)
    fixture_classes: List[str] = field(default_factory=list)
    class_counts: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _points_from_polygon(poly_el: ET.Element) -> List[Tuple[float, float]]:
    raw = poly_el.get("points") or ""
    nums = [float(v) for v in _NUM_RE.findall(raw)]
    if len(nums) < 6:
        return []
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def _make_poly(
    points_px: Sequence[Tuple[float, float]],
    canvas_w: float,
    canvas_h: float,
) -> Optional[Poly]:
    """Builds a polygon normalized against the raster canvas.

    CubiCasa5K SVG coordinates are raw pixels of ``F1_scaled.png`` (upstream
    ``House`` rasterises polygon points directly into the image-sized grid and
    clips to it); the SVG ``viewBox``/``width``/``height`` attributes are stale
    upload metadata and do NOT describe the raster aspect.  Normalisation
    therefore always uses the raster size, never the viewBox.
    """
    if canvas_w <= 0 or canvas_h <= 0:
        return None
    pts: List[Tuple[float, float]] = []
    xs: List[float] = []
    ys: List[float] = []
    for x, y in points_px:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        pts.append((float(x), float(y)))
        xs.append(float(x))
        ys.append(float(y))
    if len(pts) < 3:
        return None
    x1, x2 = max(0.0, min(xs)), min(canvas_w, max(xs))
    y1, y2 = max(0.0, min(ys)), min(canvas_h, max(ys))
    if x2 - x1 <= 1e-9 or y2 - y1 <= 1e-9:
        return None
    box = [round(x1 / canvas_w, 6), round(y1 / canvas_h, 6), round(x2 / canvas_w, 6), round(y2 / canvas_h, 6)]
    box = [min(1.0, max(0.0, v)) for v in box]
    return Poly(points=pts, box_norm=box)


def _has_geometry(el: ET.Element) -> bool:
    for node in el.iter():
        if node is el or _local(node.tag) != "g":
            continue
        tokens = (node.get("class") or "").split()
        if tokens and tokens[0] in _GEOMETRY_CLASSES:
            return True
        if (node.get("id") or "") in _GEOMETRY_IDS:
            return True
    return False


def _select_floor(root: ET.Element) -> Tuple[ET.Element, int, List[ET.Element]]:
    """Selects the Floor-1 annotation group (falls back to first non-empty floor)."""
    floors: List[ET.Element] = []
    for el in root.iter():
        if _local(el.tag) != "g":
            continue
        tokens = (el.get("class") or "").split()
        if "Floorplan" in tokens:
            floors.append(el)
    if not floors:
        return root, 1, [root]
    floor1: Optional[ET.Element] = None
    for el in floors:
        tokens = (el.get("class") or "").split()
        if "Floor-1" in tokens or el.get("id") == "Floor-1":
            floor1 = el
            break
    if floor1 is not None and _has_geometry(floor1):
        return floor1, len(floors), floors
    # Rare release quirk: Floor-1 is an empty self-closing placeholder while
    # the annotated geometry lives in another floor group.
    if floor1 is not None:
        for el in floors:
            if el is not floor1 and _has_geometry(el):
                return el, len(floors), floors
        return floor1, len(floors), floors
    for el in floors:
        if _has_geometry(el):
            return el, len(floors), floors
    return floors[0], len(floors), floors


def parse_svg(svg_path: Path | str, image_size: Optional[Sequence[float]] = None) -> ParsedFloorplan:
    """Parses a CubiCasa5K ``model.svg`` into normalized geometry for the first floor.

    ``image_size`` is ``(width, height)`` of the paired ``F1_scaled.png``.  Pass
    it whenever available (the converters always do): CubiCasa5K annotation
    coordinates are raw pixels of that raster, so normalisation by the viewBox
    would misplace boxes on the ~88% of plans whose SVG canvas aspect differs
    from the image.  Without ``image_size`` the viewBox is used as a fallback
    for synthetic/unit-test SVGs.
    """
    svg_path = Path(svg_path)
    tree = ET.parse(svg_path)
    root = tree.getroot()
    vb_x, vb_y, vb_w, vb_h = _parse_viewbox(root)
    if image_size is not None and len(image_size) >= 2 and float(image_size[0]) > 0 and float(image_size[1]) > 0:
        canvas_w, canvas_h = float(image_size[0]), float(image_size[1])
    else:
        canvas_w, canvas_h = vb_w, vb_h
    active_floor, floor_count, _floors = _select_floor(root)

    # Ancestor chain so transforms above/on the selected Floorplan are honoured.
    parent_map: Dict[ET.Element, ET.Element] = {child: parent for parent in root.iter() for child in parent}
    chain: List[ET.Element] = []
    cur: Optional[ET.Element] = active_floor
    while cur is not None:
        chain.append(cur)
        cur = parent_map.get(cur)
    chain.reverse()
    base_mat = _mat_identity()
    # Accumulate transforms of strict ancestors only; _walk applies active_floor's own transform.
    for el in chain[:-1]:
        base_mat = _mat_mul(base_mat, _parse_transform(el.get("transform")))

    parsed = ParsedFloorplan(width=canvas_w, height=canvas_h, floor_count=max(1, floor_count))

    def _own_polys(el: ET.Element, mat_here: Tuple[float, float, float, float, float, float]) -> List[Poly]:
        out: List[Poly] = []
        for child in el:
            if _local(child.tag) != "polygon":
                continue
            poly_mat = _mat_mul(mat_here, _parse_transform(child.get("transform")))
            pts = _points_from_polygon(child)
            if not pts:
                continue
            pts_px = [_mat_apply(poly_mat, x, y) for x, y in pts]
            poly = _make_poly(pts_px, canvas_w, canvas_h)
            if poly is not None:
                out.append(poly)
        return out

    def _walk(el: ET.Element, parent_mat: Tuple[float, float, float, float, float, float]) -> None:
        tag = _local(el.tag)
        if tag != "g":
            return
        mat_here = _mat_mul(parent_mat, _parse_transform(el.get("transform")))
        cls = " ".join((el.get("class") or "").split())
        tokens = cls.split()
        first = tokens[0] if tokens else ""
        id_attr = el.get("id") or ""
        subtype = " ".join(tokens[1:]) if len(tokens) > 1 else ""
        parsed.class_counts[first or (f"id:{id_attr}" if id_attr else "g")] = (
            parsed.class_counts.get(first or (f"id:{id_attr}" if id_attr else "g"), 0) + 1
        )

        if first == "FixedFurniture" or first == "FixedFurnitureSet":
            if cls not in parsed.fixture_classes:
                parsed.fixture_classes.append(cls)
        elif first == "Wall" or id_attr == "Wall":
            polys = _own_polys(el, mat_here)
            if polys:
                parsed.walls.append(ElementItem(cls, subtype, polys))
        elif first == "Door" or id_attr == "Door":
            polys = _own_polys(el, mat_here)
            if polys:
                parsed.doors.append(ElementItem(cls, subtype, polys))
        elif first == "Window" or id_attr == "Window":
            polys = _own_polys(el, mat_here)
            if polys:
                parsed.windows.append(ElementItem(cls, subtype, polys))
        elif first == "Space":
            room_type = tokens[1] if len(tokens) > 1 else "Undefined"
            qualifier = " ".join(tokens[2:]) if len(tokens) > 2 else ""
            polys = _own_polys(el, mat_here)
            if polys:
                parsed.spaces.append(SpaceItem(subtype=room_type, qualifier=qualifier, class_name=cls, poly=polys[0]))
        elif first in ("Stairs", "Flight", "Winding") or id_attr == "Stairs":
            parsed.stair_polys.extend(_own_polys(el, mat_here))
        elif first.startswith("Stair") and first not in ("Stairs",):
            # Defensive: catch e.g. "Stair Flight" style classes.
            if any(tok in ("Stairs", "Flight", "Winding") for tok in tokens):
                parsed.stair_polys.extend(_own_polys(el, mat_here))

        # Descend into all group children (walls contain nested window/door groups;
        # spaces contain hidden dimension groups which are ignored).
        for child in el:
            if _local(child.tag) == "g":
                _walk(child, mat_here)

    _walk(active_floor, base_mat)
    return parsed


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def dedupe_boxes(boxes: Iterable[Sequence[float]], iou_threshold: float = 0.9) -> List[List[float]]:
    kept: List[List[float]] = []
    for box in boxes:
        b = [float(v) for v in box]
        if any(box_iou(b, k) >= iou_threshold for k in kept):
            continue
        kept.append(b)
    return kept


def box_center_norm(box: Sequence[float]) -> Tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def envelope_box(parsed: ParsedFloorplan) -> Optional[List[float]]:
    boxes = [s.poly.box_norm for s in parsed.spaces if s.subtype != "Outdoor"]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def nearest_side(box: Sequence[float], env: Sequence[float]) -> str:
    cx, cy = box_center_norm(box)
    distances = {
        "top": abs(cy - env[1]),
        "right": abs(env[2] - cx),
        "bottom": abs(env[3] - cy),
        "left": abs(cx - env[0]),
    }
    return min(distances, key=lambda k: (distances[k], ["top", "right", "bottom", "left"].index(k)))


def yolo_boxes_for_classes(
    parsed: ParsedFloorplan,
    min_side: float = 0.003,
    min_area: float = 2e-5,
) -> Dict[str, List[List[float]]]:
    """Maps parsed CubiCasa geometry to AASHRAY's six YOLO classes.

    ``dimension`` is always empty for CubiCasa5K (its SVG annotations contain no
    visible dimension callouts in the raster; synthetic AASHRAY plans fill that
    class when the hybrid dataset is built).
    """
    def _filter(polys: Iterable[Poly]) -> List[List[float]]:
        out: List[List[float]] = []
        for p in polys:
            b = p.box_norm
            w, h = b[2] - b[0], b[3] - b[1]
            if w < min_side or h < min_side or w * h < min_area:
                continue
            out.append(list(b))
        return dedupe_boxes(out, iou_threshold=0.9)

    walls = _filter(p for item in parsed.walls for p in item.polys)
    doors = _filter(p for item in parsed.doors for p in item.polys)
    windows = _filter(p for item in parsed.windows for p in item.polys)
    rooms = _filter(
        s.poly for s in parsed.spaces
        if s.subtype not in YOLO_EXCLUDED_ROOM_TYPES
    )
    stairs = _filter(
        list(parsed.stair_polys)
        + [s.poly for s in parsed.spaces if s.subtype == "StairWell"]
    )
    return {
        "wall": walls,
        "door": doors,
        "window": windows,
        "room": rooms,
        "dimension": [],
        "stair": stairs,
    }


# ---------------------------------------------------------------------------
# VLM target construction
# ---------------------------------------------------------------------------

def display_room_name(raw_type: str, qualifier: str = "") -> str:
    if raw_type == "Closet" and "WalkIn" in qualifier:
        return "Walk-in Closet"
    if raw_type in _ROOM_DISPLAY_OVERRIDES:
        return _ROOM_DISPLAY_OVERRIDES[raw_type]
    words = _WORD_RE.findall(raw_type or "")
    return " ".join(words) if words else "Room"


def role_for_room(raw_type: str, display_name: str = "") -> str:
    if raw_type in _ROOM_ROLE_OVERRIDES:
        return _ROOM_ROLE_OVERRIDES[raw_type]
    text = f"{display_name} {raw_type}".lower()
    for key, role in (
        ("living", "living"), ("lounge", "living"), ("hall", "living"), ("entry", "living"),
        ("bedroom", "bedroom"), ("bed room", "bedroom"),
        ("kitchen", "kitchen"), ("dining", "kitchen"),
        ("bath", "bathroom"), ("toilet", "bathroom"), ("wc", "bathroom"), ("sauna", "bathroom"),
        ("shower", "bathroom"), ("washroom", "bathroom"),
        ("storage", "store"), ("store", "store"), ("closet", "store"), ("pantry", "store"),
        ("utility", "store"), ("garage", "store"), ("carport", "store"), ("basement", "store"),
    ):
        if key in text:
            return role
    return "other"


def _poly_pixels(poly: Poly) -> List[Tuple[float, float]]:
    return poly.points


def _raster_mask(parsed: ParsedFloorplan, scale: float) -> Any:
    """Binary mask of enclosed indoor space polygons (excludes Outdoor)."""
    import numpy as np
    import cv2

    h = max(1, int(math.ceil(parsed.height * scale)))
    w = max(1, int(math.ceil(parsed.width * scale)))
    mask = np.zeros((h, w), dtype=np.uint8)
    for space in parsed.spaces:
        if space.subtype in ("Outdoor", "Background"):
            continue
        pts = np.array(
            [[int(round(x * scale)), int(round(y * scale))] for x, y in space.poly.points],
            dtype=np.int32,
        )
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 1)
    # Close tiny 1-2 px gaps at room boundaries.
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def classify_doors(
    parsed: ParsedFloorplan,
    scale: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Classifies each door as ``exterior`` (entrance-like) or ``interior``.

    A door is exterior when the room mask exists on exactly one side of the
    door's short axis.  This is a geometric heuristic (CubiCasa5K has no
    explicit "entrance" category); it is documented in the VLM answer's
    ``uncertainties``.
    """
    import numpy as np

    if scale is None:
        scale = min(1.0, 768.0 / max(parsed.width, parsed.height, 1.0))
    mask = _raster_mask(parsed, scale)
    h, w = mask.shape
    env = envelope_box(parsed)
    results: List[Dict[str, Any]] = []
    for door in parsed.doors:
        for poly in door.polys:
            pts = np.array(poly.points, dtype=np.float64)
            if len(pts) < 3:
                continue
            center = pts.mean(axis=0)
            centered = pts - center
            cov = np.cov(centered.T) if len(pts) > 2 else np.eye(2)
            try:
                eigvals, eigvecs = np.linalg.eigh(cov)
                long_axis = eigvecs[:, int(np.argmax(eigvals))]
            except Exception:
                long_axis = np.array([1.0, 0.0])
            long_axis = long_axis / (np.linalg.norm(long_axis) or 1.0)
            normal = np.array([-long_axis[1], long_axis[0]])
            proj_n = centered @ normal
            thickness = float(proj_n.max() - proj_n.min())
            half_t = thickness / 2.0
            offsets = sorted({
                half_t + max(3.0, 0.3 * thickness),
                half_t + max(6.0, 0.8 * thickness),
                half_t + max(10.0, 1.6 * thickness),
            })

            def _has_room(sign: float) -> bool:
                for off in offsets:
                    for lateral in (-0.15, 0.0, 0.15):
                        p = center + normal * sign * off + long_axis * lateral * thickness
                        px = int(round((p[0] - 0.0) * scale))
                        py = int(round((p[1] - 0.0) * scale))
                        if 0 <= py < h and 0 <= px < w and mask[py, px]:
                            return True
                return False

            side_pos = _has_room(1.0)
            side_neg = _has_room(-1.0)
            if side_pos == side_neg:
                kind = "interior" if side_pos else "unknown"
            else:
                kind = "exterior"
            side = nearest_side(poly.box_norm, env) if env else "unknown"
            results.append({
                "kind": kind,
                "side": side,
                "box_norm": list(poly.box_norm),
                "class_name": door.class_name,
                "type": door.subtype,
            })
    results.sort(key=lambda d: (round(box_center_norm(d["box_norm"])[1], 3), round(box_center_norm(d["box_norm"])[0], 3)))
    return results


def window_side_summary(parsed: ParsedFloorplan) -> Tuple[int, List[str], Dict[str, int]]:
    env = envelope_box(parsed) or [0.0, 0.0, 1.0, 1.0]
    counts: Dict[str, int] = {}
    total = 0
    for item in parsed.windows:
        for poly in item.polys:
            total += 1
            side = nearest_side(poly.box_norm, env)
            counts[side] = counts.get(side, 0) + 1
    order = {"top": 0, "right": 1, "bottom": 2, "left": 3}
    locations = [
        f"{side} wall ({counts[side]})"
        for side in sorted(counts, key=lambda s: (order.get(s, 9), -counts[s], s))
    ]
    return total, locations, counts


def _side_phrase(side: str) -> str:
    if side in ("top", "right", "bottom", "left"):
        return f"{side} side of the plan (image-relative; compass unknown)"
    return "exterior wall (side unknown)"


def build_vlm_understanding(parsed: ParsedFloorplan) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Builds an honest AASHRAY-schema VLM target from CubiCasa5K geometry.

    Returns ``(understanding, extras)`` where extras contains counts used for the
    prompt context and manifest.
    """
    # ----- rooms -----
    rooms: List[Dict[str, Any]] = []
    room_types_seen: List[str] = []
    for space in parsed.spaces:
        if space.subtype in VLM_EXCLUDED_ROOM_TYPES:
            continue
        display = display_room_name(space.subtype, space.qualifier)
        role = role_for_room(space.subtype, display)
        b = space.poly.box_norm
        rooms.append({
            "name": display,
            "role": role,
            "approx_bbox_norm": [round(v, 4) for v in b],
            "evidence": f"enclosed {space.subtype} space marked in the floor plan geometry",
        })
        room_types_seen.append(space.subtype)
    # Keep at most 16 rooms (schema normalisation limit).
    rooms = rooms[:16]

    # ----- doors (entrance heuristic) -----
    door_info = classify_doors(parsed)
    exterior_doors = [d for d in door_info if d["kind"] == "exterior"]
    entrances: List[Dict[str, Any]] = []
    for d in exterior_doors[:8]:
        entrances.append({
            "location": "exterior door on the " + _side_phrase(d["side"]),
            "facing": "unknown",
        })

    # ----- windows -----
    window_count, window_locations, window_sides = window_side_summary(parsed)
    entrance_sides: List[str] = []
    for d in exterior_doors:
        if d["side"] in ("top", "right", "bottom", "left") and d["side"] not in entrance_sides:
            entrance_sides.append(d["side"])
    if window_locations:
        facade_notes = "windows on " + ", ".join(window_locations)
    else:
        facade_notes = "no window annotations"
    if entrance_sides:
        facade_notes += "; exterior door(s) on " + ", ".join(f"{s} side" for s in entrance_sides)
    else:
        facade_notes += "; no exterior door detected by geometry"
    facade_notes += " (image-relative directions; no north arrow present)"

    # ----- stairs & features -----
    stair_boxes = dedupe_boxes(
        [p.box_norm for p in parsed.stair_polys]
        + [s.poly.box_norm for s in parsed.spaces if s.subtype == "StairWell"]
    )
    features: List[str] = []
    if stair_boxes:
        features.append("staircase")
    if any(s.subtype == "Outdoor" for s in parsed.spaces):
        features.append("outdoor space (balcony, terrace or yard)")
    if any(s.subtype in ("Sauna", "HotTub") for s in parsed.spaces) or any("Sauna" in c for c in parsed.fixture_classes):
        features.append("sauna")
    if any(s.subtype in ("Garage", "CarPort") for s in parsed.spaces):
        features.append("garage or carport")
    if any("Fireplace" in c or "FirePlace" in c for c in parsed.fixture_classes):
        features.append("fireplace")
    door_types: List[str] = []
    for d in parsed.doors:
        if d.subtype and d.subtype not in door_types:
            door_types.append(d.subtype)
    if any("Sliding" in t for t in door_types):
        features.append("sliding door(s)")
    if any("Swing" in t for t in door_types):
        features.append("swing door(s)")
    if parsed.fixture_classes and len(features) < 8:
        features.append("fitted furniture/fixtures marked on the plan")
    window_types: List[str] = []
    for w_item in parsed.windows:
        if w_item.subtype and w_item.subtype not in window_types:
            window_types.append(w_item.subtype)
    if any("Bay" in t or "Panoramic" in t for t in window_types):
        features.append("bay/panoramic window(s)")
    features = features[:8]

    # ----- summary -----
    floor_count = max(1, parsed.floor_count)
    building_type = "single-storey residence" if floor_count == 1 else "multi-storey residence"
    n_rooms = len(rooms)
    if rooms:
        names_in_order: List[str] = []
        for r in rooms:
            if r["name"] not in names_in_order:
                names_in_order.append(r["name"])
        names_txt = ", ".join(names_in_order[:10]) + ("..." if len(names_in_order) > 10 else "")
        rooms_sentence = f"{n_rooms} annotated room space(s): {names_txt}."
    else:
        rooms_sentence = "No enclosed room space is annotated."
    n_doors_total = sum(len(d.polys) for d in parsed.doors)
    opening_sentence = (
        f"{window_count} window annotation(s) and {n_doors_total} door annotation(s) are shown"
        + (f", including {len(exterior_doors)} exterior door(s)." if exterior_doors else ".")
    )
    stair_sentence = " A staircase is present." if stair_boxes else ""
    if floor_count > 1:
        stair_sentence += f" The drawing contains {floor_count} annotated floor plans; this image shows the first floor."
    summary = (
        f"Residential floor plan with {rooms_sentence} {opening_sentence}{stair_sentence}"
    ).strip()

    # ----- uncertainties being honest about what CubiCasa cannot tell us -----
    uncertainties = [
        "no north arrow or compass direction is annotated; all facings are unknown and directions are image-relative",
        "no dimension text is transcribed from the drawing; wall dimensions are not estimated",
        "room names come from CubiCasa5K space annotation categories, not OCR of labels",
        "exterior door locations are inferred geometrically from where doors meet the outer room envelope",
    ]
    if not rooms:
        uncertainties.append("no enclosed room annotations were parsed for this plan")

    understanding: Dict[str, Any] = {
        "building_type": building_type,
        "storeys": floor_count,
        "summary": summary,
        "rooms": rooms,
        "entrances": entrances,
        "windows": {
            "count": int(window_count),
            "locations": window_locations,
            "facade_notes": facade_notes,
        },
        "features": features,
        "text_found": [],
        "orientation_notes": "none visible (no north arrow annotation)",
        "uncertainties": uncertainties,
        "confidence": 0.9 if rooms else 0.7,
    }
    extras: Dict[str, Any] = {
        "floor_count": floor_count,
        "room_count": n_rooms,
        "door_count": n_doors_total,
        "exterior_door_count": len(exterior_doors),
        "interior_door_count": sum(1 for d in door_info if d["kind"] == "interior"),
        "window_count": window_count,
        "window_sides": window_sides,
        "stair_count": len(stair_boxes),
        "text_node_count": 0,
    }
    return understanding, extras
