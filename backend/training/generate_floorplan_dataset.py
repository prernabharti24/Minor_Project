"""Synthetic floor-plan dataset generator for AASHRAY model training.

Creates paired datasets from the same rendered plans (pixel-exact ground truth):

1. ``yolo/`` — Ultralytics detection dataset in the AASHRAY class order:
   ``wall, door, window, room, dimension, stair`` (``dataset.yaml`` included).
2. ``vlm/`` — Qwen2.5-VL building-understanding annotations (JSON per image)
   plus ``train.jsonl`` / ``val.jsonl`` SFT conversations.

Usage:
    python backend/training/generate_floorplan_dataset.py --train 360 --val 60 --test 40
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.floorplan_ai import QWEN_SCHEMA_PROMPT

CLASS_NAMES = ["wall", "door", "window", "room", "dimension", "stair"]
CLS_WALL, CLS_DOOR, CLS_WINDOW, CLS_ROOM, CLS_DIMENSION, CLS_STAIR = range(6)

ROOM_TYPES: List[Tuple[str, str]] = [
    ("LIVING ROOM", "living"),
    ("BEDROOM", "bedroom"),
    ("KITCHEN", "kitchen"),
    ("BATH", "bathroom"),
    ("BATHROOM", "bathroom"),
    ("STORE", "store"),
    ("TOILET", "bathroom"),
    ("UTILITY", "store"),
    ("DINING", "kitchen"),
    ("STUDY", "bedroom"),
    ("HALL", "living"),
    ("WASHROOM", "bathroom"),
    ("MASTER BEDROOM", "bedroom"),
    ("GUEST ROOM", "bedroom"),
]
ROLE_LABELS = {
    "living": "living",
    "bedroom": "bedroom",
    "kitchen": "kitchen",
    "bathroom": "bathroom",
    "store": "store",
}
BUILDING_TYPES = [
    "single-storey residence",
    "single-storey shelter",
    "single-storey dwelling",
    "compact single-storey house",
    "single-storey field shelter",
]
FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_PLAIN,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_COMPLEX_SMALL,
]


@dataclass
class DetectionBox:
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float


def _paper_and_ink(rng: random.Random, w: int, h: int):
    bg_choice = rng.random()
    if bg_choice < 0.55:
        bg = (255, 255, 255)
    elif bg_choice < 0.8:
        bg = (244, 242, 234)
    elif bg_choice < 0.93:
        bg = (250, 247, 240)
    else:
        bg = (236, 240, 244)
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    ink_choice = rng.random()
    if ink_choice < 0.6:
        ink = (25, 25, 25)
    elif ink_choice < 0.8:
        ink = (55, 55, 55)
    elif ink_choice < 0.92:
        ink = (40, 35, 55)
    else:
        ink = (30, 45, 60)
    win_choice = rng.random()
    if win_choice < 0.6:
        win_col = (200, 95, 35)
    elif win_choice < 0.85:
        win_col = (170, 80, 30)
    else:
        win_col = (150, 110, 40)
    door_choice = rng.random()
    if door_choice < 0.55:
        door_col = ink
    elif door_choice < 0.8:
        door_col = (40, 40, 180)
    else:
        door_col = (30, 110, 60)
    return img, bg, ink, win_col, door_col


def _overlap(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    return not (a[1] <= b[0] or b[1] <= a[0])


def _place_openings(
    rng: random.Random,
    start: float,
    end: float,
    margin: float,
    n_windows: int,
    with_door: bool,
    door_side: str,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Places non-overlapping openings on a wall span [start, end]."""
    span = end - start
    lo = start + margin
    hi = end - margin
    if hi - lo < 60:
        return [], None
    openings: List[Dict[str, Any]] = []
    door: Optional[Dict[str, Any]] = None
    if with_door:
        dw = rng.uniform(38, 52)
        if door_side == "center":
            cx = rng.uniform(lo + span * 0.28, hi - span * 0.28)
        elif door_side == "near_start":
            cx = rng.uniform(lo + dw, lo + span * 0.35)
        else:
            cx = rng.uniform(hi - span * 0.35, hi - dw)
        d0 = max(lo, cx - dw / 2)
        d1 = min(hi, d0 + dw)
        door = {"a": d0, "b": d1, "kind": "door", "exterior": True}
        openings.append(door)
    placed: List[Tuple[float, float]] = []
    for _ in range(n_windows):
        for _attempt in range(20):
            ww = rng.uniform(34, min(110, span * 0.28))
            if hi - lo - ww < 10:
                break
            a = rng.uniform(lo, hi - ww)
            b = a + ww
            cand = (a - 8, b + 8)
            if any(_overlap(cand, (o["a"] - 10, o["b"] + 10)) for o in openings):
                continue
            if any(_overlap(cand, (p[0] - 6, p[1] + 6)) for p in placed):
                continue
            openings.append({"a": a, "b": b, "kind": "window"})
            placed.append((a, b))
            break
    openings.sort(key=lambda o: o["a"])
    return openings, door


def _draw_h_wall(
    img: np.ndarray,
    boxes: List[DetectionBox],
    rng: random.Random,
    xa: float,
    xb: float,
    y: float,
    t: float,
    ink: Tuple[int, int, int],
    win_col: Tuple[int, int, int],
    openings: List[Dict[str, Any]],
    *,
    window_style: int,
) -> None:
    y = float(y)
    t = float(t)
    solids: List[Tuple[float, float]] = []
    cur = xa
    for op in sorted(openings, key=lambda o: o["a"]):
        if op["a"] > cur + 1:
            solids.append((cur, op["a"]))
        cur = max(cur, op["b"])
    if xb > cur + 1:
        solids.append((cur, xb))

    for sa, sb in solids:
        x1, x2 = int(round(sa)), int(round(sb))
        if x2 - x1 < 3:
            continue
        cv2.rectangle(img, (x1, int(round(y - t / 2))), (x2, int(round(y + t / 2))), ink, -1)
        boxes.append(DetectionBox(CLS_WALL, sa, y - t / 2, sb, y + t / 2))

    for op in openings:
        a, b = op["a"], op["b"]
        if op["kind"] == "window":
            off = 5 if window_style == 0 else 4
            cv2.rectangle(
                img,
                (int(round(a)), int(round(y - t / 2 - 2))),
                (int(round(b)), int(round(y + t / 2 + 2))),
                (255, 255, 255),
                -1,
            )
            cv2.line(img, (int(a), int(round(y - off))), (int(b), int(round(y - off))), win_col, 2)
            cv2.line(img, (int(a), int(round(y + off))), (int(b), int(round(y + off))), win_col, 2)
            if window_style == 1:
                cv2.line(img, (int(a), int(round(y))), (int(b), int(round(y))), win_col, 1)
            for ex in (int(a), int(b)):
                cv2.line(
                    img,
                    (ex, int(round(y - off - 1))),
                    (ex, int(round(y + off + 1))),
                    win_col,
                    2,
                )
            boxes.append(DetectionBox(CLS_WINDOW, a, y - off - 2, b, y + off + 2))
        # door openings stay clear; the swing is drawn separately


def _draw_v_wall(
    img: np.ndarray,
    boxes: List[DetectionBox],
    rng: random.Random,
    ya: float,
    yb: float,
    x: float,
    t: float,
    ink: Tuple[int, int, int],
    win_col: Tuple[int, int, int],
    openings: List[Dict[str, Any]],
    *,
    window_style: int,
) -> None:
    x = float(x)
    t = float(t)
    solids: List[Tuple[float, float]] = []
    cur = ya
    for op in sorted(openings, key=lambda o: o["a"]):
        if op["a"] > cur + 1:
            solids.append((cur, op["a"]))
        cur = max(cur, op["b"])
    if yb > cur + 1:
        solids.append((cur, yb))

    for sa, sb in solids:
        y1, y2 = int(round(sa)), int(round(sb))
        if y2 - y1 < 3:
            continue
        cv2.rectangle(img, (int(round(x - t / 2)), y1), (int(round(x + t / 2)), y2), ink, -1)
        boxes.append(DetectionBox(CLS_WALL, x - t / 2, sa, x + t / 2, sb))

    for op in openings:
        a, b = op["a"], op["b"]
        if op["kind"] == "window":
            off = 5 if window_style == 0 else 4
            cv2.rectangle(
                img,
                (int(round(x - t / 2 - 2)), int(round(a))),
                (int(round(x + t / 2 + 2)), int(round(b))),
                (255, 255, 255),
                -1,
            )
            cv2.line(img, (int(round(x - off)), int(a)), (int(round(x - off)), int(b)), win_col, 2)
            cv2.line(img, (int(round(x + off)), int(a)), (int(round(x + off)), int(b)), win_col, 2)
            if window_style == 1:
                cv2.line(img, (int(round(x)), int(a)), (int(round(x)), int(b)), win_col, 1)
            for ey in (int(a), int(b)):
                cv2.line(
                    img,
                    (int(round(x - off - 1)), ey),
                    (int(round(x + off + 1)), ey),
                    win_col,
                    2,
                )
            boxes.append(DetectionBox(CLS_WINDOW, x - off - 2, a, x + off + 2, b))


def _draw_door_swing(
    img: np.ndarray,
    boxes: List[DetectionBox],
    rng: random.Random,
    wall_orient: str,
    wall_pos: float,
    a: float,
    b: float,
    t: float,
    color: Tuple[int, int, int],
    *,
    swing_side: int,
) -> None:
    """Draws a door leaf + quarter-circle swing arc inside a wall opening.

    wall_orient: 'h' (opening along x at y=wall_pos) or 'v' (along y at x=wall_pos).
    swing_side: +1/-1 selects the side of the wall the door swings into.
    """
    w = b - a
    if wall_orient == "h":
        y0 = int(round(wall_pos))
        if swing_side > 0:
            hinge = (int(round(a)), y0)
            leaf_end = (int(round(a)), int(round(wall_pos + w)))
            cv2.line(img, hinge, leaf_end, color, 2)
            cv2.ellipse(img, hinge, (int(w), int(w)), 0, 0, 90, color, 2)
        else:
            hinge = (int(round(a)), y0)
            leaf_end = (int(round(a)), int(round(wall_pos - w)))
            cv2.line(img, hinge, leaf_end, color, 2)
            cv2.ellipse(img, hinge, (int(w), int(w)), 0, 270, 360, color, 2)
        x1 = min(a, a + w) - 2
        x2 = max(b, a + w) + 2
        y1 = min(wall_pos - w, wall_pos - t / 2) - 2
        y2 = max(wall_pos + w, wall_pos + t / 2) + 2
        boxes.append(DetectionBox(CLS_DOOR, x1, y1, x2, y2))
    else:
        x0 = int(round(wall_pos))
        if swing_side > 0:
            hinge = (x0, int(round(a)))
            leaf_end = (int(round(wall_pos + w)), int(round(a)))
            cv2.line(img, hinge, leaf_end, color, 2)
            cv2.ellipse(img, hinge, (int(w), int(w)), 0, 0, 90, color, 2)
        else:
            hinge = (x0, int(round(a)))
            leaf_end = (int(round(wall_pos - w)), int(round(a)))
            cv2.line(img, hinge, leaf_end, color, 2)
            cv2.ellipse(img, hinge, (int(w), int(w)), 0, 90, 180, color, 2)
        x1 = min(wall_pos - w, wall_pos - t / 2) - 2
        x2 = max(wall_pos + w, wall_pos + t / 2) + 2
        y1 = min(a, a + w) - 2
        y2 = max(b, a + w) + 2
        boxes.append(DetectionBox(CLS_DOOR, x1, y1, x2, y2))


def _draw_dimension(
    img: np.ndarray,
    boxes: List[DetectionBox],
    ink: Tuple[int, int, int],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    text: str,
    orient: str,
    font: int,
    rng: random.Random,
) -> None:
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    cv2.line(img, (x1, y1), (x2, y2), ink, 2)
    tick = 9
    if orient == "h":
        for x in (x1, x2):
            cv2.line(img, (x, y1 - tick), (x, y1 + tick), ink, 2)
        scale = 0.62
        (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
        tx = int((x1 + x2) / 2 - tw / 2)
        ty = y1 - 12
        cv2.putText(img, text, (tx, ty), font, scale, ink, 2, cv2.LINE_AA)
        boxes.append(DetectionBox(CLS_DIMENSION, x1, ty - th - 8, x2, y1 + tick + 4))
    else:
        for y in (y1, y2):
            cv2.line(img, (x1 - tick, y), (x1 + tick, y), ink, 2)
        scale = 0.62
        (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
        tx = x1 + 14
        ty = int((y1 + y2) / 2 + th / 2)
        cv2.putText(img, text, (tx, ty), font, scale, ink, 2, cv2.LINE_AA)
        boxes.append(DetectionBox(CLS_DIMENSION, x1 - tick - 2, y1, max(x1 + tick + 2, tx + tw + 6), y2))


def _draw_furniture(
    img: np.ndarray,
    rng: random.Random,
    room: Tuple[float, float, float, float],
    color: Tuple[int, int, int],
) -> Optional[str]:
    rx1, ry1, rx2, ry2 = room
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 120 or rh < 95 or rng.random() > 0.55:
        return None
    kind = rng.choice(["bed", "sofa", "table", "counter"])
    if kind == "bed" and rw > 120 and rh > 100:
        bw, bh = min(78, rw * 0.42), min(58, rh * 0.42)
        bx = rx2 - bw - rng.uniform(8, 16)
        by = ry1 + rng.uniform(8, 14)
        cv2.rectangle(img, (int(bx), int(by)), (int(bx + bw), int(by + bh)), color, 1)
        cv2.rectangle(img, (int(bx + 4), int(by + 4)), (int(bx + bw - 4), int(by + bh * 0.3)), color, 1)
        return "schematic furniture (bed)"
    if kind == "sofa" and rw > 120:
        sw, sh = min(70, rw * 0.38), min(28, rh * 0.25)
        sx = rx1 + rng.uniform(10, max(11, rw - sw - 10))
        sy = ry2 - sh - rng.uniform(6, 12)
        cv2.rectangle(img, (int(sx), int(sy)), (int(sx + sw), int(sy + sh)), color, 1)
        cv2.line(img, (int(sx), int(sy + 6)), (int(sx + sw), int(sy + 6)), color, 1)
        return "schematic furniture (sofa)"
    if kind == "table" and rw > 125 and rh > 105:
        tw, th = 36, 26
        tx = rx1 + rng.uniform(10, rw - tw - 10)
        ty = ry2 - th - rng.uniform(8, 16)
        cv2.rectangle(img, (int(tx), int(ty)), (int(tx + tw), int(ty + th)), color, 1)
        for dx, dy in ((tw / 2, -8), (tw / 2, th + 8), (-8, th / 2), (tw + 8, th / 2)):
            cv2.circle(img, (int(tx + dx), int(ty + dy)), 4, color, 1)
        return "schematic furniture (table and chairs)"
    if kind == "counter" and rw > 110:
        cw, ch = min(70, rw * 0.45), 16
        cx = rx1 + rng.uniform(8, max(9, rw - cw - 8))
        cy = ry1 + 8
        cv2.rectangle(img, (int(cx), int(cy)), (int(cx + cw), int(cy + ch)), color, 1)
        cv2.circle(img, (int(cx + cw * 0.3), int(cy + ch / 2)), 4, color, 1)
        cv2.circle(img, (int(cx + cw * 0.7), int(cy + ch / 2)), 4, color, 1)
        return "schematic kitchen counter"
    return None


def _draw_stairs(
    img: np.ndarray,
    boxes: List[DetectionBox],
    rng: random.Random,
    room: Tuple[float, float, float, float],
    ink: Tuple[int, int, int],
) -> Optional[Tuple[float, float, float, float]]:
    rx1, ry1, rx2, ry2 = room
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 170 or rh < 135:
        return None
    sw, sh = 86.0, 54.0
    sx = rx1 + rng.uniform(14, max(15, rw - sw - 14))
    sy = ry2 - sh - rng.uniform(10, 16)
    cv2.rectangle(img, (int(sx), int(sy)), (int(sx + sw), int(sy + sh)), ink, 2)
    steps = 6
    for i in range(1, steps):
        yy = sy + i * sh / steps
        cv2.line(img, (int(sx), int(round(yy))), (int(sx + sw), int(round(yy))), ink, 1)
    cv2.arrowedLine(
        img,
        (int(sx + sw * 0.76), int(sy + sh - 6)),
        (int(sx + sw * 0.76), int(sy + 6)),
        ink,
        2,
        tipLength=0.25,
    )
    cv2.putText(img, "UP", (int(sx + 5), int(sy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ink, 1, cv2.LINE_AA)
    boxes.append(DetectionBox(CLS_STAIR, sx - 2, sy - 18, sx + sw + 2, sy + sh + 2))
    return (sx - 2, sy - 18, sx + sw + 2, sy + sh + 2)


def _room_layout(rng: random.Random) -> Tuple[int, int, List[float], List[float]]:
    cols = rng.choices([1, 2, 3], weights=[0.18, 0.54, 0.28])[0]
    rows = rng.choices([1, 2], weights=[0.52, 0.48])[0]
    if cols == 1:
        xsplits: List[float] = []
    elif cols == 2:
        xsplits = [rng.uniform(0.40, 0.60)]
    else:
        a = rng.uniform(0.28, 0.36)
        b = rng.uniform(0.62, 0.72)
        xsplits = [a, b]
    ysplits = [rng.uniform(0.42, 0.58)] if rows == 2 else []
    return cols, rows, xsplits, ysplits


def _generate_plan(idx: int, seed: int) -> Tuple[np.ndarray, List[DetectionBox], Dict[str, Any], Dict[str, Any]]:
    rng = random.Random(seed * 100003 + idx * 7919)
    np_rng = np.random.default_rng(seed * 100003 + idx * 7919)

    while True:
        env_w = rng.uniform(500, 760)
        env_h = rng.uniform(360, 560)
        cols, rows, xs_frac, ys_frac = _room_layout(rng)
        xs = [x * env_w for x in xs_frac]
        ys = [y * env_h for y in ys_frac]
        col_bounds = [0.0] + xs + [env_w]
        row_bounds = [0.0] + ys + [env_h]
        cell_ws = [col_bounds[i + 1] - col_bounds[i] for i in range(cols)]
        cell_hs = [row_bounds[i + 1] - row_bounds[i] for i in range(rows)]
        if min(cell_ws) >= 135 and min(cell_hs) >= 118:
            break

    left_margin = rng.uniform(85, 135)
    right_margin = rng.uniform(120, 175)
    top_margin = rng.uniform(130, 185)
    bottom_margin = rng.uniform(70, 115)
    W = int(round(left_margin + env_w + right_margin))
    H = int(round(top_margin + env_h + bottom_margin))
    x0, y0 = float(left_margin), float(top_margin)
    x1, y1 = x0 + env_w, y0 + env_h

    img, _bg, ink, win_col, door_col = _paper_and_ink(rng, W, H)
    t_out = rng.uniform(8.0, 14.0)
    t_in = rng.uniform(6.0, 10.0)
    window_style = rng.choice([0, 1, 1])
    font = rng.choice(FONTS)
    labels: List[DetectionBox] = []

    # -- exterior openings -------------------------------------------------
    door_side = rng.choice(["top", "bottom", "left", "right"])
    sides_openings: Dict[str, List[Dict[str, Any]]] = {}
    side_door: Dict[str, Optional[Dict[str, Any]]] = {}
    window_counts: Dict[str, int] = {"top": 0, "bottom": 0, "left": 0, "right": 0}
    for side in ("top", "bottom", "left", "right"):
        span_start, span_end = (x0, x1) if side in ("top", "bottom") else (y0, y1)
        span = span_end - span_start
        if side == door_side:
            n_win = rng.choices([0, 1, 2], weights=[0.45, 0.4, 0.15])[0]
        else:
            n_win = rng.choices([0, 1, 2, 3], weights=[0.18, 0.42, 0.3, 0.1])[0]
        max_win = 1 if span < 330 else (2 if span < 500 else 3)
        n_win = min(n_win, max_win)
        opening_style = rng.choice(["center", "near_start", "near_end"])
        ops, door = _place_openings(
            rng, span_start, span_end, margin=22, n_windows=n_win,
            with_door=(side == door_side), door_side=opening_style,
        )
        # convert span coordinates into absolute coordinates
        if side in ("left", "right"):
            pass
        sides_openings[side] = ops
        side_door[side] = door
        window_counts[side] = sum(1 for o in ops if o["kind"] == "window")

    # -- interior partitions ----------------------------------------------
    part_x = [x0 + x for x in xs]
    part_y = [y0 + y for y in ys]
    interior_openings_x: Dict[float, List[Dict[str, Any]]] = {}
    interior_openings_y: Dict[float, List[Dict[str, Any]]] = {}
    for px in part_x:
        span_a, span_b = y0 + t_out / 2, y1 - t_out / 2
        n_doors = rng.choices([0, 1, 2], weights=[0.12, 0.68, 0.20])[0]
        ops: List[Dict[str, Any]] = []
        for _ in range(n_doors):
            for _attempt in range(25):
                dw = rng.uniform(26, 36)
                d0 = rng.uniform(span_a + 20, span_b - 20 - dw)
                d1 = d0 + dw
                # keep door away from horizontal partition crossings and edge corners
                ok = True
                for py_abs in part_y:
                    if d0 - 16 < py_abs < d1 + 16:
                        ok = False
                if any(_overlap((d0 - 10, d1 + 10), (o["a"] - 10, o["b"] + 10)) for o in ops):
                    ok = False
                if ok:
                    ops.append({"a": d0, "b": d1, "kind": "door", "exterior": False})
                    break
        ops.sort(key=lambda o: o["a"])
        interior_openings_x[px] = ops
    for py in part_y:
        span_a, span_b = x0 + t_out / 2, x1 - t_out / 2
        n_doors = rng.choices([0, 1, 2], weights=[0.12, 0.68, 0.20])[0]
        ops = []
        for _ in range(n_doors):
            for _attempt in range(25):
                dw = rng.uniform(26, 36)
                d0 = rng.uniform(span_a + 20, span_b - 20 - dw)
                d1 = d0 + dw
                ok = True
                for px_abs in part_x:
                    if d0 - 16 < px_abs < d1 + 16:
                        ok = False
                if any(_overlap((d0 - 10, d1 + 10), (o["a"] - 10, o["b"] + 10)) for o in ops):
                    ok = False
                if ok:
                    ops.append({"a": d0, "b": d1, "kind": "door", "exterior": False})
                    break
        ops.sort(key=lambda o: o["a"])
        interior_openings_y[py] = ops

    # -- rooms & furniture (before walls so labels sit on top) ------------
    room_pool = list(ROOM_TYPES)
    rng.shuffle(room_pool)
    used_names: Dict[str, int] = {}
    rooms: List[Dict[str, Any]] = []
    furniture_notes: List[str] = []
    for r in range(rows):
        for c in range(cols):
            rx1 = x0 + col_bounds[c] + (t_out / 2 if c == 0 else t_in / 2)
            rx2 = x0 + col_bounds[c + 1] - (t_out / 2 if c == cols - 1 else t_in / 2)
            ry1 = y0 + row_bounds[r] + (t_out / 2 if r == 0 else t_in / 2)
            ry2 = y0 + row_bounds[r + 1] - (t_out / 2 if r == rows - 1 else t_in / 2)
            name, role = room_pool[(r * cols + c) % len(room_pool)]
            if name in used_names:
                used_names[name] += 1
                label_text = f"{name} {used_names[name]}"
            else:
                used_names[name] = 1
                label_text = name
            if label_text == "BATHROOM" and rng.random() < 0.5:
                label_text = "BATH"
            room = {
                "name": label_text, "role": role,
                "x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2,
            }
            rooms.append(room)
            note = _draw_furniture(img, rng, (rx1, ry1, rx2, ry2), (150, 150, 150) if rng.random() < 0.7 else ink)
            if note:
                furniture_notes.append(note)
    rng.shuffle(rooms)

    # -- stairs (optional) ------------------------------------------------
    stair_box: Optional[Tuple[float, float, float, float]] = None
    if rng.random() < 0.35:
        candidates = [rm for rm in rooms if (rm["x2"] - rm["x1"]) >= 175 and (rm["y2"] - rm["y1"]) >= 140]
        if candidates:
            rm = rng.choice(candidates)
            stair_box = _draw_stairs(img, labels, rng, (rm["x1"], rm["y1"], rm["x2"], rm["y2"]), ink)

    # -- exterior walls ----------------------------------------------------
    # top & bottom walls (span includes corners)
    for side, wy in (("top", y0), ("bottom", y1)):
        ops = sides_openings[side]
        _draw_h_wall(
            img, labels, rng, x0 - t_out / 2, x1 + t_out / 2, wy, t_out,
            ink, win_col, ops, window_style=window_style,
        )
        for op in ops:
            if op["kind"] == "door":
                swing = 1 if side == "top" else -1
                _draw_door_swing(img, labels, rng, "h", wy, op["a"], op["b"], t_out, door_col, swing_side=swing)
    for side, wx in (("left", x0), ("right", x1)):
        ops = sides_openings[side]
        _draw_v_wall(
            img, labels, rng, y0 - t_out / 2, y1 + t_out / 2, wx, t_out,
            ink, win_col, ops, window_style=window_style,
        )
        for op in ops:
            if op["kind"] == "door":
                swing = 1 if side == "left" else -1
                _draw_door_swing(img, labels, rng, "v", wx, op["a"], op["b"], t_out, door_col, swing_side=swing)

    # -- interior partitions & doors --------------------------------------
    for px in part_x:
        ops = interior_openings_x[px]
        _draw_v_wall(
            img, labels, rng, y0 + t_out / 2, y1 - t_out / 2, px, t_in,
            ink, win_col, ops, window_style=window_style,
        )
        for op in ops:
            _draw_door_swing(
                img, labels, rng, "v", px, op["a"], op["b"], t_in, door_col,
                swing_side=rng.choice([-1, 1]),
            )
    for py in part_y:
        ops = interior_openings_y[py]
        _draw_h_wall(
            img, labels, rng, x0 + t_out / 2, x1 - t_out / 2, py, t_in,
            ink, win_col, ops, window_style=window_style,
        )
        for op in ops:
            _draw_door_swing(
                img, labels, rng, "h", py, op["a"], op["b"], t_in, door_col,
                swing_side=rng.choice([-1, 1]),
            )

    # -- dimension lines ---------------------------------------------------
    length_m = round(rng.uniform(5.6, 12.4), 1)
    px_per_m = env_w / length_m
    width_m = round(env_h / px_per_m, 1)
    dim_texts: List[str] = []
    top_dim_y = y0 - rng.uniform(58, 86)
    top_dim_y = max(46.0, top_dim_y)
    text_len = f"{length_m:.1f} m"
    _draw_dimension(img, labels, ink, (x0, top_dim_y), (x1, top_dim_y), text_len, "h", font, rng)
    dim_texts.append(text_len)
    right_dim_x = min(W - 78.0, x1 + rng.uniform(58, 86))
    text_wid = f"{width_m:.1f} m"
    _draw_dimension(img, labels, ink, (right_dim_x, y0), (right_dim_x, y1), text_wid, "v", font, rng)
    dim_texts.append(text_wid)

    # -- room labels -------------------------------------------------------
    label_font = rng.choice(FONTS)
    for rm in rooms:
        rx1, ry1, rx2, ry2 = rm["x1"], rm["y1"], rm["x2"], rm["y2"]
        cx, cy = (rx1 + rx2) / 2, (ry1 + ry2) / 2
        scale = max(0.45, min(0.9, (rx2 - rx1) / max(180.0, len(rm["name"]) * 16.0)))
        thickness = 2 if scale >= 0.6 else 1
        (tw, th), _ = cv2.getTextSize(rm["name"], label_font, scale, thickness)
        # keep text clear of furniture/stair near bottom-right by nudging centre if needed
        ty = int(cy + th / 2)
        if stair_box and stair_box[1] < ty + 4 < stair_box[3] and stair_box[0] < cx + tw / 2 and stair_box[2] > cx - tw / 2:
            ty = int((ry1 + stair_box[1]) / 2 + th / 2)
        cv2.putText(
            img, rm["name"], (int(cx - tw / 2), ty), label_font, scale, ink, thickness, cv2.LINE_AA,
        )
        if rng.random() < 0.4:
            frac_w = (rx2 - rx1) / env_w
            frac_h = (ry2 - ry1) / env_h
            area_m2 = max(1.0, length_m * width_m * frac_w * frac_h)
            sub = f"{area_m2:.1f} m2"
            (sw, sh), _ = cv2.getTextSize(sub, label_font, 0.42, 1)
            cv2.putText(
                img, sub, (int(cx - sw / 2), int(min(ry2 - 8, ty + th + 13))),
                label_font, 0.42, ink, 1, cv2.LINE_AA,
            )

    # -- north arrow -------------------------------------------------------
    north_left = rng.random() < 0.8
    nx = 52 if north_left else W - 52
    ny_top, ny_bot = 38, 104
    cv2.arrowedLine(img, (nx, ny_bot), (nx, ny_top), ink, 3, tipLength=0.32)
    (nw, nh), _ = cv2.getTextSize("N", label_font, 0.7, 2)
    cv2.putText(img, "N", (nx - nw // 2, ny_bot + nh + 8), label_font, 0.7, ink, 2, cv2.LINE_AA)
    north_desc = "top-left" if north_left else "top-right"

    # -- room bounding boxes as detections ---------------------------------
    room_labels: List[DetectionBox] = []
    for rm in rooms:
        room_labels.append(DetectionBox(CLS_ROOM, rm["x1"], rm["y1"], rm["x2"], rm["y2"]))
    labels.extend(room_labels)

    # -- scan noise / blur -------------------------------------------------
    if rng.random() < 0.55:
        sigma = rng.uniform(1.5, 6.5)
        noise = np_rng.normal(0, sigma, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < 0.25:
        img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.94, 1.0), beta=rng.uniform(-6, 4))

    # -- VLM ground truth --------------------------------------------------
    side_facing = {"top": "north", "bottom": "south", "left": "west", "right": "east"}
    win_locations: List[str] = []
    for side in ("top", "bottom", "left", "right"):
        cnt = window_counts[side]
        if cnt:
            win_locations.append(f"{side_facing[side]} wall ({cnt})")
    total_windows = sum(window_counts.values())
    entrance_facing = side_facing[door_side]
    entrance_loc = f"{entrance_facing} exterior wall"

    features: List[str] = []
    if stair_box:
        features.append("staircase with step lines and UP arrow")
    features.append("quarter-circle door swing arcs")
    if total_windows >= 3:
        features.append("multiple glazed windows on exterior walls")
    if not features or len(features) < 2:
        features.append("north arrow with N label")
    if dim_texts:
        features.append("dimension lines for building length and width")

    uncertainties: List[str] = []
    if furniture_notes:
        uncertainties.append("furniture symbols are schematic")
    if len(rooms) == 1:
        uncertainties.append("single-room plan: no internal partitions")

    names = [rm["name"] for rm in rooms]
    names_txt = ", ".join(names[:-1]) + (f" and {names[-1]}" if len(names) > 1 else names[0])
    templates = [
        f"{len(rooms)}-room single-storey plan with {names_txt}; entrance on the {entrance_facing} side and {total_windows} exterior window(s).",
        f"Compact single-storey layout ({len(rooms)} labelled rooms: {names_txt}) with {total_windows} window(s), entrance opening on the {entrance_facing} wall and dimension annotations on the top and right.",
        f"Rectangular single-storey plan containing {names_txt}; {total_windows} windows, a {entrance_facing}-facing entrance and a north arrow at the {north_desc}.",
    ]
    facade_notes = (
        f"windows on {', '.join(win_locations)}; entrance opening on the {entrance_facing} facade"
        if win_locations
        else f"no windows drawn; entrance opening on the {entrance_facing} facade"
    )
    understanding: Dict[str, Any] = {
        "building_type": rng.choice(BUILDING_TYPES),
        "storeys": 1,
        "summary": rng.choice(templates),
        "rooms": [
            {
                "name": rm["name"],
                "role": rm["role"],
                "approx_bbox_norm": [
                    round(rm["x1"] / W, 4),
                    round(rm["y1"] / H, 4),
                    round(rm["x2"] / W, 4),
                    round(rm["y2"] / H, 4),
                ],
                "evidence": "room label text inside the room outline",
            }
            for rm in rooms
        ],
        "entrances": [{"location": entrance_loc, "facing": entrance_facing}],
        "windows": {
            "count": total_windows,
            "locations": win_locations,
            "facade_notes": facade_notes,
        },
        "features": features,
        "text_found": names + dim_texts,
        "orientation_notes": f"North arrow points up at the {north_desc} of the sheet, so top = north.",
        "uncertainties": uncertainties,
        "confidence": round(rng.uniform(0.93, 0.99), 2),
    }

    meta = {
        "image_width": W,
        "image_height": H,
        "length_m": length_m,
        "width_m": width_m,
        "room_count": len(rooms),
        "stairs": bool(stair_box),
        "furniture": sorted(set(furniture_notes)),
        "north": north_desc,
        "entrance_facing": entrance_facing,
        "window_counts": window_counts,
    }
    return img, labels, understanding, meta


def _write_yolo_label(path: Path, boxes: List[DetectionBox], W: int, H: int) -> int:
    lines: List[str] = []
    for b in boxes:
        x1 = max(0.0, min(float(W), b.x1))
        y1 = max(0.0, min(float(H), b.y1))
        x2 = max(0.0, min(float(W), b.x2))
        y2 = max(0.0, min(float(H), b.y2))
        w = x2 - x1
        h = y2 - y1
        if w < 3.0 or h < 3.0:
            continue
        cx = (x1 + x2) / 2.0 / W
        cy = (y1 + y2) / 2.0 / H
        lines.append(f"{b.cls_id} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def _load_font_check() -> None:
    # Fast sanity: OpenCV must be available before removing any existing dataset.
    if not hasattr(cv2, "rectangle"):  # pragma: no cover
        raise RuntimeError("OpenCV is required")


def generate_dataset(
    out_dir: Path,
    *,
    n_train: int = 360,
    n_val: int = 60,
    n_test: int = 40,
    seed: int = 2026,
    overwrite: bool = True,
) -> Dict[str, Any]:
    _load_font_check()
    yolo_dir = out_dir / "yolo"
    vlm_dir = out_dir / "vlm"
    if overwrite:
        for d in (yolo_dir, vlm_dir):
            if d.exists():
                shutil.rmtree(d)
    for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
        (yolo_dir / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("images/train", "images/val", "images/test", "annotations/train", "annotations/val", "annotations/test"):
        (vlm_dir / sub).mkdir(parents=True, exist_ok=True)

    splits = [("train", n_train), ("val", n_val), ("test", n_test)]
    total = 0
    counts_per_class = {name: 0 for name in CLASS_NAMES}
    sft_lines: Dict[str, List[str]] = {"train": [], "val": []}

    for split, n in splits:
        for i in range(n):
            idx = total
            total += 1
            img, labels, understanding, meta = _generate_plan(idx, seed)
            H, W = img.shape[:2]
            name = f"{split}_{i:05d}"
            img_rel = f"images/{split}/{name}.png"
            img_path = yolo_dir / img_rel
            cv2.imwrite(str(img_path), img)
            # identical copy in vlm dataset (keeps each dataset self-contained)
            (vlm_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(img_path, vlm_dir / img_rel)

            n_boxes = _write_yolo_label(yolo_dir / "labels" / split / f"{name}.txt", labels, W, H)
            for b in labels:
                if b.x2 - b.x1 >= 3 and b.y2 - b.y1 >= 3:
                    counts_per_class[CLASS_NAMES[b.cls_id]] += 1

            context = (
                f"Image size {W}x{H}px. Envelope dimensions {meta['length_m']} m x {meta['width_m']} m "
                f"(uncalibrated synthetic plan); {meta['room_count']} labelled room(s)."
            )
            annotation = {
                "id": name,
                "split": split,
                "image": img_rel,
                "width": W,
                "height": H,
                "meta": meta,
                "context": context,
                "understanding": understanding,
            }
            (vlm_dir / "annotations" / split / f"{name}.json").write_text(
                json.dumps(annotation, ensure_ascii=False, indent=1), encoding="utf-8",
            )
            if split in sft_lines:
                prompt = (
                    QWEN_SCHEMA_PROMPT
                    + "\n\nDeterministic OpenCV pre-analysis (use only as cross-check, trust the image): "
                    + context
                )
                answer = json.dumps(understanding, ensure_ascii=False)
                ex = {
                    "id": name,
                    "image": img_rel,
                    "prompt": prompt,
                    "answer": answer,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": img_rel},
                                {"type": "text", "text": prompt},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": answer}],
                        },
                    ],
                }
                sft_lines[split].append(json.dumps(ex, ensure_ascii=False))

    yaml_path = yolo_dir / "dataset.yaml"
    yaml_text = (
        f"path: {yolo_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 6\n"
        "names: [wall, door, window, room, dimension, stair]\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    for split, lines in sft_lines.items():
        (vlm_dir / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "seed": seed,
        "splits": {"train": n_train, "val": n_val, "test": n_test},
        "total": total,
        "classes": CLASS_NAMES,
        "instances_per_class": counts_per_class,
        "yolo_dataset_yaml": str(yaml_path),
        "vlm_dir": str(vlm_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_out = Path(__file__).resolve().parent / "datasets" / "floorplan"
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--train", type=int, default=360)
    parser.add_argument("--val", type=int, default=60)
    parser.add_argument("--test", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()
    manifest = generate_dataset(
        args.out,
        n_train=args.train,
        n_val=args.val,
        n_test=args.test,
        seed=args.seed,
        overwrite=not args.no_overwrite,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
