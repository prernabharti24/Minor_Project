"""Server-side 6-page AASHRAY dossier (PDF) built from verified Elmer FEM runs.

Page 1 - Thermal calculation (Elmer reporting-day results, button to the 2D heat-flow map, method)
Page 2 - Sun orientation study + ideal room placement (NOAA solar geometry)
Page 3 - Existing vs modified floor plan (same outer footprint)
Page 4 - Climate-responsive materials (heat storage for cold / heat reflection for hot)
Page 5 - Proposed before/after performance & verification checks
Page 6 - 2D top-view heat-flow map (which envelope paths lose heat and which gain heat)

Every number in the document is read from the analysis bundle produced by
:class:`backend.analysis_service.FullAnalysisService`; nothing is hard-coded or
estimated outside the Elmer FEM results and the verified material / climate DB.
"""

from __future__ import annotations

import io
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Unicode typography: embed DejaVu Sans (shipped with matplotlib) so that
# symbols such as °C, m², ×, –, α, Δ render and copy/search correctly.
# ---------------------------------------------------------------------------
FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
FONT_ITALIC = "Helvetica-Oblique"


def _register_unicode_fonts() -> Tuple[str, str, str]:
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    faces = {
        "AashraySans": "DejaVuSans.ttf",
        "AashraySans-Bold": "DejaVuSans-Bold.ttf",
        "AashraySans-Oblique": "DejaVuSans-Oblique.ttf",
        "AashraySans-BoldOblique": "DejaVuSans-BoldOblique.ttf",
    }
    try:
        for name, filename in faces.items():
            path = os.path.join(ttf_dir, filename)
            if not os.path.exists(path):
                return FONT, FONT_BOLD, FONT_ITALIC
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, path))
        pdfmetrics.registerFontFamily(
            "AashraySans",
            normal="AashraySans",
            bold="AashraySans-Bold",
            italic="AashraySans-Oblique",
            boldItalic="AashraySans-BoldOblique",
        )
        return "AashraySans", "AashraySans-Bold", "AashraySans-Oblique"
    except Exception:
        return FONT, FONT_BOLD, FONT_ITALIC


FONT, FONT_BOLD, FONT_ITALIC = _register_unicode_fonts()

# ---------------------------------------------------------------------------
# Palette + typography (kept in sync with the AASHRAY frontend)
# ---------------------------------------------------------------------------
INK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#475569")
TEAL = colors.HexColor("#0F766E")
TEAL_LIGHT = colors.HexColor("#E6F4F1")
AMBER = colors.HexColor("#B45309")
AMBER_LIGHT = colors.HexColor("#FEF3C7")
RED = colors.HexColor("#B91C1C")
RED_LIGHT = colors.HexColor("#FEE2E2")
GREEN = colors.HexColor("#15803D")
GREEN_LIGHT = colors.HexColor("#DCFCE7")
BLUE = colors.HexColor("#1D4ED8")
BLUE_LIGHT = colors.HexColor("#E0E7FF")
LINE = colors.HexColor("#CBD5E1")
PAPER_SOFT = colors.HexColor("#F8FAFC")

PAGE_W, PAGE_H = A4
MARGIN_X = 15 * mm
MARGIN_TOP = 19 * mm
MARGIN_BOTTOM = 13 * mm
CONTENT_W = PAGE_W - 2 * MARGIN_X

PAGE_TITLES = [
    "How warm does the shelter stay?",
    "Which way should it face?",
    "Before & after floor plan",
    "Materials for this climate",
    "Before / after results & checks",
    "2D heat-flow map (top view)",
]

REPORT_PAGE_COUNT = 6
PAGE1_DEST = "aashray_page_1_summary"
HEATFLOW_DEST = "aashray_heat_flow_map"
HEATFLOW_PAGE_NUMBER = 6

STYLE = {
    "h1": ParagraphStyle("h1", fontName=FONT_BOLD, fontSize=14.0, leading=17, textColor=INK, spaceAfter=1.5),
    "sub": ParagraphStyle("sub", fontName=FONT, fontSize=8.0, leading=10.4, textColor=MUTED, spaceAfter=4),
    "h2": ParagraphStyle("h2", fontName=FONT_BOLD, fontSize=9.8, leading=12.2, textColor=TEAL, spaceBefore=5, spaceAfter=2.5),
    "body": ParagraphStyle("body", fontName=FONT, fontSize=8.2, leading=10.8, textColor=INK),
    "body_small": ParagraphStyle("body_small", fontName=FONT, fontSize=7.6, leading=10.0, textColor=INK),
    "note": ParagraphStyle("note", fontName=FONT, fontSize=7.2, leading=9.4, textColor=MUTED),
    "caption": ParagraphStyle("caption", fontName=FONT_ITALIC, fontSize=7.2, leading=9.2, textColor=MUTED,
                              alignment=TA_LEFT, spaceBefore=1.5, spaceAfter=2),
    "cell": ParagraphStyle("cell", fontName=FONT, fontSize=7.1, leading=9.0, textColor=INK),
    "cell_bold": ParagraphStyle("cell_bold", fontName=FONT_BOLD, fontSize=7.1, leading=9.0, textColor=INK),
    "cell_sm": ParagraphStyle("cell_sm", fontName=FONT, fontSize=6.5, leading=7.9, textColor=INK),
    "cell_sm_bold": ParagraphStyle("cell_sm_bold", fontName=FONT_BOLD, fontSize=6.5, leading=7.9, textColor=INK),
    "cell_dense": ParagraphStyle("cell_dense", fontName=FONT, fontSize=5.9, leading=7.1, textColor=INK),
    "cell_dense_bold": ParagraphStyle("cell_dense_bold", fontName=FONT_BOLD, fontSize=5.9, leading=7.1, textColor=INK),
    "cell_head": ParagraphStyle("cell_head", fontName=FONT_BOLD, fontSize=6.7, leading=8.2, textColor=colors.white),
    "tile_value": ParagraphStyle("tile_value", fontName=FONT_BOLD, fontSize=10.0, leading=11.8, textColor=INK, alignment=TA_CENTER),
    "tile_label": ParagraphStyle("tile_label", fontName=FONT, fontSize=6.4, leading=7.8, textColor=MUTED, alignment=TA_CENTER),
    "bullet": ParagraphStyle("bullet", fontName=FONT, fontSize=7.6, leading=9.4, textColor=INK, leftIndent=9, bulletIndent=0,
                             bulletFontName=FONT, bulletFontSize=7.6, spaceAfter=1.2),
    "bullet_sm": ParagraphStyle("bullet_sm", fontName=FONT, fontSize=7.1, leading=8.8, textColor=INK, leftIndent=9, bulletIndent=0,
                                bulletFontName=FONT, bulletFontSize=7.1, spaceAfter=0.8),
    "key": ParagraphStyle("key", fontName=FONT, fontSize=7.9, leading=10.0, textColor=INK),
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
UNIT_FIXES = (
    ("kg/m3", "kg/m³"),
    ("W/m2K", "W/(m²·K)"),
    ("m2K/W", "m²K/W"),
    ("kJ/m2K", "kJ/(m²·K)"),
    ("J/kgK", "J/(kg·K)"),
    ("m2", "m²"),
    (" deg C", " °C"),
    (" deg", "°"),
    ("->", "→"),
    ("alpha ~", "α ≈ "),
    ("alpha ", "α "),
)


def _clean(text: Any) -> str:
    """Escape text for ReportLab paragraphs and normalise plain-text units to symbols."""
    s = "" if text is None else str(text)
    for a, b in UNIT_FIXES:
        s = s.replace(a, b)
    return escape(s)


def _text(value: Any) -> str:
    """Clean text that is already trusted markup (keeps <b> etc. but fixes arrows and entities)."""
    s = "" if value is None else str(value)
    return s.replace("->", "→").replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")


def _p(text: Any, style: str = "body") -> Paragraph:
    return Paragraph(text, STYLE[style])


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        if isinstance(value, bool):
            return "Yes" if value else "No"
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return "n/a"
        return f"{v:.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return f"{value}{suffix}"


def _signed(value: Any, digits: int = 2, suffix: str = "") -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{digits}f}{suffix}"


def _fig_png(fig: Figure, dpi: Optional[int] = None) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi or fig.dpi, facecolor="white")
    buf.seek(0)
    return buf


def _png_image(buf: io.BytesIO, width: float) -> Image:
    from reportlab.lib.utils import ImageReader

    buf.seek(0)
    iw, ih = ImageReader(buf).getSize()
    buf.seek(0)
    height = width * (ih / float(iw))
    return Image(buf, width=width, height=height)


def _table(data: List[List[Any]], col_widths: List[float], header: bool = True, zebra: bool = True,
           font_size: float = 7.2, pad: float = 2.6, align: Optional[List[str]] = None,
           vpad: float = 1.3) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), pad),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, -1), vpad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), vpad),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, LINE),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
            ("FONTSIZE", (0, 0), (-1, 0), font_size - 0.2),
            ("TOPPADDING", (0, 0), (-1, 0), 3),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
        ]
        if zebra:
            for r in range(1, len(data)):
                if r % 2 == 0:
                    style.append(("BACKGROUND", (0, r), (-1, r), PAPER_SOFT))
    if align:
        for col, a in enumerate(align):
            style.append(("ALIGN", (col, 0), (col, -1), a or "LEFT"))
    t.setStyle(TableStyle(style))
    return t


def _banner(text: str, color=TEAL, bg=TEAL_LIGHT) -> Table:
    t = Table([[Paragraph(f"<b>{_clean(text)}</b>", ParagraphStyle(
        "banner", fontName=FONT_BOLD, fontSize=8.6, leading=11.0, textColor=color))]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LINEBEFORE", (0, 0), (0, 0), 2.4, color),
    ]))
    return t


def _key_box(text: str, color=None, bg=None) -> Table:
    """One-sentence plain-language summary of what a page tells the reader."""
    accent = color or TEAL
    fill = bg or TEAL_LIGHT
    para = Paragraph(f"<b>What this page tells you:</b> {text}", STYLE["key"])
    t = Table([[para]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), fill),
        ("LINEBEFORE", (0, 0), (0, 0), 2.6, accent),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return t


def _caption(text: str) -> Paragraph:
    return _p(text, "caption")


def _bullets(items: List[str]) -> List[Paragraph]:
    return [Paragraph(_clean(item), STYLE["bullet"], bulletText="•") for item in items]


def _bullets_html(items: List[str], style: str = "bullet") -> List[Paragraph]:
    """Bullets whose items already contain trusted ReportLab markup (e.g. <b>)."""
    return [Paragraph(item, STYLE[style], bulletText="•") for item in items]


def _tiles(metrics: List[Tuple[str, str, Optional[str]]]) -> Table:
    """metrics = [(value, label, sub)] rendered as a single row of KPI tiles."""
    cells_values = []
    cells_labels = []
    for item in metrics:
        value, label = item[0], item[1]
        sub = item[2] if len(item) > 2 else None
        cells_values.append(Paragraph(_clean(value), STYLE["tile_value"]))
        lbl = f"<b>{_clean(label)}</b>"
        if sub:
            lbl += f"<br/>{_clean(sub)}"
        cells_labels.append(Paragraph(lbl, STYLE["tile_label"]))
    t = Table([cells_values, cells_labels], colWidths=[CONTENT_W / len(metrics)] * len(metrics))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PAPER_SOFT),
        ("BOX", (0, 0), (-1, -1), 0.5, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
        ("TOPPADDING", (0, 1), (-1, 1), 0),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


class _JumpButton(Flowable):
    """Clickable PDF button that jumps to an internal page destination."""

    def __init__(self, label: str, destination: str, width: float = 230.0,
                 height: float = 26.0, arrow: str = "→", icon_left: bool = False) -> None:
        super().__init__()
        self.label = label
        self.destination = destination
        self.width = width
        self.height = height
        self.arrow = arrow
        self.icon_left = icon_left

    def wrap(self, availWidth: float, availHeight: float) -> Tuple[float, float]:
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        c.saveState()
        c.setFillColor(TEAL)
        c.setStrokeColor(TEAL)
        c.roundRect(0, 0, self.width, self.height, 4.5, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont(FONT_BOLD, 8.8)
        if self.icon_left:
            c.setFont(FONT_BOLD, 10.5)
            c.drawString(11, (self.height - 10.5) / 2.0 + 1.1, self.arrow)
            c.setFont(FONT_BOLD, 8.8)
            c.drawString(27, (self.height - 8.8) / 2.0 + 1.1, self.label)
        else:
            c.drawString(11, (self.height - 8.8) / 2.0 + 1.1, self.label)
            c.setFont(FONT_BOLD, 10.5)
            c.drawRightString(self.width - 10, (self.height - 10.5) / 2.0 + 1.1, self.arrow)
        # Invisible clickable rectangle over the whole pill (internal GoTo link).
        c.linkRect("", self.destination, (0, 0, self.width, self.height),
                   relative=1, thickness=0)
        c.restoreState()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _hourly(elmer: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(elmer.get("hourly_data") or [])


def _annotate_point(ax, xi: float, yi: float, text: str, color: str, offset: Tuple[float, float]) -> None:
    ax.scatter([xi], [yi], s=18, color=color, zorder=6, edgecolors="white", linewidths=0.7)
    ax.annotate(
        text, (xi, yi), xytext=offset, textcoords="offset points",
        fontsize=6.4, fontweight="bold", color=color, zorder=7,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, lw=0.5, alpha=0.9),
        arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=0, shrinkB=2),
    )


def _temp_chart(baseline: Dict[str, Any], modified: Optional[Dict[str, Any]] = None,
                design: Optional[Dict[str, Any]] = None, figsize=(7.35, 2.55)) -> io.BytesIO:
    """Hourly indoor/outdoor temperature + solar gain chart (Elmer values only)."""
    base_pts = _hourly(baseline)
    mod_pts = _hourly(modified) if modified else []
    hours = [p.get("hour", i) for i, p in enumerate(base_pts)]
    labels = [str(p.get("time_label") or f"{h:02d}:00") for h, p in zip(hours, base_pts)]
    x = list(range(len(base_pts)))

    fig = Figure(figsize=figsize, dpi=170)
    ax = fig.add_subplot(111)

    outdoor = [float(p["outdoor_temp_c"]) for p in base_pts]
    base_in = [float(p["indoor_temp_c"]) for p in base_pts]
    mod_in = [float(p["indoor_temp_c"]) for p in mod_pts] if mod_pts else []

    ax.plot(x, outdoor, color="#64748B", lw=1.4, ls="--", label="Outdoor air (design day)")
    ax.plot(x, base_in, color="#DC2626", lw=2.0, label="Existing indoor air (Elmer)")
    if mod_in:
        ax.plot(x[:len(mod_in)], mod_in, color="#0F766E", lw=2.0, label="Modified indoor air (Elmer)")

    ys = outdoor + base_in + mod_in
    lo, hi = min(ys), max(ys)
    pad = max(1.6, 0.20 * max(1.0, hi - lo))
    y_bot, y_top = lo - pad, hi + pad * 1.25
    ax.set_ylim(y_bot, y_top)

    # Comfort band (only drawn when it actually falls inside the visible range)
    handles, legend_labels = [], []
    band_visible = lo - pad < 27.0 and hi + pad > 18.0
    if band_visible:
        b_lo, b_hi = max(18.0, y_bot), min(27.0, y_top)
        ax.axhspan(b_lo, b_hi, color="#22C55E", alpha=0.10, lw=0, zorder=0)
        ax.axhline(18.0, color="#16A34A", lw=0.8, ls=":", alpha=0.8)
        ax.axhline(27.0, color="#16A34A", lw=0.8, ls=":", alpha=0.8)
        ax.text(x[-1], 18.0, " 18 °C comfort floor", ha="right", va="bottom", fontsize=6.0, color="#15803D")
        handles.append(Patch(facecolor="#22C55E", alpha=0.25, label="Comfort band (18–27 °C)"))

    # Solar heat gain bars on the secondary axis
    ax2 = ax.twinx()
    solar = [float(p.get("solar_gain_w", 0.0) or 0.0) for p in base_pts]
    bars = ax2.bar(x, solar, width=0.72, color="#F59E0B", alpha=0.30, label="Solar heat through windows")
    ax2.set_ylim(0, max(50.0, (max(solar) if solar else 50.0) * 2.6))
    ax2.set_ylabel("Solar heat through windows (W)", fontsize=6.9, color="#B45309", labelpad=4)
    ax2.tick_params(axis="y", labelsize=6.4, colors="#B45309")
    for sp in ("top", "left", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["right"].set_color("#B45309")

    step = max(1, len(x) // 12)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(labels[::step], fontsize=6.5)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_xlabel("Time of day (24-hour clock)", fontsize=7.0, labelpad=3)
    ax.set_ylabel("Air temperature (°C)", fontsize=7.0, labelpad=4)
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Direct value labels on the coldest / warmest indoor points
    i_min, i_max = base_in.index(min(base_in)), base_in.index(max(base_in))
    _annotate_point(ax, x[i_min], base_in[i_min], f"Coldest {base_in[i_min]:.1f} °C · {labels[i_min]}",
                    "#991B1B", (10, -15))
    _annotate_point(ax, x[i_max], base_in[i_max], f"Warmest {base_in[i_max]:.1f} °C · {labels[i_max]}",
                    "#991B1B", (-8, 12))
    if mod_in:
        xm = x[:len(mod_in)]
        j_min, j_max = mod_in.index(min(mod_in)), mod_in.index(max(mod_in))
        _annotate_point(ax, xm[j_min], mod_in[j_min], f"Modified min {mod_in[j_min]:.1f} °C",
                        "#115E59", (-4, -17))
        _annotate_point(ax, xm[j_max], mod_in[j_max], f"Modified max {mod_in[j_max]:.1f} °C",
                        "#115E59", (16, 10))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    all_handles = h1 + h2 + handles
    all_labels = l1 + l2 + legend_labels
    ax.legend(all_handles, all_labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(4, len(all_handles)),
              fontsize=6.9, frameon=False, handlelength=2.0, columnspacing=1.4, handletextpad=0.5)
    fig.tight_layout(pad=0.35)
    return _fig_png(fig)


def _sun_and_compass(sun: Dict[str, Any], design: Dict[str, Any], figsize=(7.35, 2.30)) -> io.BytesIO:
    """Left: sun path (altitude vs solar time). Right: facade compass with sun exposure."""
    from .thermal_simulation.solar_geometry import solar_position

    lat = float(sun.get("latitude", 0.0))
    lon = float(sun.get("longitude", 0.0))
    tz = float(sun.get("timezone_offset_hours", 5.5))
    doy = int(sun.get("day_of_year", 172))
    sunrise = float(sun.get("sunrise_hour", 6.0))
    sunset = float(sun.get("sunset_hour", 18.0))

    fig = Figure(figsize=figsize, dpi=170)
    ax = fig.add_subplot(1, 2, 1)
    hours = [sunrise + (sunset - sunrise) * i / 80.0 for i in range(81)]
    alts, azs = [], []
    for h in hours:
        pos = solar_position(lat, lon, doy, h, tz)
        alts.append(max(0.0, float(pos["altitude_deg"])))
        azs.append(float(pos["azimuth_deg"]))
    ax.fill_between(hours, alts, color="#FDE68A", alpha=0.60, label="Sun above horizon (daylight)")
    ax.plot(hours, alts, color="#D97706", lw=2.0, label="Sun height")
    noon = float(sun.get("solar_noon_hour", (sunrise + sunset) / 2))
    peak = float(sun.get("peak_altitude_deg", max(alts)))
    ax.axvline(noon, color="#0F766E", lw=0.9, ls=":")
    ax.scatter([sunrise, sunset], [0, 0], color="#1E293B", s=16, zorder=5)
    ax.scatter([noon], [peak], color="#DC2626", s=20, zorder=6, edgecolors="white", linewidths=0.7)
    ax.annotate(f"Sunrise {_clock(sunrise)}", (sunrise, 0), xytext=(sunrise - 0.35, peak * 0.26),
                fontsize=6.6, color="#1E293B",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5))
    ax.annotate(f"Sunset {_clock(sunset)}", (sunset, 0), xytext=(sunset - 1.55, peak * 0.26),
                fontsize=6.6, color="#1E293B",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5))
    ax.annotate(f"Solar noon {_clock(noon)}\nhighest sun: {peak:.1f}°",
                (noon, peak), xytext=(noon - 2.6, peak * 0.78), fontsize=6.6, color="#0F766E",
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#0F766E", lw=0.6))
    ax.set_xlim(sunrise - 0.5, sunset + 0.5)
    ax.set_ylim(0, max(15.0, peak * 1.30))
    ax.set_xlabel("Time of day (solar time, hours)", fontsize=7.0, labelpad=3)
    ax.set_ylabel("Sun height above horizon (°)", fontsize=7.0, labelpad=3)
    ax.tick_params(labelsize=6.4)
    ax.grid(True, color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Sun path across the sky on the design day", fontsize=8.0, fontweight="bold", color="#0F172A", pad=5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.2, frameon=False, handlelength=1.4)

    # Compass + facade orientation
    axc = fig.add_subplot(1, 2, 2)
    axc.set_aspect("equal")
    axc.set_xlim(-1.52, 1.52)
    axc.set_ylim(-1.78, 1.42)
    axc.axis("off")
    circle = plt_circle((0, 0), 1.0, fill=False, ec="#94A3B8", lw=1.1)
    axc.add_patch(circle)
    axc.add_patch(plt_circle((0, 0), 0.05, color="#334155"))
    for deg in range(0, 360, 15):
        r = math.radians(deg)
        ln = 0.95 if deg % 90 == 0 else 0.98
        axc.plot([math.sin(r) * ln, math.sin(r)], [math.cos(r) * ln, math.cos(r)], color="#CBD5E1", lw=0.6)
    for name, deg in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
        r = math.radians(deg)
        axc.text(math.sin(r) * 1.24, math.cos(r) * 1.24, name, ha="center", va="center",
                 fontsize=8.4, fontweight="bold", color="#0F172A")

    orientation = float(design.get("orientation_deg", 0.0)) % 360.0
    sides = sun.get("facade_sides") or {}
    side_angles = {
        "front": orientation, "back": (orientation + 180.0) % 360.0,
        "right": (orientation + 90.0) % 360.0, "left": (orientation - 90.0) % 360.0,
    }
    side_names = {"front": "FRONT", "back": "BACK", "right": "RIGHT SIDE", "left": "LEFT SIDE"}
    pref = sun.get("preferred_side")
    for side, az in side_angles.items():
        r = math.radians(az)
        is_pref = side == pref
        col = "#0F766E" if is_pref else "#475569"
        exp = float((sides.get(side) or {}).get("exposure", 0.0))
        length = 0.52 if is_pref else 0.36
        axc.annotate("", xy=(math.sin(r) * length, math.cos(r) * length), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6 if is_pref else 1.2,
                                     shrinkA=0, shrinkB=0), zorder=4)
        label_r = 0.92 if is_pref else 0.90
        tx, ty = math.sin(r) * label_r, math.cos(r) * label_r
        tag = f"{side_names[side]}{' (windows)' if is_pref else ''}\n{az:.0f}° · score {exp:.2f}"
        axc.text(tx, ty, tag, ha="center", va="center", fontsize=5.6 if is_pref else 5.2, color=col,
                 fontweight="bold" if is_pref else "normal", zorder=6, linespacing=1.22)

    # Sun positions (sunrise, noon, sunset) marked on the rim and listed in a readable legend
    sun_marks = ((sunrise, "Sunrise", "#D97706", "o"), (noon, "Solar noon", "#DC2626", "D"),
                 (sunset, "Sunset", "#B45309", "o"))
    legend_handles = []
    for h, label, col, marker in sun_marks:
        pos = solar_position(lat, lon, doy, h, tz)
        az = float(pos["azimuth_deg"])
        r = math.radians(az)
        rr = 0.92
        axc.scatter([math.sin(r) * rr], [math.cos(r) * rr], s=26, color=col, zorder=7,
                    marker=marker, edgecolors="white", linewidths=0.8, label=f"{label} {_clock(h)}")
        legend_handles.append(Patch(facecolor=col, edgecolor="none", label=f"{label} {_clock(h)}"))
    axc.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=3, fontsize=5.9,
               frameon=False, handlelength=0.9, handleheight=0.7, columnspacing=0.9, handletextpad=0.3)
    axc.text(0.5, -0.115, "Arrows point out from each side of the shelter.  Green = side that should carry the main windows.",
             transform=axc.transAxes, ha="center", va="top", fontsize=5.7, color="#475569")
    axc.set_title("Which side of the shelter faces the sun?", fontsize=8.0, fontweight="bold", color="#0F172A", pad=5)
    fig.tight_layout(pad=0.35)
    return _fig_png(fig)


def plt_circle(xy, radius, **kwargs):
    from matplotlib.patches import Circle

    return Circle(xy, radius, **kwargs)


def _clock(hour: float) -> str:
    h = int(hour) % 24
    m = int(round((hour - int(hour)) * 60))
    if m == 60:
        h, m = (h + 1) % 24, 0
    return f"{h:02d}:{m:02d}"


ROLE_COLORS = {
    "living": "#FDBA74",
    "bedroom": "#93C5FD",
    "kitchen": "#FCA5A5",
    "bathroom": "#A5B4FC",
    "store": "#CBD5E1",
}


def _wrap_label(name: str, max_chars: int) -> str:
    if len(name) <= max_chars:
        return name
    if " / " in name:
        left, right = name.split(" / ", 1)
        if " " not in right:
            return f"{left} /\n{right}"
    words = name.split()
    lines: List[str] = []
    cur = ""
    for wd in words:
        trial = (cur + " " + wd).strip()
        if len(trial) <= max_chars or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return "\n".join(lines)


ROLE_LABELS = {
    "living": "Living",
    "bedroom": "Bedroom",
    "kitchen": "Kitchen",
    "bathroom": "Bathroom",
    "store": "Store / service",
}
SIDE_EDGE_NAMES = {"front": "top edge (front)", "back": "bottom edge (back)", "left": "left edge", "right": "right edge"}


def _floorplan_chart(rooms: List[Dict[str, Any]], L: float, W: float, title: str,
                     sun: Optional[Dict[str, Any]] = None, highlight: bool = False,
                     figsize=(3.5, 2.55), glazed_note: str = "", title_size: float = 8.0,
                     show_legend: bool = False, flip_y: bool = False,
                     highlight_side: Optional[str] = None, band_note: str = "") -> io.BytesIO:
    """Scaled 2D floor plan with room names/areas, dimensions and optional sun-side caption.

    ``flip_y`` must be True for uploaded / reviewed rooms (their y runs from the top edge of the
    plan, like image pixels) so the drawing matches the original upload with "front" at the top.
    Proposed rooms are built in y-up plan coordinates and use the default ``flip_y=False``.
    ``highlight_side`` overrides the amber edge (e.g. \"front\" for the uploaded plan's windows).
    """
    fig = Figure(figsize=figsize, dpi=190)
    ax = fig.add_subplot(111)
    left, right = -0.21 * L - 0.30, L + 0.15 * L + 0.22
    bottom, top_m = -0.25 * W - 0.34, W + 0.20 * W + 0.55
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top_m)
    ax.set_aspect("equal")
    ax.axis("off")

    # Outer footprint (same for existing & modified)
    ax.add_patch(Rectangle((0, 0), L, W, facecolor="#FFFFFF", edgecolor="#0F172A", lw=2.0, zorder=5))

    for room in rooms:
        if "x_m" in room:
            x, y, w, h = float(room["x_m"]), float(room["y_m"]), float(room["w_m"]), float(room["h_m"])
        else:
            x = float(room.get("x_norm", 0.0)) * L
            y = float(room.get("y_norm", 0.0)) * W
            w = float(room.get("w_norm", 1.0)) * L
            h = float(room.get("h_norm", 1.0)) * W
        x = max(0.0, min(L, x))
        y = max(0.0, min(W, y))
        w = max(0.0, min(L - x, w))
        h = max(0.0, min(W - y, h))
        if flip_y:
            y = max(0.0, min(W, W - (y + h)))
        if w <= 0 or h <= 0:
            continue
        role = room.get("role", "store")
        col = ROLE_COLORS.get(role, "#E2E8F0")
        ax.add_patch(Rectangle((x, y), w, h, facecolor=col, edgecolor="#334155", lw=1.0, alpha=0.92, zorder=2))

        name = str(room.get("name") or role.title())
        area = room.get("area_m2")
        if area is None:
            area = w * h
        # Label every room, wrapping and shrinking the type for compact spaces.
        area_pt = (w * h) / max(1e-6, L * W)
        axis_pt = 0.86 * figsize[0] * 72.0
        span_m = max(1e-6, right - left)
        pt_per_m = axis_pt / span_m
        avail_w_pt = max(1.0, 0.88 * w * pt_per_m)
        avail_h_pt = max(1.0, 0.86 * h * pt_per_m)
        if area_pt >= 0.22:
            fs = 7.0
        elif area_pt >= 0.12:
            fs = 6.4
        elif area_pt >= 0.07:
            fs = 5.8
        elif area_pt >= 0.045:
            fs = 5.2
        elif area_pt >= 0.03:
            fs = 4.6
        else:
            fs = 4.1
        label = name
        while True:
            max_chars = max(4, int(avail_w_pt / max(1e-6, 0.68 * fs)))
            label = _wrap_label(name, max_chars)
            longest = max(len(ln) for ln in label.split("\n"))
            n_lines = label.count("\n") + 1
            fits_w = longest * 0.68 * fs <= avail_w_pt + 0.4
            fits_h = n_lines * fs * 1.16 <= avail_h_pt + 0.4
            if (fits_w and fits_h) or fs <= 3.6:
                break
            fs -= 0.2
        n_lines = label.count("\n") + 1
        area_fs = max(3.4, fs - 0.8)
        has_room_for_two = h * pt_per_m > (n_lines * fs * 1.16 + area_fs * 1.25)
        dy_top = (0.13 * h if n_lines == 1 else 0.18 * h) if has_room_for_two else 0.0
        ax.text(x + w / 2, y + h / 2 + dy_top, label, ha="center", va="center",
                fontsize=fs, fontweight="bold", color="#0F172A", zorder=6, linespacing=1.08)
        if has_room_for_two:
            ax.text(x + w / 2, y + h / 2 - (0.20 if n_lines == 1 else 0.24) * h,
                    f"{float(area):.1f} m²", ha="center", va="center",
                    fontsize=area_fs, color="#1E293B", zorder=6)

    # Highlight the solar-preferred band edge with an amber strip
    pref = highlight_side or (sun or {}).get("preferred_side")
    if pref == "front":
        ax.plot([0, L], [W, W], color="#D97706", lw=3.4, solid_capstyle="butt", zorder=7)
    elif pref == "back":
        ax.plot([0, L], [0, 0], color="#D97706", lw=3.4, solid_capstyle="butt", zorder=7)
    elif pref == "left":
        ax.plot([0, 0], [0, W], color="#D97706", lw=3.4, solid_capstyle="butt", zorder=7)
    elif pref == "right":
        ax.plot([L, L], [0, W], color="#D97706", lw=3.4, solid_capstyle="butt", zorder=7)

    # Dimension arrows: length along the bottom, width along the left
    off_y = 0.085 * W + 0.12
    ax.annotate("", xy=(0, -off_y), xytext=(L, -off_y),
                arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.0))
    ax.text(L / 2, -off_y - 0.035 * W - 0.10, f"Length {L:.2f} m", ha="center", va="top",
            fontsize=6.4, color="#1E293B", fontweight="bold")
    off_x = 0.085 * L + 0.12
    ax.annotate("", xy=(-off_x, 0), xytext=(-off_x, W),
                arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.0))
    ax.text(-off_x - 0.035 * L - 0.10, W / 2, f"Width {W:.2f} m", ha="center", va="center",
            rotation=90, fontsize=6.4, color="#1E293B", fontweight="bold")

    # Captions above the plan (streets / glazed side + solar band)
    notes: List[str] = []
    if glazed_note:
        notes.append(glazed_note)
    if band_note:
        notes.append(band_note)
    elif sun and pref:
        notes.append(f"Sun-facing band: {SIDE_EDGE_NAMES.get(pref, pref)}  (amber edge)")
    if notes:
        ax.text(L / 2, W + 0.055 * W + 0.12, "\n".join(notes), ha="center", va="bottom",
                fontsize=6.0, color="#0F766E", fontweight="bold", linespacing=1.35)

    ax.set_title(title, fontsize=title_size, fontweight="bold", color="#0F172A", pad=6)

    if show_legend:
        handles = [Patch(facecolor=ROLE_COLORS[k], edgecolor="#334155", lw=0.6, label=lbl)
                   for k, lbl in ROLE_LABELS.items()]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=5, fontsize=5.8,
                   frameon=False, handlelength=1.1, handleheight=0.8, columnspacing=0.8, handletextpad=0.3)
        fig.tight_layout(rect=(0, 0.065, 1, 0.99), pad=0.25)
    else:
        fig.tight_layout(pad=0.25)
    return _fig_png(fig)


def _compass_cardinal(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int(((float(deg) % 360.0) + 22.5) // 45.0) % 8]


def _heat_flow_diagram(bundle: Dict[str, Any], figsize=(7.35, 5.80)) -> io.BytesIO:
    """Top-view 2D plan with arrows showing where heat leaves and enters.

    Every arrow is an Elmer reporting-day average from the same analysis bundle
    used on Page 1: red/orange = heat leaving the shelter (positive watts),
    blue = heat entering (negative watts), amber = solar heat through windows.
    The plan uses the reviewed existing rooms actually modelled by Elmer.
    """
    base = bundle["baseline"]["elmer_result"]
    bd = (bundle["baseline"].get("legacy_result") or {}).get("heat_loss_breakdown") or {}
    design = bundle.get("design") or {}
    sun = bundle.get("sun_analysis") or {}
    layout = bundle.get("layout") or {}
    footprint = layout.get("footprint") or {}
    L = float(footprint.get("length_m") or design.get("length_m") or 4.0)
    W = float(footprint.get("width_m") or design.get("width_m") or 3.0)
    L = max(2.0, L)
    W = max(2.0, W)

    rooms = [dict(r) for r in (layout.get("existing_rooms") or [])]
    if not rooms:
        rooms = [{
            "name": "Shelter (single zone)", "role": "living",
            "x_m": 0.0, "y_m": 0.0, "w_m": L, "h_m": W,
        }]

    fig = Figure(figsize=figsize, dpi=190)
    ax = fig.add_axes([0.012, 0.012, 0.976, 0.976])
    ax.axis("off")

    # Data limits: the plan fills the middle ~46% so the surrounding cards fit.
    x_pad = max(2.55, 0.60 * L)
    y_pad = max(2.25, 0.60 * W)
    x_span = L + 2.0 * x_pad
    y_span = max(W + 2.0 * y_pad, x_span * figsize[1] / figsize[0])
    y_center = W / 2.0
    ax.set_xlim(-x_pad, L + x_pad)
    ax.set_ylim(y_center - y_span / 2.0, y_center + y_span / 2.0)
    ax.set_aspect("equal", adjustable="box")
    # Printed size of one metre inside the plan, used to fit room labels.
    pt_per_m = min(0.976 * figsize[0] * 72.0 / x_span,
                   0.976 * figsize[1] * 72.0 / y_span)

    # Outer footprint + reviewed rooms (same convention as the Page 3 before plan).
    ax.add_patch(Rectangle((0, 0), L, W, facecolor="#FFFFFF", edgecolor="none", zorder=0))
    for room in rooms:
        if "x_m" in room:
            x, y, w, h = (float(room["x_m"]), float(room["y_m"]),
                          float(room["w_m"]), float(room["h_m"]))
        else:
            x = float(room.get("x_norm", 0.0)) * L
            y = float(room.get("y_norm", 0.0)) * W
            w = float(room.get("w_norm", 1.0)) * L
            h = float(room.get("h_norm", 1.0)) * W
        x = max(0.0, min(L, x))
        y = max(0.0, min(W, y))
        w = max(0.0, min(L - x, w))
        h = max(0.0, min(W - y, h))
        # Existing/reviewed rooms use image coordinates (y from top edge).
        y = W - (y + h)
        if w <= 0.0 or h <= 0.0:
            continue
        role = room.get("role", "store")
        color = ROLE_COLORS.get(role, "#E2E8F0")
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="#334155",
                               lw=0.9, alpha=0.92, zorder=1))
        name = str(room.get("name") or role.title())
        area = room.get("area_m2")
        if area is None:
            area = w * h
        # Label every room, wrapping and shrinking the type to fit compact spaces.
        share = (w * h) / max(1e-9, L * W)
        if share >= 0.20:
            fs = 7.0
        elif share >= 0.10:
            fs = 6.2
        elif share >= 0.05:
            fs = 5.4
        elif share >= 0.025:
            fs = 4.7
        else:
            fs = 4.2
        avail_w_pt = max(1.0, 0.88 * w * pt_per_m)
        avail_h_pt = max(1.0, 0.86 * h * pt_per_m)
        label = name
        while True:
            max_chars = max(4, int(avail_w_pt / max(1e-6, 0.55 * fs)))
            label = _wrap_label(name, max_chars)
            longest = max(len(ln) for ln in label.split("\n"))
            n_lines = label.count("\n") + 1
            fits_w = longest * 0.55 * fs <= avail_w_pt + 0.4
            fits_h = n_lines * fs * 1.14 <= avail_h_pt + 0.4
            if (fits_w and fits_h) or fs <= 3.2:
                break
            fs -= 0.2
        n_lines = label.count("\n") + 1
        area_fs = max(3.8, fs - 0.9)
        has_room_for_two = h * pt_per_m > (n_lines * fs * 1.14 + area_fs * 1.25)
        dy = (0.14 * h if n_lines == 1 else 0.18 * h) if has_room_for_two else 0.0
        ax.text(x + w / 2.0, y + h / 2.0 + dy, label, ha="center", va="center",
                fontsize=fs, fontweight="bold", color="#0F172A", zorder=5,
                linespacing=1.08)
        if has_room_for_two:
            ax.text(x + w / 2.0, y + h / 2.0 - (0.20 if n_lines == 1 else 0.24) * h,
                    f"{float(area):.1f} m²", ha="center", va="center",
                    fontsize=area_fs, color="#1E293B", zorder=5)

    ax.add_patch(Rectangle((0, 0), L, W, facecolor="none", edgecolor="#0F172A",
                           lw=2.6, zorder=6))

    # Existing main-window strip on the front (top) facade.
    strip_x0, strip_x1 = 0.30 * L, 0.74 * L
    ax.plot([strip_x0, strip_x1], [W, W], color="#0369A1", lw=6.2,
            solid_capstyle="butt", zorder=7)
    ax.plot([strip_x0, strip_x1], [W, W], color="#BAE6FD", lw=2.4,
            solid_capstyle="butt", zorder=8)
    ax.text((strip_x0 + strip_x1) / 2.0, W - 0.17, "MAIN WINDOWS · FRONT FACADE",
            ha="center", va="top", fontsize=4.9, fontweight="bold",
            color="#0369A1", zorder=9)

    orientation = float(design.get("orientation_deg", 0.0)) % 360.0
    old_cardinal = _compass_cardinal(orientation)
    ax.text(L * 0.64, -0.16,
            f"TOP VIEW  ·  front (top) edge faces {old_cardinal} ({orientation:.0f}°)\n"
            "existing main windows on the front facade",
            ha="center", va="top", fontsize=5.4, color="#334155", zorder=9,
            linespacing=1.25)

    # Card grid in axes fraction coordinates (music around the plan).
    cw, ch = 0.235, 0.165
    lx, rx = 0.012, 0.988 - cw
    ty, my, by = 0.982 - ch, 0.500 - ch / 2.0, 0.018
    OUT_C, OUT_BG = "#B91C1C", "#FEF2F2"
    IN_C, IN_BG = "#0369A1", "#E0F2FE"
    SOL_C, SOL_BG = "#B45309", "#FEF3C7"

    def data_to_axes(x: float, y: float) -> Tuple[float, float]:
        px, py = ax.transData.transform((x, y))
        return tuple(ax.transAxes.inverted().transform((px, py)))  # type: ignore[return-value]

    def border_point(x0: float, y0: float, w: float, h: float,
                     tx: float, ty_ax: float) -> Tuple[float, float]:
        cx, cy = x0 + w / 2.0, y0 + h / 2.0
        dx, dy = tx - cx, ty_ax - cy
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return cx, cy
        sx = (w / 2.0) / abs(dx) if abs(dx) > 1e-12 else float("inf")
        sy = (h / 2.0) / abs(dy) if abs(dy) > 1e-12 else float("inf")
        s = min(sx, sy)
        return cx + dx * s, cy + dy * s

    def card(x0: float, y0: float, title: str, value: str, detail: str,
             color: str, bg: str, value_size: float = 8.7) -> None:
        ax.add_patch(FancyBboxPatch(
            (x0, y0), cw, ch, boxstyle="round,pad=0.003,rounding_size=0.012",
            transform=ax.transAxes, facecolor=bg, edgecolor=color, lw=1.0,
            zorder=9))
        cx = x0 + cw / 2.0
        ax.text(cx, y0 + ch * 0.79, title, transform=ax.transAxes, ha="center",
                va="center", fontsize=5.9, fontweight="bold", color=color, zorder=10)
        ax.text(cx, y0 + ch * 0.49, value, transform=ax.transAxes, ha="center",
                va="center", fontsize=value_size, fontweight="bold", color=color,
                zorder=10)
        ax.text(cx, y0 + ch * 0.19, detail, transform=ax.transAxes, ha="center",
                va="center", fontsize=5.3, color="#334155", zorder=10)

    def connect(x0: float, y0: float, target: Tuple[float, float], is_out: bool,
                color: str, rad: float = 0.0) -> None:
        tx, ty_ax = data_to_axes(*target)
        bx, by = border_point(x0, y0, cw, ch, tx, ty_ax)
        start, end = ((tx, ty_ax), (bx, by)) if is_out else ((bx, by), (tx, ty_ax))
        ax.add_patch(FancyArrowPatch(
            start, end, transform=ax.transAxes, arrowstyle="-|>",
            mutation_scale=16.5, lw=3.1, color=color,
            connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0,
            zorder=8, alpha=0.95, capstyle="round", joinstyle="round"))

    def _watts(key: str) -> Optional[float]:
        try:
            return float(bd.get(key))
        except (TypeError, ValueError):
            return None

    def _pct(key: str) -> str:
        return _fmt(bd.get(key), 1, "%")

    paths = {
        "walls": (_watts("walls_watts"), _pct("walls_percent")),
        "roof": (_watts("roof_watts"), _pct("roof_percent")),
        "windows": (_watts("windows_watts"), _pct("windows_percent")),
        "ground": (_watts("ground_watts"), _pct("ground_percent")),
    }

    # 1. Opaque walls (left-middle card -> left wall edge)
    wall_w, wall_pct = paths["walls"]
    is_out = wall_w is None or wall_w >= 0
    wcol, wbg = (OUT_C, OUT_BG) if is_out else (IN_C, IN_BG)
    card(lx, my, "OPAQUE WALLS",
         f"{_signed(wall_w, 1)} W  {'OUT' if is_out else 'IN'}",
         f"{wall_pct} share · solid wall faces", wcol, wbg)
    connect(lx, my, (0.0, W * 0.50), is_out, wcol)

    # 2. Solar heat through the windows (top-left card -> window strip, always IN)
    solar_kwh = base.get("total_solar_gain_kwh")
    card(lx, ty, "SUN THROUGH WINDOWS",
         f"{_fmt(solar_kwh, 2)} kWh  IN",
         "24 h total · free heat through glass", SOL_C, SOL_BG, value_size=8.2)
    connect(lx, ty, (strip_x0 + 0.22 * (strip_x1 - strip_x0), W), False, SOL_C, rad=0.10)

    # 3. Windows + draughts (top-right card -> window strip)
    win_w, win_pct = paths["windows"]
    is_out = win_w is None or win_w >= 0
    wcol, wbg = (OUT_C, OUT_BG) if is_out else (IN_C, IN_BG)
    card(rx, ty, "WINDOWS + DRAUGHTS",
         f"{_signed(win_w, 1)} W  {'OUT' if is_out else 'IN'}",
         f"{win_pct} share · glass + air leakage", wcol, wbg)
    connect(rx, ty, (strip_x0 + 0.72 * (strip_x1 - strip_x0), W), is_out, wcol, rad=-0.10)

    # 4. Roof (right-middle card -> roof plane inside top-right corner)
    roof_w, roof_pct = paths["roof"]
    is_out = roof_w is None or roof_w >= 0
    wcol, wbg = (OUT_C, OUT_BG) if is_out else (IN_C, IN_BG)
    card(rx, my, "ROOF (PLANE ABOVE)",
         f"{_signed(roof_w, 1)} W  {'OUT' if is_out else 'IN'}",
         f"{roof_pct} share · vertical path through roof", wcol, wbg, value_size=8.0)
    connect(rx, my, (L - 0.25, W - 0.25), is_out, wcol)

    # 5. Floor / ground (bottom-left card -> floor plane inside bottom-left)
    gr_w, gr_pct = paths["ground"]
    is_out = gr_w is None or gr_w >= 0
    wcol, wbg = (OUT_C, OUT_BG) if is_out else (IN_C, IN_BG)
    card(lx, by, "FLOOR / GROUND (BELOW)",
         f"{_signed(gr_w, 1)} W  {'OUT' if is_out else 'IN'}",
         f"{gr_pct} share · vertical path through floor", wcol, wbg, value_size=8.0)
    connect(lx, by, (0.25, 0.25), is_out, wcol)

    # 6. Legend card (bottom-right)
    ax.add_patch(FancyBboxPatch(
        (rx, by), cw, ch, boxstyle="round,pad=0.003,rounding_size=0.012",
        transform=ax.transAxes, facecolor="#F0FDFA", edgecolor="#0F766E", lw=1.0,
        zorder=9))
    cx = rx + cw / 2.0
    ax.text(cx, by + ch * 0.80, "HOW TO READ THE ARROWS", transform=ax.transAxes,
            ha="center", va="center", fontsize=5.8, fontweight="bold",
            color="#0F766E", zorder=10)
    ax.text(cx, by + ch * 0.56, "OUT  = heat leaving the shelter", transform=ax.transAxes,
            ha="center", va="center", fontsize=5.5, fontweight="bold",
            color=OUT_C, zorder=10)
    ax.text(cx, by + ch * 0.34, "IN  = heat entering the shelter", transform=ax.transAxes,
            ha="center", va="center", fontsize=5.5, fontweight="bold",
            color=IN_C, zorder=10)
    ax.text(cx, by + ch * 0.13, "Solar = free heat through glass (amber)", transform=ax.transAxes,
            ha="center", va="center", fontsize=5.1, color=SOL_C, zorder=10)

    return _fig_png(fig)


def _materials_bar_chart(material_strategy: Dict[str, Any], figsize=(3.55, 2.25)) -> io.BytesIO:
    """Grouped bars comparing existing vs recommended R-value for each envelope layer."""
    rec = material_strategy.get("recommended") or {}
    existing = material_strategy.get("existing") or {}
    labels, ex_vals, rec_vals = [], [], []
    for key, label in (("wall", "Wall"), ("roof", "Roof"), ("insulation", "Insulation")):
        ex_r = (existing.get(key) or {}).get("r_value_m2k_w")
        rc_r = (rec.get(key) or {}).get("r_value_m2k_w")
        labels.append(label)
        ex_vals.append(float(ex_r) if ex_r else 0.0)
        rec_vals.append(float(rc_r) if rc_r else 0.0)
    fig = Figure(figsize=figsize, dpi=180)
    ax = fig.add_subplot(111)
    x = list(range(len(labels)))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], ex_vals, width=w, color="#94A3B8", edgecolor="#64748B", lw=0.5, label="Existing design")
    b2 = ax.bar([i + w / 2 for i in x], rec_vals, width=w, color="#0F766E", edgecolor="#115E59", lw=0.5, label="Recommended design")
    top = max([*ex_vals, *rec_vals, 1.0])
    for bars, vals, color in ((b1, ex_vals, "#334155"), (b2, rec_vals, "#0F766E")):
        for bar, val in zip(bars, vals):
            if val <= 0.001:
                ax.text(bar.get_x() + bar.get_width() / 2, top * 0.025, "none", ha="center", va="bottom",
                        fontsize=6.0, color="#B91C1C", rotation=90, fontweight="bold")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.025, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=6.4, color=color, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylabel("R-value (m²K/W)  →  higher is better", fontsize=6.8)
    ax.tick_params(axis="y", labelsize=6.2)
    ax.legend(fontsize=6.3, frameon=False, ncol=2, loc="upper left")
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_ylim(0, top * 1.30)
    ax.set_title("Heat resistance of each layer (R-value)", fontsize=8.0, fontweight="bold", color="#0F172A", pad=6)
    fig.tight_layout(pad=0.3)
    return _fig_png(fig)


# ---------------------------------------------------------------------------
# Page builders
# ---------------------------------------------------------------------------
def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    page = canvas.getPageNumber()
    # Named destinations for the internal page-jump buttons (Page 1 <-> Page 6).
    if page == 1:
        canvas.bookmarkPage(PAGE1_DEST, fit="Fit")
    if page == HEATFLOW_PAGE_NUMBER:
        canvas.bookmarkPage(HEATFLOW_DEST, fit="Fit")
    # top rule + brand
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 7.5 * mm, PAGE_W, 7.5 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont(FONT_BOLD, 7.0)
    canvas.drawString(MARGIN_X, PAGE_H - 5.2 * mm, "AASHRAY  |  Climate-Responsive Shelter Dossier  |  DRDO SIH26051")
    canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 5.2 * mm,
                           f"Page {page} of {REPORT_PAGE_COUNT}  -  "
                           f"{PAGE_TITLES[min(page - 1, REPORT_PAGE_COUNT - 1)]}")
    # footer
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_X, 9.5 * mm, PAGE_W - MARGIN_X, 9.5 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont(FONT, 6.2)
    aid = str(getattr(doc, "_aashray_analysis_id", "n/a"))
    canvas.drawString(MARGIN_X, 6.3 * mm,
                      f"Generated {doc._aashray_generated_at}  |  Engine: Elmer FEM HeatSolve 3D transient  |  Analysis {aid[:18]}")
    canvas.drawRightString(PAGE_W - MARGIN_X, 6.3 * mm, "Elmer FEM outputs + verified material data only")
    canvas.restoreState()


def _page1(bundle: Dict[str, Any]) -> List[Any]:
    base = bundle["baseline"]["elmer_result"]
    weather = base.get("weather_provenance") or {}
    rw = base.get("reporting_window") or {}
    crit = base.get("critical_points") or {}
    design = bundle["design"]
    climate = bundle.get("climate") or {}
    story: List[Any] = []

    story.append(_p("Page 1  |  Thermal Calculation", "h1"))
    story.append(_p(
        f"<b>{_clean(design.get('name'))}</b> · {_clean(climate.get('name'))} ({_clean(climate.get('design_day'))}) · "
        f"Footprint {_fmt(design.get('length_m'), 2)} × {_fmt(design.get('width_m'), 2)} × {_fmt(design.get('height_m'), 2)} m · "
        f"{_clean(base.get('engine_used') or 'Elmer FEM HeatSolve')} · reporting day after {rw.get('spin_up_days', 0)} warm-up days.", "sub"))

    mean_in = base.get("mean_indoor_temp_c")
    mean_out = base.get("mean_outdoor_temp_c")
    diff_txt = ""
    try:
        d = float(mean_in) - float(mean_out)
        diff_txt = (f" That is <b>{abs(d):.2f} °C {'warmer' if d >= 0 else 'cooler'}</b> than the outdoor daily average of "
                    f"{_fmt(mean_out, 2)} °C.")
    except (TypeError, ValueError):
        pass
    story.append(_key_box(
        f"On the coldest design day the indoor air averages <b>{_fmt(mean_in, 2)} °C</b>.{diff_txt} "
        f"Over 24 hours the envelope loses <b>{_fmt(base.get('total_heat_loss_kwh'), 2)} kWh</b> of heat, while sunlight "
        f"through the windows brings in <b>{_fmt(base.get('total_solar_gain_kwh'), 2)} kWh</b> of free heat. "
        "The chart below shows this hour by hour; the button further down opens a 2D top view of the house "
        "with arrows for every path where heat leaves or enters."))
    story.append(Spacer(1, 4))

    story.append(_tiles([
        (_fmt(mean_in, 2, " °C"), "Mean indoor air", "24-hour average"),
        (_fmt(base.get("min_indoor_temp_c"), 2, " °C"), "Coldest indoor air",
         f"at {crit.get('coldest_indoor', {}).get('time_label', 'n/a')}"),
        (_fmt(base.get("max_indoor_temp_c"), 2, " °C"), "Warmest indoor air",
         f"at {crit.get('warmest_indoor', {}).get('time_label', 'n/a')}"),
        (_fmt(mean_out, 2, " °C"), "Mean outdoor air", "design day"),
        (_fmt(base.get("total_heat_loss_kwh"), 2, " kWh"), "Heat lost in 24 h", "through the envelope"),
        (_fmt(base.get("total_solar_gain_kwh"), 2, " kWh"), "Solar heat gained", "through the windows"),
        (_fmt(base.get("thermal_damping_ratio"), 3), "Damping ratio", "1 − indoor / outdoor swing"),
        (_fmt(base.get("thermal_lag_hours"), 1, " h"), "Thermal lag", "indoor peak lags outdoors"),
    ]))
    story.append(Spacer(1, 4))

    story.append(_p("Hourly indoor vs outdoor temperature and free solar heat", "h2"))
    story.append(_png_image(_temp_chart(base), CONTENT_W))
    story.append(_caption(
        "<b>Figure 1 — How to read it:</b> the red line is the indoor air temperature computed by Elmer (°C, left axis); "
        "the grey dashed line is the outdoor air on the design day; the amber bars show the solar heat entering through the "
        "windows (watts, right axis). The boxed labels on the red line mark Elmer's coldest and warmest hours."))

    # Where heat goes: instead of a table, a short plain-language line + a
    # clickable button that jumps to the full-page 2D top-view heat-flow map.
    legacy = bundle["baseline"]["legacy_result"]
    bd = legacy.get("heat_loss_breakdown") or {}
    out_bits: List[str] = []
    in_bits: List[str] = []
    net_flux = 0.0
    for label, pct_key, w_key in (
        ("opaque walls", "walls_percent", "walls_watts"),
        ("the roof", "roof_percent", "roof_watts"),
        ("windows + draughts", "windows_percent", "windows_watts"),
        ("the floor / ground", "ground_percent", "ground_watts"),
    ):
        try:
            watts = float(bd.get(w_key))
        except (TypeError, ValueError):
            continue
        net_flux += watts
        pct_txt = _fmt(bd.get(pct_key), 1, "%")
        bit = f"{label} <b>{_signed(watts, 1)} W</b> ({pct_txt})"
        (out_bits if watts >= 0 else in_bits).append(bit)
    flow_bits: List[str] = []
    if out_bits:
        flow_bits.append("leaving through " + ", ".join(out_bits))
    if in_bits:
        flow_bits.append("entering through " + ", ".join(in_bits))
    flow_summary = "; ".join(flow_bits) if flow_bits else "heat-flow breakdown is not available in this analysis bundle"
    story.append(_p("Where heat goes — open the 2D map", "h2"))
    story.append(_p(
        f"Average heat flow on the reporting day ({_signed(net_flux, 1)} W net outward): {flow_summary}. "
        "The button below jumps to a full-page 2D top view of the house showing every path as an arrow — "
        "red/orange arrows leave the house, blue arrows enter it.", "body_small"))
    story.append(Spacer(1, 2.5))
    story.append(_JumpButton(
        f"Open the 2D heat-flow map (Page {HEATFLOW_PAGE_NUMBER})", HEATFLOW_DEST, width=238.0))
    story.append(Spacer(1, 2))
    story.append(_p(
        "This button is a live link inside the PDF. The 24-hour loss adds only hours when the shelter loses heat, so "
        "night-time losses are not cancelled by daytime sunshine.", "note"))

    story.append(_p("How Elmer calculated these numbers", "h2"))
    sm = base.get("solver_metadata") or {}
    sun = bundle.get("sun_analysis") or {}
    method_bits = [
        f"<b>Solver &amp; mesh:</b> {_clean(sm.get('solver_version') or 'Elmer FEM')} HeatSolve solves the 3D heat equation "
        f"on a mesh of {sm.get('mesh_nodes', 0):,} nodes, {sm.get('mesh_elements', 0):,} volume elements and "
        f"{sm.get('mesh_boundary_elements', 0):,} boundary elements, one step per hour for "
        f"{rw.get('total_simulated_hours', 24)} h ({rw.get('spin_up_days', 0)} warm-up days + 24 h reporting day).",
        f"<b>Weather at the surfaces:</b> outdoor air temperature, wind and sunshine come from the verified design-day "
        f"weather file ({_clean(weather.get('source_name', climate.get('source_name', 'TMY')))}). Heat transfer at the "
        f"outside surface is 22 W/m²K and at the inside surface 8 W/m²K; the ground coupling factor is 0.7; internal "
        f"gains and air leakage are taken from the Design settings.",
        f"<b>Sun through the windows:</b> sun position is computed with NOAA/Spencer equations for latitude "
        f"{_fmt(sun.get('latitude'), 2)}° N, longitude {_fmt(sun.get('longitude'), 2)}° E on day {sun.get('day_of_year', 'n/a')} "
        f"(sunrise {_clock(float(sun.get('sunrise_hour', 6)))}, sunset {_clock(float(sun.get('sunset_hour', 18)))}). "
        f"A share of the sunlight (SHGC) passes the glass and is added as heat inside the room.",
        f"<b>Reporting window:</b> hourly results and 3D fields are taken from the final 24 h "
        f"({rw.get('report_start_label', '00:00')}–{rw.get('report_end_label', '23:00')}); the warm-up days are excluded. "
        f"The coldest, warmest and peak-loss hours are read from the data, not fixed in advance.",
    ]
    story.extend(_bullets_html(method_bits))
    story.append(Spacer(1, 1.5))
    story.append(_p(
        "Every temperature, heat flow and solar gain in this report is a direct Elmer output; the comparison and checks "
        "on Page 5 use the same reporting day.", "note"))
    return story


def _room_mix_phrase(rooms: List[Dict[str, Any]], zone: Optional[str] = None) -> str:
    """Human list of room names with duplicate counts, e.g. 'Store / Buffer x4'."""
    counts: Dict[str, int] = {}
    for room in rooms or []:
        if zone and room.get("zone") != zone:
            continue
        name = str(room.get("name") or room.get("role") or "Room").strip() or "Room"
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return "Habitable rooms" if zone == "primary_habitable" else "Service rooms"
    parts = [name if c == 1 else f"{name} x{c}" for name, c in counts.items()]
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _habitable_label(rooms: List[Dict[str, Any]]) -> str:
    return _room_mix_phrase(rooms, "primary_habitable")


def _buffer_label(rooms: List[Dict[str, Any]]) -> str:
    return _room_mix_phrase(rooms, "buffer_service")


def _page2(bundle: Dict[str, Any]) -> List[Any]:
    sun = bundle["sun_analysis"]
    design = bundle["design"]
    layout = bundle["layout"]
    profile = bundle.get("climate_profile") or {}
    climate = bundle.get("climate") or {}
    story: List[Any] = []

    story.append(_p("Page 2  |  Sun Orientation & Ideal Room Placement", "h1"))
    story.append(_p(
        f"Climate type: <b>{_clean(profile.get('label'))}</b> · Mean outdoor temperature {_fmt(profile.get('mean_outdoor_c'), 2)} °C, "
        f"day-to-night swing {_fmt(profile.get('diurnal_swing_c'), 2)} °C · Design day: {_clean(climate.get('design_day'))} · "
        f"Location: {_fmt(sun.get('latitude'), 2)}° N, {_fmt(sun.get('longitude'), 2)}° E", "sub"))

    exp_side = sun.get("preferred_side")
    buffer_side = sun.get("buffer_side")
    sides = sun.get("facade_sides") or {}
    best_side = sun.get("best_side")
    least_side = sun.get("least_side")
    pref_az = (sides.get(exp_side) or {}).get("azimuth_deg")
    rec_card = _clean(sun.get("recommended_cardinal"))
    cardinal_full = {"N": "due North", "E": "due East", "S": "due South", "W": "due West"}.get(str(sun.get("recommended_cardinal")), "")
    side_phrase = {"front": "front side (top edge of the plan)", "back": "back side (bottom edge of the plan)",
                   "left": "left side", "right": "right side"}
    proposed_rooms_page2 = layout.get("proposed_rooms") or []
    hab_label = _habitable_label(proposed_rooms_page2)
    buf_label = _buffer_label(proposed_rooms_page2)
    hab_verb = "is" if "," not in hab_label and " and " not in hab_label else "are"
    buf_verb = "is" if "," not in buf_label and " and " not in buf_label else "are"
    key_side = {"front": "front (top) edge", "back": "back (bottom) edge", "left": "left edge", "right": "right edge"}
    story.append(_key_box(
        f"The sun rises at <b>{_clock(float(sun.get('sunrise_hour', 6)))}</b> and sets at "
        f"<b>{_clock(float(sun.get('sunset_hour', 18)))}</b>, reaching only <b>{_fmt(sun.get('peak_altitude_deg'), 1)}°</b> at midday. "
        f"For this {_clean(str(profile.get('climate_class', '')).replace('_', ' '))} climate the main windows should face "
        f"<b>{_fmt(sun.get('recommended_orientation_deg'), 0)}° ({rec_card} – {cardinal_full})</b>. So {_clean(hab_label)} {hab_verb} on the "
        f"<b>{_clean(key_side.get(exp_side, exp_side))}</b>, with {_clean(buf_label)} as a buffer on the "
        f"<b>{_clean(key_side.get(buffer_side, buffer_side))}</b>."))
    story.append(Spacer(1, 3))

    story.append(_tiles([
        (_clock(float(sun.get("sunrise_hour", 6.0))), "Sunrise", "solar time"),
        (_clock(float(sun.get("sunset_hour", 18.0))), "Sunset", "solar time"),
        (_fmt(sun.get("daylight_hours"), 2, " h"), "Daylight", "sun above horizon"),
        (_fmt(sun.get("peak_altitude_deg"), 1, "°"), "Highest sun", f"at {_clock(float(sun.get('solar_noon_hour', 12.0)))}"),
        (_fmt(float(design.get("orientation_deg", 0.0)), 0, "°") + f" ({_clean(sides.get('front', {}).get('cardinal', ''))})",
         "Existing windows face", "0° = N, 90° = E"),
        (_fmt(sun.get("recommended_orientation_deg"), 0, "°") + f" ({rec_card})",
         "Recommended facing", "best for this climate"),
        (_clean(sun.get("best_cardinal", "n/a")), "Most sunlit side", "sunniest direction"),
        (_clean(sun.get("least_cardinal", "n/a")), "Least sunlit side", "shadiest direction"),
    ]))
    story.append(Spacer(1, 3))

    story.append(_png_image(_sun_and_compass(sun, design), CONTENT_W))
    story.append(_caption(
        "<b>Figure 2 — How to read it:</b> left, how high the sun climbs through the design day (yellow = daylight). Right, the "
        "four sides of the shelter with their compass direction and sun score (higher = sunnier); the green arrow marks the side "
        "that should carry the main windows."))

    if profile.get("is_cold"):
        band_reason = (
            f"Because this is a heating-dominated site, the habitable band ({_clean(hab_label)}) is placed on the "
            f"{_clean(side_phrase.get(exp_side, exp_side))} facing {rec_card} ({_fmt(pref_az, 0)}° azimuth) so it captures "
            f"low-angle winter sun, while the {_clean(side_phrase.get(buffer_side, buffer_side))} hosts the service buffer "
            f"({_clean(buf_label)}) against the cold, low-sun face."
        )
    elif profile.get("is_hot"):
        band_reason = (
            f"Because this is a cooling-dominated site, the recommended glazing orientation is due "
            f"{rec_card} ({_fmt(sun.get('recommended_orientation_deg'), 0)}°) to avoid direct solar gain. The habitable band "
            f"({_clean(hab_label)}) is placed on the {_clean(side_phrase.get(exp_side, exp_side))} facing that direction "
            f"({_fmt(pref_az, 0)}° azimuth) so occupied rooms stay out of the strongest sun, while the "
            f"{_clean(side_phrase.get(buffer_side, buffer_side))} hosts {_clean(buf_label)} as a thermal buffer on the opposite side."
        )
    else:
        band_reason = (
            f"The habitable band ({_clean(hab_label)}) is placed on the {_clean(side_phrase.get(exp_side, exp_side))} facing "
            f"{rec_card} ({_fmt(pref_az, 0)}° azimuth) with the {_clean(side_phrase.get(buffer_side, buffer_side))} "
            f"used as a service buffer ({_clean(buf_label)})."
        )
    why = _clean(sun.get("recommendation_reason")).replace(" deg", "°").replace("->", "→")
    advice = _clean(sun.get("window_advice")).replace("~", "about ")
    ex_text = (
        f"On the design day the sun rises in the east at {_clock(float(sun.get('sunrise_hour', 6)))} and sets in the west at "
        f"{_clock(float(sun.get('sunset_hour', 18)))}, reaching {_fmt(sun.get('peak_altitude_deg'), 1)}° above the horizon at "
        f"solar noon ({_clock(float(sun.get('solar_noon_hour', 12.0)))}). {why} "
        f"Measured on the existing {_fmt(float(design.get('orientation_deg', 0.0)), 0)}° facade, the {_clean(best_side)} side "
        f"receives the most sun (sun score {_fmt(((sides.get(best_side) or {}).get('exposure')), 2)}) and the "
        f"{_clean(least_side)} side the least ({_fmt(((sides.get(least_side) or {}).get('exposure')), 2)}). {band_reason} {advice}"
    )

    # Explanation (left) + proposed room placement plan (right) side by side
    L2, W2 = float(design.get("length_m", 4.0)), float(design.get("width_m", 3.0))
    plan_fig = _png_image(
        _floorplan_chart(
            layout.get("proposed_rooms") or [], L2, W2, "Recommended room layout (same walls)",
            sun=sun, figsize=(2.85, 2.28), title_size=7.8, show_legend=True,
            glazed_note=f"Main windows: {rec_card} ({_fmt(sun.get('recommended_orientation_deg'), 0)}°)",
        ),
        CONTENT_W * 0.43,
    )
    left = [
        _p("Why this orientation and room layout?", "h2"),
        _p(ex_text, "body_small"),
        Spacer(1, 2),
        _p("Every number above comes from the sun analysis; the plan beside it applies the same rule to your outer walls.", "note"),
    ]
    two_col = Table([[left, plan_fig]], colWidths=[CONTENT_W * 0.57, CONTENT_W * 0.43])
    two_col.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING", (1, 0), (1, 0), 8), ("RIGHTPADDING", (0, 0), (0, 0), 6),
    ]))
    story.append(two_col)
    story.append(Spacer(1, 1))

    story.append(_p("Room-by-room placement plan", "h2"))
    proposed = layout.get("proposed_rooms") or []
    guidance = {g.get("role"): g.get("guidance", "") for g in (layout.get("room_guidance") or [])}
    rows = [[
        Paragraph("Room", STYLE["cell_head"]), Paragraph("Type", STYLE["cell_head"]),
        Paragraph("Area", STYLE["cell_head"]), Paragraph("Where it is placed", STYLE["cell_head"]),
        Paragraph("Why it is placed there", STYLE["cell_head"]),
    ]]
    dense = len(proposed) > 6
    name_style = STYLE["cell_dense_bold"] if dense else STYLE["cell_sm_bold"]
    body_style = STYLE["cell_dense"] if dense else STYLE["cell_sm"]
    for room in proposed:
        rows.append([
            Paragraph(_clean(room.get("name")), name_style),
            Paragraph(_clean(str(room.get("zone", "")).replace("_", " ").title()), body_style),
            Paragraph(_fmt(room.get("area_m2"), 1, " m²"), body_style),
            Paragraph(_clean(room.get("zone_note", "")), body_style),
            Paragraph(_clean(guidance.get(room.get("role"), "")), body_style),
        ])
    story.append(_table(rows, [CONTENT_W * 0.115, CONTENT_W * 0.115, CONTENT_W * 0.075, CONTENT_W * 0.18, CONTENT_W * 0.515],
                        vpad=0.8))
    story.append(Spacer(1, 2))
    story.append(_p(
        "<b>Plan convention:</b> viewed from above, “front” is the top edge (main-window side) and “back” the bottom edge. "
        "Outer walls and floor area stay the same; only the internal rooms and the glazing side change. Elmer models the "
        "shelter as <b>one air zone</b>, so room names describe layout, not separate room temperatures.", "note"))
    return story


def _room_area_summary(rooms: List[Dict[str, Any]]) -> str:
    """Compact area list that still names every room, grouping duplicates."""
    groups: Dict[str, List[float]] = {}
    for room in rooms or []:
        name = str(room.get("name") or room.get("role") or "Room").strip() or "Room"
        area = float(room.get("area_m2") or 0.0)
        groups.setdefault(name, []).append(area)
    parts: List[str] = []
    for name, areas in groups.items():
        if len(areas) == 1:
            parts.append(f"{name} {areas[0]:.1f}")
        else:
            vals = " / ".join(f"{a:.1f}" for a in areas)
            parts.append(f"{name} ×{len(areas)} ({vals})")
    return ("; ".join(parts) + " m²") if parts else "No rooms"


def _page3(bundle: Dict[str, Any]) -> List[Any]:
    layout = bundle["layout"]
    design = bundle["design"]
    sun = bundle["sun_analysis"]
    mod_design = bundle["modified_design"]
    profile = bundle.get("climate_profile") or {}
    footprint = layout.get("footprint") or {}
    L, W = float(footprint.get("length_m", design.get("length_m", 4.0))), float(footprint.get("width_m", design.get("width_m", 3.0)))
    existing = layout.get("existing_rooms") or []
    proposed = layout.get("proposed_rooms") or []
    rec_card = _clean(sun.get("recommended_cardinal"))
    rec_deg = _fmt(sun.get("recommended_orientation_deg"), 0)
    old_deg = _fmt(float(design.get("orientation_deg", 0.0)), 0)
    card_map = {"N": "N", "E": "E", "S": "S", "W": "W"}
    old_card = next((k for k, c in (("N", 0.0), ("E", 90.0), ("S", 180.0), ("W", 270.0))
                     if abs(((float(design.get("orientation_deg", 0.0)) - c + 180.0) % 360.0) - 180.0) <= 45.0), "")
    footprint_area = float(footprint.get("area_m2") or (L * W))
    proposed_area = sum(float(r.get("area_m2") or 0.0) for r in proposed)
    hab_label = _habitable_label(proposed)
    buf_label = _buffer_label(proposed)
    hab_verb = "is" if "," not in hab_label and " and " not in hab_label else "are"
    buf_verb = "is" if "," not in buf_label and " and " not in buf_label else "are"
    story: List[Any] = []

    story.append(_p("Page 3  |  Existing vs Modified Floor Plan", "h1"))
    story.append(_p(
        f"Both plans below share the same outline and wall positions: <b>{_fmt(L, 2)} × {_fmt(W, 2)} × {_fmt(design.get('height_m'), 2)} m</b> "
        f"(floor area {_fmt(footprint_area, 2)} m²). Only the inside room layout and the side that carries the main windows "
        f"change — nothing is added outside the surveyed footprint.", "sub"))
    story.append(_key_box(
        f"<b>Before:</b> uploaded plan with <b>{len(existing)}</b> space{'s' if len(existing) != 1 else ''}, windows facing {old_deg}° ({old_card}). "
        f"<b>After:</b> same outer walls with <b>{len(proposed)}</b> rooms re-zoned — {_clean(hab_label)} {hab_verb} on the sun-facing side, "
        f"{_clean(buf_label)} {buf_verb} on the opposite side as a thermal buffer. Floor area used: "
        f"{_fmt(proposed_area, 1)} of {_fmt(footprint_area, 1)} m²."))
    story.append(Spacer(1, 4))

    story.append(_tiles([
        (f"{_fmt(footprint_area, 2)} m²", "Floor area", "identical in both plans"),
        (f"{len(existing)} → {len(proposed)}", "Spaces / rooms", "before → after"),
        (f"{old_deg}° → {rec_deg}° ({rec_card})", "Main windows face", "shown on the right plan"),
        (f"{proposed_area:.1f} / {footprint_area:.1f} m²", "Area allocated", "every square metre assigned"),
    ]))
    story.append(Spacer(1, 4))

    panel_w = (CONTENT_W - 10) / 2.0
    existing_title = f"BEFORE · Existing plan ({len(existing)} space{'s' if len(existing) != 1 else ''})"
    proposed_title = f"AFTER · Modified plan ({len(proposed)} rooms)"
    ch_existing = _png_image(
        _floorplan_chart(existing, L, W, existing_title, sun=None, figsize=(3.55, 2.56),
                         glazed_note=f"Existing windows face {old_deg}° ({old_card})", show_legend=True,
                         flip_y=True, highlight_side="front", band_note="Amber edge = wall with existing main windows"),
        panel_w)
    ch_proposed = _png_image(
        _floorplan_chart(proposed, L, W, proposed_title, sun=sun, figsize=(3.55, 2.56),
                         glazed_note=f"Main windows: {rec_card} ({rec_deg}°)", show_legend=True),
        panel_w)
    cleaned_boundaries = any(r.get("boundary_normalised") for r in existing)
    cap_existing = _p(
        f"<b>Figure 3a — Before.</b> All {len(existing)} uploaded room{'s' if len(existing) != 1 else ''}"
        + (" (overlapping boxes re-fitted to clean, non-overlapping boundaries)" if cleaned_boundaries else "")
        + f", top edge matching your file; the amber edge is the existing main-window wall ({old_deg}°, {old_card}).",
        "caption")
    cap_proposed = _p(
        f"<b>Figure 3b — After.</b> Same outer walls and floor area, all {len(proposed)} room{'s' if len(proposed) != 1 else ''} kept and re-zoned: "
        f"{_clean(hab_label)} at the sun-facing edge ({rec_card}, {rec_deg}°); {_clean(buf_label)} buffer the far side.",
        "caption")
    pair = Table([[ch_existing, ch_proposed], [cap_existing, cap_proposed]], colWidths=[panel_w, panel_w])
    pair.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, -1), 4), ("LEFTPADDING", (1, 0), (1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 2),
    ]))
    story.append(pair)
    story.append(Spacer(1, 2))

    # Summary comparison table (every room is named; duplicates are grouped with all their areas).
    ex_summary = _room_area_summary(existing)
    pr_summary = _room_area_summary(proposed)
    pref_phrase = {"front": "front (top edge)", "back": "back (bottom edge)", "left": "left side",
                   "right": "right side"}.get(sun.get("preferred_side"), str(sun.get("preferred_side")))
    rows = [
        [Paragraph("What we compare", STYLE["cell_head"]), Paragraph("Existing plan (before)", STYLE["cell_head"]),
         Paragraph("Modified plan (after)", STYLE["cell_head"])],
        [Paragraph("Outer footprint", STYLE["cell_bold"]),
         Paragraph(f"{_fmt(L, 2)} × {_fmt(W, 2)} × {_fmt(design.get('height_m'), 2)} m", STYLE["cell"]),
         Paragraph(f"{_fmt(L, 2)} × {_fmt(W, 2)} × {_fmt(mod_design.get('height_m'), 2)} m (unchanged)", STYLE["cell"])],
        [Paragraph("Main windows face", STYLE["cell_bold"]),
         Paragraph(f"{old_deg}° ({old_card})", STYLE["cell"]),
         Paragraph(f"{rec_deg}° ({rec_card})", STYLE["cell"])],
        [Paragraph("Rooms", STYLE["cell_bold"]),
         Paragraph(_clean(ex_summary), STYLE["cell"]), Paragraph(_clean(pr_summary), STYLE["cell"])],
        [Paragraph("Sun-facing band", STYLE["cell_bold"]),
         Paragraph("As uploaded plan", STYLE["cell"]),
         Paragraph(_clean(f"{hab_label} on the {pref_phrase} facing {rec_card}"), STYLE["cell"])],
        [Paragraph("Buffer band", STYLE["cell_bold"]),
         Paragraph("As uploaded plan", STYLE["cell"]),
         Paragraph(_clean(f"{buf_label} buffer the opposite side"), STYLE["cell"])],
    ]
    story.append(_table(rows, [CONTENT_W * 0.18, CONTENT_W * 0.33, CONTENT_W * 0.49], vpad=0.8))

    story.append(_p("Proposed room schedule — areas add up to the footprint", "h2"))
    sched = [[
        Paragraph("Room", STYLE["cell_head"]), Paragraph("Category", STYLE["cell_head"]),
        Paragraph("Where it sits", STYLE["cell_head"]), Paragraph("Area", STYLE["cell_head"]),
        Paragraph("Share of floor", STYLE["cell_head"]),
    ]]
    for room in proposed:
        area_v = float(room.get("area_m2") or 0.0)
        sched.append([
            Paragraph(_clean(room.get("name")), STYLE["cell_bold"]),
            Paragraph(_clean(str(room.get("zone", "")).replace("_", " ").title()), STYLE["cell"]),
            Paragraph(_clean(room.get("zone_note", "")), STYLE["cell"]),
            Paragraph(_fmt(area_v, 2, " m²"), STYLE["cell"]),
            Paragraph(_fmt(100.0 * area_v / footprint_area if footprint_area else None, 1, "%"), STYLE["cell"]),
        ])
    story.append(_table(sched, [CONTENT_W * 0.16, CONTENT_W * 0.15, CONTENT_W * 0.36, CONTENT_W * 0.14,
                                CONTENT_W * 0.19], font_size=6.3 if len(proposed) > 6 else 7.0,
                        vpad=0.7 if len(proposed) > 6 else 1.3))

    story.append(_p("What changes and why", "h2"))
    mods = list(layout.get("modifications") or [])
    story.extend(_bullets(mods))
    story.append(Spacer(1, 1.5))
    story.append(_p(
        "<b>Review note:</b> rooms detected on an uploaded plan are provisional until the architect checks them; "
        "the outer walls stay unchanged, so the proposal always fits the surveyed plot.", "note"))
    return story


def _mat_short(name: Any) -> str:
    text = str(name or "")
    for sep in (" — ", " – ", " - "):
        if sep in text:
            text = text.split(sep)[0]
    return text.strip() or str(name or "")


def _mat_label(name: Any) -> str:
    text = _mat_short(name)
    for sep in (" (", " ("):
        if sep in text:
            text = text.split(sep)[0]
    return text.strip()


def _num_txt(value: Any, digits: int = 2) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{v:.{digits}f}"


def _rooms_with_material_rationale(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    layout = bundle.get("layout") or {}
    rooms = [dict(r) for r in (layout.get("proposed_rooms") or [])]
    ms = bundle.get("material_strategy") or {}
    rec = ms.get("recommended") or {}
    if not rooms or not rec:
        return rooms
    if any(r.get("material_rationale") for r in rooms):
        return rooms
    # Bundles cached before room-level materials were added: derive the same
    # per-room exposure/rationale from the bundle's sun study and strategy.
    try:
        from .layout_service import build_room_material_plan
        fp = layout.get("footprint") or {}
        design = bundle.get("design") or {}
        L = float(fp.get("length_m") or design.get("length_m") or 4.5)
        W = float(fp.get("width_m") or design.get("width_m") or 3.6)
        rooms = build_room_material_plan(
            rooms, L, W, bundle.get("sun_analysis") or {},
            bundle.get("climate_profile") or {}, ms,
        )
    except Exception:
        pass
    return rooms


def _room_why_short(room: Dict[str, Any], climate_class: str) -> str:
    mats = room.get("materials") or {}
    wall = mats.get("wall") or {}
    ins = mats.get("insulation") or {}
    glaz = mats.get("glazing") or {}
    exposure = room.get("sun_exposure") or {}
    zone = str(room.get("zone") or "")
    cardinal = str(exposure.get("primary_cardinal") or "")
    score = _num_txt(exposure.get("primary_sun_score"), 2)
    alpha = _num_txt(wall.get("solar_absorptance"), 2)
    eps = _num_txt(wall.get("thermal_absorptance"), 2)
    cap = _num_txt(wall.get("areal_heat_capacity_kj_m2k"), 0)
    r_wall = _num_txt(wall.get("r_value_m2k_w"), 2)
    diff = _num_txt(wall.get("thermal_diffusivity_mm2_s"), 3)
    r_ins = _num_txt(ins.get("r_value_m2k_w"), 2)
    u_glaz = _num_txt(glaz.get("u_value_w_m2k"), 2)
    shgc = _num_txt(glaz.get("shgc"), 2)
    if climate_class == "cold":
        if zone == "primary_habitable":
            return (f"{cardinal} face, sun {score}: α {alpha} absorbs winter sun; {cap} kJ/m²K stores it, low "
                    f"diffusivity ({diff} mm²/s) releases it slowly; R {r_wall} + insul. {r_ins} hold it in.")
        return (f"{cardinal} buffer, sun {score}: cold side; R {r_wall} + insul. {r_ins} resist loss, {cap} kJ/m²K "
                f"mass releases heat slowly, glazing U {u_glaz} limits night loss.")
    if climate_class == "hot":
        if zone == "primary_habitable":
            return (f"{cardinal} face, sun {score}: α {alpha} limits sun, {cap} kJ/m²K delays heat (diff. {diff} mm²/s) "
                    f"and ε {eps} radiates it out at night; insul. {r_ins} + SHGC {shgc} block gain.")
        return (f"{cardinal} buffer, sun {score}: hottest side; α {alpha} reflects more sun, insul. {r_ins} blocks "
                f"conducted heat, {cap} kJ/m²K delays the rest and ε {eps} radiates it at night.")
    if zone == "primary_habitable":
        return (f"{cardinal} face, sun {score}: preferred mixed-season side; α {alpha} + {cap} kJ/m²K store cool-day "
                f"gain and delay warm-day heat (diff. {diff} mm²/s); insul. {r_ins} + SHGC {shgc} check loss/gain.")
    return (f"{cardinal} buffer, sun {score}: air-lock; R {r_wall} + insul. {r_ins} and {cap} kJ/m²K mass damp swings, "
            f"glazing U {u_glaz} / SHGC {shgc} check loss and gain.")


def _room_material_rationale_table(bundle: Dict[str, Any]) -> List[Any]:
    rooms = _rooms_with_material_rationale(bundle)
    if not rooms:
        return []
    profile = bundle.get("climate_profile") or {}
    cc = str(profile.get("climate_class") or (bundle.get("material_strategy") or {}).get("climate_class") or "temperate")
    out: List[Any] = [
        _p("Room-by-room material & thermal rationale", "h2"),
        _p(
            "All rooms share this envelope in one Elmer air zone; each row explains how it performs on each room's façade.",
            "note"),
    ]
    rows = [[
        Paragraph("Room & sun exposure", STYLE["cell_head"]),
        Paragraph("Wall material & key properties", STYLE["cell_head"]),
        Paragraph("Why this material here", STYLE["cell_head"]),
    ]]
    for room in rooms:
        exposure = room.get("sun_exposure") or {}
        mats = room.get("materials") or {}
        wall = mats.get("wall") or {}
        side = str(exposure.get("primary_side") or "front")
        cardinal = str(exposure.get("primary_cardinal") or "n/a")
        az = exposure.get("primary_azimuth_deg")
        score = exposure.get("primary_sun_score")
        sides = ", ".join(str(s.get("side") or "") for s in (exposure.get("exposed_sides") or [])) or side
        zone = "habitable" if room.get("zone") == "primary_habitable" else "buffer"
        exp_txt = (
            f"<b>{_clean(room.get('name'))}</b> · {zone}<br/>"
            f"{_clean(side)}, {_clean(cardinal)} {_fmt(az, 0)}° · sun {_num_txt(score, 2)}"
        )
        mat_txt = (
            f"<b>{_clean(_mat_label(wall.get('name')))}</b><br/>"
            f"R {_num_txt(wall.get('r_value_m2k_w'))} · α {_num_txt(wall.get('solar_absorptance'))} · "
            f"{_num_txt(wall.get('areal_heat_capacity_kj_m2k'), 0)} kJ/m²K · ε {_num_txt(wall.get('thermal_absorptance'))}"
        )
        why_txt = _room_why_short(room, cc)
        rows.append([
            Paragraph(exp_txt, STYLE["cell_sm"]),
            Paragraph(mat_txt, STYLE["cell_sm"]),
            Paragraph(_clean(why_txt), STYLE["cell_sm"]),
        ])
    out.append(_table(rows, [CONTENT_W * 0.20, CONTENT_W * 0.25, CONTENT_W * 0.55]))
    return out


def _page4(bundle: Dict[str, Any]) -> List[Any]:
    ms = bundle["material_strategy"]
    profile = bundle.get("climate_profile") or {}
    sun = bundle.get("sun_analysis") or {}
    story: List[Any] = []

    story.append(_p("Page 4  |  Climate-Responsive Materials", "h1"))
    story.append(_p(
        f"Strategy: <b>{_clean(ms.get('strategy_name'))}</b> · Climate: {_clean(profile.get('label'))} · "
        f"Outdoor air {_fmt(profile.get('min_outdoor_c'), 1)} to {_fmt(profile.get('max_outdoor_c'), 1)} °C "
        f"(mean {_fmt(profile.get('mean_outdoor_c'), 1)} °C)", "sub"))

    rec = ms.get("recommended") or {}
    ex = ms.get("existing") or {}
    wall = rec.get("wall") or {}
    goal = ("keep warmth inside" if profile.get("is_cold")
            else "keep heat outside" if profile.get("is_hot")
            else "balance warmth and cooling")
    story.append(_key_box(
        f"Goal: <b>{goal}</b>. Current layers vs property-scored verified database materials (user's material kept when "
        f"within 15% of the best candidate)."))
    story.append(Spacer(1, 2.5))

    story.append(_banner(str(ms.get("summary", "")),
                         color=AMBER if profile.get("is_cold") else BLUE if profile.get("is_hot") else TEAL,
                         bg=AMBER_LIGHT if profile.get("is_cold") else BLUE_LIGHT if profile.get("is_hot") else TEAL_LIGHT))
    story.append(Spacer(1, 3))

    rows = [[
        Paragraph("Building layer", STYLE["cell_head"]), Paragraph("What you have now", STYLE["cell_head"]),
        Paragraph("Recommended (verified database)", STYLE["cell_head"]), Paragraph("Thick.", STYLE["cell_head"]),
        Paragraph("Conductivity k / U-value", STYLE["cell_head"]), Paragraph("R-value (higher = better)", STYLE["cell_head"]),
        Paragraph("Heat stored per m² (density · specific heat)", STYLE["cell_head"]),
    ]]
    layer_names = {"wall": "Exterior wall", "roof": "Roof", "insulation": "Insulation layer", "glazing": "Glazing / windows"}
    for key in ("wall", "roof", "insulation", "glazing"):
        r = rec.get(key) or {}
        e = ex.get(key) or {}
        if key == "glazing":
            ku = f"U {_fmt(r.get('u_value_w_m2k'), 2)} W/(m²K)<br/>SHGC {_fmt(r.get('shgc'), 2)}"
            ku_e = f"U {_fmt(e.get('u_value_w_m2k'), 2)} · SHGC {_fmt(e.get('shgc'), 2)}"
            rv = f"{_fmt(r.get('r_value_m2k_w'), 2)} m²K/W" if r.get("r_value_m2k_w") else f"1/U = {_fmt((1.0 / r['u_value_w_m2k']) if r.get('u_value_w_m2k') else None, 2)} m²K/W"
        else:
            ku = f"k {_fmt(r.get('conductivity_w_mk'), 3)} W/(m·K)"
            ku_e = f"k {_fmt(e.get('conductivity_w_mk'), 3)} W/(m·K)"
            rv = _fmt(r.get("r_value_m2k_w"), 2, " m²K/W")
        cap = r.get("areal_heat_capacity_kj_m2k")
        cap_e = e.get("areal_heat_capacity_kj_m2k")
        if r.get("density_kg_m3") is not None and r.get("specific_heat_j_kgk") is not None:
            cap_txt = (f"<b>{_fmt(cap, 1)} kJ/(m²·K)</b>" if cap is not None else "n/a") + (
                f" (was {_fmt(cap_e, 1)})" if cap_e is not None else ""
            ) + f"<br/>{_fmt(r.get('density_kg_m3'), 0)} kg/m³ · {_fmt(r.get('specific_heat_j_kgk'), 0)} J/(kg·K)"
        else:
            cap_txt = "not applicable"
        existing_note = _clean(_mat_label(e.get("name", "not selected"))) + f"<br/>{_clean(ku_e)}" + (
            f" · R {_fmt(e.get('r_value_m2k_w'), 2)}" if e.get("r_value_m2k_w") else "")
        if key == "insulation" and not e.get("r_value_m2k_w") and not e.get("name"):
            existing_note = "<i>None — solid wall only</i>"
        rows.append([
            Paragraph(_clean(layer_names[key]), STYLE["cell_sm_bold"]),
            Paragraph(existing_note, STYLE["cell_sm"]),
            Paragraph(f"<b>{_clean(_mat_label(r.get('name')))}</b><br/>ID: {_clean(r.get('material_id'))}", STYLE["cell_sm"]),
            Paragraph((_fmt(r.get("thickness_m", 0) * 1000.0, 0, " mm") if r.get("thickness_m") is not None else "n/a"), STYLE["cell_sm"]),
            Paragraph(ku, STYLE["cell_sm"]),
            Paragraph(_clean(rv), STYLE["cell_sm"]),
            Paragraph(cap_txt, STYLE["cell_sm"]),
        ])
    story.append(_table(rows, [CONTENT_W * 0.095, CONTENT_W * 0.195, CONTENT_W * 0.20, CONTENT_W * 0.068,
                               CONTENT_W * 0.107, CONTENT_W * 0.10, CONTENT_W * 0.235]))
    story.append(_p(
        "<b>How to read this:</b> higher R = better resistance; stored heat = warmth soaked up and released later. "
        "Every value is the verified database property used by Elmer.", "note"))
    story.append(Spacer(1, 1.2))

    story.append(_p("Why these materials for this climate", "h2"))
    story.append(_p(_clean(ms.get("principle", "")), "body_small"))
    actions = list(ms.get("actions") or [])
    finish_txt = str(ms.get("finish_note") or (actions[-1] if actions else "")).strip()
    if finish_txt:
        story.append(Spacer(1, 1.0))
        story.append(_p(_clean(finish_txt), "note"))

    story.append(Spacer(1, 2))
    chart_w = (CONTENT_W - 6) / 2.0
    img_left = [
        _png_image(_materials_bar_chart(ms, figsize=(3.55, 1.55)), chart_w),
        _caption(
            "<b>Figure 4:</b> R-value now (grey) vs recommended (green); taller is better. Red “none” = no insulation today."),
    ]
    # Quantitative thermal storage / reflection indicators
    alpha = ms.get("solar_absorptance")
    ach = ms.get("infiltration_rate_ach")
    right_rows = [
        [Paragraph("Thermal strategy indicator", STYLE["cell_head"]), Paragraph("Value", STYLE["cell_head"])],
        [Paragraph("Wall heat stored per m²", STYLE["cell_sm"]),
         Paragraph(_fmt(wall.get("areal_heat_capacity_kj_m2k"), 1, " kJ/(m²·K)"), STYLE["cell_sm_bold"])],
        [Paragraph("Wall R-value", STYLE["cell_sm"]), Paragraph(_fmt(wall.get("r_value_m2k_w"), 2, " m²K/W"), STYLE["cell_sm_bold"])],
        [Paragraph("Exterior solar absorptance (α)", STYLE["cell_sm"]),
         Paragraph((f"{_fmt(alpha, 2)} — {'dark finish: absorbs sun, stores heat' if profile.get('is_cold') else 'light finish: reflects sun, rejects heat' if profile.get('is_hot') else 'mid-tone finish'}"), STYLE["cell_sm_bold"])],
        [Paragraph("Window glazing", STYLE["cell_sm"]),
         Paragraph(f"{_clean((rec.get('glazing') or {}).get('name'))}<br/>U {_fmt((rec.get('glazing') or {}).get('u_value_w_m2k'), 2)} W/(m²K) · SHGC {_fmt((rec.get('glazing') or {}).get('shgc'), 2)}", STYLE["cell_sm_bold"])],
        [Paragraph("Air-tightness target (air changes per hour)", STYLE["cell_sm"]), Paragraph(_fmt(ach, 2, " ACH"), STYLE["cell_sm_bold"])],
        [Paragraph("Recommended facade facing", STYLE["cell_sm"]),
         Paragraph(f"{_fmt((ms.get('orientation') or {}).get('recommended_deg'), 0)}° ({(ms.get('orientation') or {}).get('recommended_cardinal')})", STYLE["cell_sm_bold"])],
    ]
    right_tbl = _table(right_rows, [chart_w * 0.45, chart_w * 0.55])
    mrow = Table([[img_left, right_tbl]], colWidths=[chart_w, chart_w])
    mrow.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING", (1, 0), (1, 0), 6),
    ]))
    story.append(mrow)
    story.append(Spacer(1, 3))

    # Room-by-room material rationale replaces the old static cold/hot matrix:
    # the active climate response is computed from the verified material properties.
    story.extend(_room_material_rationale_table(bundle))
    story.append(Spacer(1, 1.5))
    src_name = next((str((rec.get(k) or {}).get("source_name")) for k in ("wall", "roof", "insulation", "glazing")
                     if (rec.get(k) or {}).get("source_name")), "AASHRAY verified materials database")
    story.append(_p(
        f"All recommended layers come from the verified AASHRAY materials database ({_clean(src_name)}); each record keeps "
        "its source. Windows and draughts are modelled together, and results describe one design day — not an annual energy bill.", "note"))
    return story


def _page5(bundle: Dict[str, Any]) -> List[Any]:
    base = bundle["baseline"]["elmer_result"]
    mod = bundle["modified"]["elmer_result"]
    metrics = (bundle.get("comparison") or {}).get("metrics") or []
    verification = bundle.get("verification") or {}
    profile = bundle.get("climate_profile") or {}
    engine = bundle.get("engine") or {}
    story: List[Any] = []

    story.append(_p("Page 5  |  Before / After Results & Verification", "h1"))
    verdict = verification.get("overall", "requires_review")
    vcolor, vbg = (GREEN, GREEN_LIGHT) if verdict == "verified" else ((AMBER, AMBER_LIGHT) if verdict == "verified_with_notes" else (RED, RED_LIGHT))
    passed = int(verification.get("passed_count", 0) or 0)
    total = int(verification.get("total_checks", 0) or 0)
    story.append(_p(
        f"Verification: <b>{_clean(str(verdict).replace('_', ' ').title())}</b> — {passed} of {total} checks passed · "
        f"Engine: {_clean(engine.get('name'))} {_clean(str(engine.get('solver_version', '')).split(' STARTED')[0])}, "
        f"{engine.get('mesh_nodes', 0):,}-node 3D mesh · {engine.get('spin_up_days', 0)} warm-up days + 24 h reporting day.", "sub"))

    def _uv(value: Any, digits: int = 2, unit: str = "") -> str:
        u = (unit or "").strip()
        txt = _fmt(value, digits)
        if not u:
            return txt
        return f"{txt}{u}" if u == "%" else f"{txt} {u}"

    d_temp = None
    try:
        d_temp = float(mod.get("mean_indoor_temp_c")) - float(base.get("mean_indoor_temp_c"))
    except (TypeError, ValueError):
        pass
    d_loss = None
    try:
        d_loss = float(mod.get("total_heat_loss_kwh")) - float(base.get("total_heat_loss_kwh"))
    except (TypeError, ValueError):
        pass
    delta_txt = ""
    if d_temp is not None:
        delta_txt = f" ({_signed(d_temp, 2)} °C)"
    loss_txt = ""
    if d_loss is not None:
        loss_txt = f" and envelope heat loss changed by {_signed(d_loss, 2)} kWh"
    verdict_plain = ("All checks passed on the Elmer model."
                     if verdict == "verified" else
                     "Verified with notes — read the check table below."
                     if verdict == "verified_with_notes" else
                     "Needs review — read the check table below before relying on the proposal.")
    story.append(_key_box(
        f"<b>Verdict: {_clean(str(verdict).replace('_', ' ').title())}</b> ({passed} of {total} Elmer checks passed). Mean indoor "
        f"air goes from {_fmt(base.get('mean_indoor_temp_c'), 2)} to {_fmt(mod.get('mean_indoor_temp_c'), 2)} °C{delta_txt}{loss_txt}. "
        f"{_clean(verification.get('verdict') or verdict_plain)}", color=vcolor, bg=vbg))
    story.append(Spacer(1, 2.5))

    story.append(_png_image(_temp_chart(base, mod, figsize=(7.35, 2.15)), CONTENT_W))
    story.append(_caption(
        "<b>Figure 5 — How to read it:</b> red = existing indoors, green = modified design, grey dashed = outdoor air, amber "
        "bars = free solar heat through windows (right axis). Where green is above red, the modified design is warmer that "
        "hour. Every point is an Elmer result."))

    story.append(_p("Before / after performance metrics (Elmer reporting day)", "h2"))
    rows = [[
        Paragraph("What is measured", STYLE["cell_head"]), Paragraph("Before", STYLE["cell_head"]),
        Paragraph("After", STYLE["cell_head"]), Paragraph("Change", STYLE["cell_head"]),
        Paragraph("Better?", STYLE["cell_head"]), Paragraph("How Elmer computes it", STYLE["cell_head"]),
    ]]
    for m in metrics:
        better = m.get("is_better")
        col = GREEN if better else RED
        unit = str(m.get("unit") or "")
        rows.append([
            Paragraph(_clean(m.get("metric")), STYLE["cell_sm_bold"]),
            Paragraph(_uv(m.get("current_value"), 2, unit), STYLE["cell_sm"]),
            Paragraph(_uv(m.get("recommended_value"), 2, unit), STYLE["cell_sm"]),
            Paragraph(_signed(m.get("difference"), 2, "%" if unit == "%" else (" " + unit if unit else "")), STYLE["cell_sm"]),
            Paragraph(f'<font color="{col.hexval()}"><b>{"Yes" if better else "No"}</b></font>', STYLE["cell_sm"]),
            Paragraph(_clean(m.get("explanation")), STYLE["cell_sm"]),
        ])
    story.append(_table(rows, [CONTENT_W * 0.18, CONTENT_W * 0.09, CONTENT_W * 0.09, CONTENT_W * 0.095,
                               CONTENT_W * 0.065, CONTENT_W * 0.48]))
    story.append(_p(
        "<b>How to read this table:</b> “Before” is the shelter as uploaded, “After” is the proposed design on the same "
        "weather day; “Change” is After minus Before. “Better?” turns green when the change helps in this climate (for "
        "example warmer indoor air in a cold climate, or less heat lost through the envelope).", "note"))
    story.append(Spacer(1, 1.5))

    story.append(_p("Verification checks & evidence", "h2"))
    vrows = [[
        Paragraph("Check", STYLE["cell_head"]), Paragraph("What has to be true to pass", STYLE["cell_head"]),
        Paragraph("Before", STYLE["cell_head"]), Paragraph("After", STYLE["cell_head"]),
        Paragraph("Change", STYLE["cell_head"]), Paragraph("Status", STYLE["cell_head"]),
    ]]
    for c in verification.get("checks") or []:
        is_ok = bool(c.get("passed"))
        st_col = GREEN if is_ok else RED
        unit = (" " + str(c.get("unit"))) if c.get("unit") else ""
        delta = c.get("delta")
        vrows.append([
            Paragraph(_clean(c.get("check")), STYLE["cell_sm_bold"]),
            Paragraph(_clean(c.get("target")), STYLE["cell_sm"]),
            Paragraph(_fmt(c.get("before"), 2) + unit, STYLE["cell_sm"]),
            Paragraph(_fmt(c.get("after"), 2) + unit, STYLE["cell_sm"]),
            Paragraph((_signed(delta, 2) + unit) if delta is not None else "—", STYLE["cell_sm"]),
            Paragraph(f'<font color="{st_col.hexval()}"><b>{"PASS" if is_ok else "REVIEW"}</b></font>', STYLE["cell_sm"]),
        ])
    story.append(_table(vrows, [CONTENT_W * 0.165, CONTENT_W * 0.315, CONTENT_W * 0.125, CONTENT_W * 0.125,
                                CONTENT_W * 0.12, CONTENT_W * 0.15]))
    story.append(Spacer(1, 1.5))

    cb = verification.get("comfort_before") or {}
    ca = verification.get("comfort_after") or {}
    story.append(_p("Comfort check — hours inside the 18–27 °C comfort band", "h2"))
    story.append(_p(
        f"Of the {ca.get('total_hours', 24)} hours in the reporting day, indoor air stays between 18 °C and 27 °C for "
        f"<b>{cb.get('comfortable_hours', 0)} h before</b> and <b>{ca.get('comfortable_hours', 0)} h after</b> the change "
        f"({_fmt(cb.get('comfortable_percent'), 1)}% → {_fmt(ca.get('comfortable_percent'), 1)}%). Too-cold hours: "
        f"{cb.get('below_comfort_hours', 0)} → {ca.get('below_comfort_hours', 0)} h; too-hot hours: "
        f"{cb.get('above_comfort_hours', 0)} → {ca.get('above_comfort_hours', 0)} h. Both runs use identical weather, mesh, "
        "time step and reporting day.", "body_small"))
    story.append(Spacer(1, 0.5))

    story.append(_p("Key terms used in this report (plain English)", "h2"))
    glossary = [
        "<b>R-value</b> (m²K/W): how well a layer resists heat; higher is better. <b>U-value</b> (W/(m²K)) is 1 ÷ R-value.",
        "<b>SHGC</b>: share of sunlight passing through glass as heat (high traps winter sun, low keeps summer sun out).",
        "<b>ACH</b> (air changes per hour): how often the whole indoor air is replaced each hour; lower means fewer draughts.",
        "<b>Thermal damping and lag</b>: how much the building smooths the outdoor day–night swing, and how many hours the indoor peak trails the outdoor peak.",
        "<b>One-zone model, sun score, kWh</b>: Elmer treats all indoor air as one well-mixed space (room names describe layout, "
        "not separate temperatures); sun score compares sun on each side; 1 kWh runs a 1 kW heater for one hour.",
    ]
    story.extend(_bullets_html(glossary, style="bullet_sm"))
    story.append(Spacer(1, 0.5))
    story.append(_p(
        "<b>Limitations:</b> one typical design day (3 warm-up days + 24 h) on the Elmer 3D single-zone envelope model; room-by-room "
        "air flow, occupant behaviour and long-term climate change are not simulated.", "note"))
    return story


def _page6(bundle: Dict[str, Any]) -> List[Any]:
    base = bundle["baseline"]["elmer_result"]
    bd = (bundle["baseline"].get("legacy_result") or {}).get("heat_loss_breakdown") or {}
    design = bundle["design"]
    sun = bundle.get("sun_analysis") or {}
    layout = bundle.get("layout") or {}
    footprint = layout.get("footprint") or {}
    L = float(footprint.get("length_m") or design.get("length_m") or 4.0)
    W = float(footprint.get("width_m") or design.get("width_m") or 3.0)
    story: List[Any] = []

    story.append(_p("Page 6  |  2D Heat-Flow Map (Top View)", "h1"))
    story.append(_p(
        f"<b>{_clean(design.get('name'))}</b> · top view of the existing / reviewed plan that Elmer simulated · "
        f"{_fmt(L, 2)} × {_fmt(W, 2)} m footprint · reporting day after "
        f"{(base.get('reporting_window') or {}).get('spin_up_days', 0)} warm-up days. "
        f"Arrow colours: red/orange = heat leaving the shelter, blue = heat entering, amber = sunlight through the windows.",
        "sub"))

    def _bd_val(key: str) -> float:
        try:
            return float(bd.get(key))
        except (TypeError, ValueError):
            return 0.0

    walls_w = _bd_val("walls_watts")
    roof_w = _bd_val("roof_watts")
    win_w = _bd_val("windows_watts")
    ground_w = _bd_val("ground_watts")
    net_avg = walls_w + roof_w + win_w + ground_w
    parts = []
    if walls_w >= 0:
        parts.append(f"the largest escape route is <b>opaque walls (+{walls_w:.1f} W)</b>")
    if roof_w < 0:
        parts.append(f"the roof actually brings heat in ({roof_w:+.1f} W)")
    elif roof_w > 0:
        parts.append(f"the roof loses heat ({roof_w:+.1f} W)")
    if ground_w < 0:
        parts.append(f"the floor / ground also brings a little heat in ({ground_w:+.1f} W)")
    if win_w < 0:
        parts.append(f"windows + draughts bring heat in ({win_w:+.1f} W)")
    elif win_w > 0:
        parts.append(f"windows + draughts lose heat ({win_w:+.1f} W)")
    story.append(_key_box(
        "The 2D top view below shows every envelope path as an arrow: arrows pointing away from the house are heat leaving "
        "(positive watts) and arrows pointing into it are heat entering (negative watts). "
        + ("; ".join(parts) + ". " if parts else "")
        + f"On average the envelope loses <b>{net_avg:+.1f} W</b>; over 24 hours the net loss is "
        f"<b>{_fmt(base.get('total_heat_loss_kwh'), 2)} kWh</b>, while sunlight through the windows adds "
        f"<b>{_fmt(base.get('total_solar_gain_kwh'), 2)} kWh</b> of free heat."))
    story.append(Spacer(1, 3))

    story.append(_png_image(_heat_flow_diagram(bundle), CONTENT_W))
    story.append(_caption(
        "<b>Figure 6 — How to read it:</b> this is a top view of the house (front facade = top edge). "
        "Each box shows one heat path with its Elmer reporting-day average flow; the arrow between the box and the house "
        "points in the direction heat travels — out of the house for a loss (red/orange) or into it for a gain (blue). "
        "Roof and floor are vertical paths, so their arrows point to the plane above / below the plan. The amber arrow is the "
        "24-hour solar gain through the windows. Arrow lengths are illustrative, not to scale; values are the same Elmer "
        "outputs used on Page 1."))
    story.append(Spacer(1, 3))
    story.append(_JumpButton("Back to Page 1 thermal summary", PAGE1_DEST, width=224.0,
                             arrow="←", icon_left=True))
    return story


# ---------------------------------------------------------------------------
# Document assembly
# ---------------------------------------------------------------------------
def build_five_page_report_pdf(bundle: Dict[str, Any]) -> bytes:
    """Render the 6-page AASHRAY PDF dossier (5 analysis pages + 2D heat-flow map)."""
    out = io.BytesIO()
    design = bundle.get("design") or {}
    generated = bundle.get("generated_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    doc = SimpleDocTemplate(
        out,
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM,
        title=f"AASHRAY Dossier - {design.get('name', 'Shelter')}",
        author="AASHRAY (SIH26051 - DRDO)",
        subject="Thermal simulation, sun/room placement, floor-plan comparison, materials and verification",
    )
    doc._aashray_generated_at = generated  # type: ignore[attr-defined]
    doc._aashray_analysis_id = bundle.get("analysis_id", "n/a")  # type: ignore[attr-defined]

    pages = [_page1, _page2, _page3, _page4, _page5, _page6]
    story: List[Any] = []
    for idx, builder in enumerate(pages):
        story.extend(builder(bundle))
        if idx < len(pages) - 1:
            story.append(PageBreak())

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return out.getvalue()
