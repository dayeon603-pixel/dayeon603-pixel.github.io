"""Tone pass (hg_hw3): the footer disclaimer is replaced by one neutral label; nothing else changes.

HarvestGuard pod hardware figure, drafting pass: same content and numbers as make_hg_hw.py,
redrawn with engineering drawing conventions. Writes the same output path.

Content sources are unchanged (see make_hg_hw.py docstring for the file and line map). Every number
on the sheet comes from the same repo values; nothing was added or recomputed. What changed is how
things are drawn:

  (a) section    per-material hatching (steel 45 deg, FRP 135 deg closer, PU foam zig-zag), materials
                 legend, wall detail B with balloons to a parts list, cutting plane A-A on a key
                 view, one filled arrowhead, extension lines with gap and overshoot, text above and
                 centred on dimension lines, title block, graphic scale bars, third-angle symbol.
  (b) cycle      loop counter-clockwise (condenser top, evaporator bottom, compressor right,
                 capillary left), compressor as a V in a circle inside a shell, heavy orthogonal
                 pipes, flow arrowheads, tags, state points 1-4 on ticks, fan and air streams, duties
                 as arrows crossing the component boundary.
  (c) electrical single-line symbols, tags, fuses with "rating undetermined", DC marks, polarity.
  (d) budget     unchanged except line weights.

Line weights come from the stepped set 0.13 / 0.18 / 0.25 / 0.35 / 0.5 / 0.7 / 1.0 mm.
Colour: ink = design or datasheet value, violet (#5F5C8F) = model-computed result only,
grey = not specified or concept, light grey fill = material not specified.
This is good-practice drafting, not a claim of conformance to any standard.
Deterministic: no randomness.
"""
from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
import numpy as np  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

REPO: Final = Path("/Users/chloekang/Documents/HarvestGuard")
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "sim"))
import canonical as C  # noqa: E402
import ghana_energy_model as EM  # noqa: E402
import pod_thermal_3d as P  # noqa: E402

log = logging.getLogger("make_hg_hw2")

FONT_PATHS: Final = tuple(
    f"/Users/chloekang/Library/Fonts/IBMPlexSansKR-{w}.otf" for w in ("Regular", "Bold")
)
MONO_PATH: Final = "/System/Library/Fonts/Menlo.ttc"
MONO: Final = "Menlo"
OUT: Final = Path("/Users/chloekang/dayeon603-pixel.github.io/img/fig_hg_hw.png")
THERMAL_JSON: Final = REPO / "sim" / "out" / "pod_thermal_3d.json"

# ---- colour (defined in the module docstring) ----
INK, GREY, MID, LIGHT = "#222222", "#8A8784", "#BDBBB8", "#E4E2DF"
ACCENT = "#5F5C8F"

# ---- stepped line weights, mm -> pt ----
MM_PT: Final = 72.0 / 25.4
W013, W018, W025, W035, W050, W070, W100 = (v * MM_PT for v in (0.13, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0))

FS: Final = 8.0
FS_S: Final = 7.5
FS_T: Final = 7.0           # tags and ratings
FS_TITLE: Final = 9.0
FS_LETTER: Final = 12.0
FIG_W, FIG_H, DPI = 10.8, 4.6, 300
ARROW_L, ARROW_W = 0.06, 0.026   # the one arrowhead: filled, length x width, inches
GAP, OVER = 0.02, 0.04           # extension line gap from feature and overshoot past dimension line

# ---- geometry, mm (sources in make_hg_hw.py docstring) ----
EXT_W, EXT_D, EXT_H = 1400.0, 1000.0, 1600.0
WALL, SKIN, FOAM, LINER = 80.0, 3.0, 74.0, 3.0
BULK, MECH, LEG = 50.0, 250.0, 50.0
DOOR_T, DOOR_MARGIN = 55.0, 60.0
CAV_W, CAV_D, CAV_H = P.LX * 1e3, P.LY * 1e3, P.LZ * 1e3
CR_X, CR_Y, CR_Z = P.CRATE_LX * 1e3, P.CRATE_LY * 1e3, P.CRATE_LZ * 1e3
GAP_Z = P.CRATE_GAP_Z * 1e3
CH_X = (CAV_W - P.CRATE_NX * CR_X) / (P.CRATE_NX + 1)
CH_Y = (CAV_D - P.CRATE_NY * CR_Y) / (P.CRATE_NY + 1)
STACK_H = P.CRATE_NZ * CR_Z + (P.CRATE_NZ - 1) * GAP_Z
PLENUM = CAV_H - STACK_H
BASE = EXT_H - (WALL + CAV_H + BULK + MECH)
DX, DZ = CAV_W / P.NX, CAV_H / P.NZ
COIL_X0 = int(P.NX * (1 - P.EVAP_AREA_FRACTION) / 2)
COIL_X1 = P.NX - COIL_X0
COIL_Y0 = int(P.NY * (1 - P.EVAP_AREA_FRACTION) / 2)
COIL_Y1 = P.NY - COIL_Y0
COIL_W = (COIL_X1 - COIL_X0) * DX
COIL_D = (COIL_Y1 - COIL_Y0) * (CAV_D / P.NY)
DOOR_W = CAV_D - 2 * DOOR_MARGIN

# ---- refrigeration ----
RPM_HOLD, RPM_BOOST = 2000, 2500
RATED = {rpm: C.BD80CN_RATING[rpm][1] for rpm in (RPM_HOLD, RPM_BOOST)}
RATED_COP = {RPM_HOLD: 2.78, RPM_BOOST: 2.85}
MAX_CHARGE_G, COND_LIMIT_C, COND_LIMIT_SHORT_C = 120, 55, 65
SETPOINT_C = C.SETPOINT_C

# ---- section view scale (inch per mm) and detail magnification relative to it ----
S_MAIN: Final = 0.00145
DETAIL_MAG: Final = 10.0


def setup_fonts() -> None:
    """Register IBM Plex Sans KR and Menlo and set matplotlib defaults."""
    for p in (*FONT_PATHS, MONO_PATH):
        font_manager.fontManager.addfont(p)
    plt.rcParams.update({
        "font.family": "IBM Plex Sans KR",
        "axes.unicode_minus": False,
        "font.size": FS,
    })
    found = Path(font_manager.findfont(MONO, fallback_to_default=False))
    log.info("mono font resolved to %s", found)


def _cmap(path: str) -> set[int]:
    font = TTFont(path, fontNumber=0)
    cm: set[int] = set()
    for table in font["cmap"].tables:
        cm |= set(table.cmap)
    font.close()
    return cm


def verify_glyphs(fig: plt.Figure) -> int:
    """Every character drawn must exist in the font it is drawn in, or a fallback font is pulled.

    Args:
        fig: Finished figure.

    Returns:
        Number of distinct characters drawn.

    Raises:
        RuntimeError: On mathtext or a glyph missing from the font that renders it.
    """
    plex: set[str] = set()
    mono: set[str] = set()
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if "$" in s:
            raise RuntimeError(f"mathtext in {s!r}")
        (mono if MONO in t.get_fontfamily() else plex).update(s)
    plex -= {"\n"}
    mono -= {"\n"}
    for path in FONT_PATHS:
        cm = _cmap(path)
        missing = sorted(c for c in plex if ord(c) not in cm)
        if missing:
            raise RuntimeError(f"{path} is missing {[(c, hex(ord(c))) for c in missing]}")
    cm = _cmap(MONO_PATH)
    missing = sorted(c for c in mono if ord(c) not in cm)
    if missing:
        raise RuntimeError(f"{MONO_PATH} is missing {[(c, hex(ord(c))) for c in missing]}")
    return len(plex | mono)


# ---------------------------------------------------------------- numbers (panel d), unchanged
def energy_budget() -> dict[str, float]:
    """February, Ho, 13 degC, 450 W: the model's budget behind the autonomy figure.

    Returns:
        Thermal components, electrical components, supply, margin, run hours, autonomy.

    Raises:
        AssertionError: If the reproduced figures leave the documented values
            (demand 1,325, margin +276, autonomy 74 h).
    """
    ho = EM.Site.from_power_json(EM.DATA_DIR / "ho_ghana_climatology.json", "Ho", 8.0,
                                 harmattan=True)
    feb = next(r for r in EM.run_site(ho, SETPOINT_C, C.ARRAY_W, C.BATTERY_KWH)
               if r.month == "FEB")
    p = feb.parts
    usable_wh = C.BATTERY_USABLE_KWH * 1000.0
    out = {
        "conduction": p["conduction"],
        "infiltration": p["infiltration_sensible"] + p["infiltration_latent"],
        "pulldown": p["pulldown"],
        "respiration": p["respiration"],
        "thermal": p["total_thermal"],
        "cop": p["cop"],
        "comp.": p["compressor_electrical"],
        "parasitics": p["parasitics"],
        "cond_fan": p["condenser_fan"],
        "demand": feb.demand_wh,
        "supply": feb.supply_wh,
        "margin": feb.margin_wh,
        "run_h": p["compressor_run_hours"],
        "usable_wh": usable_wh,
        "autonomy_h": usable_wh / feb.demand_wh * 24.0,
        "t_amb_day": next(m for m in ho.months if m.month == "FEB").t_daytime_c,
    }
    assert round(out["demand"]) == 1325 and round(out["margin"]) == 276
    assert round(out["autonomy_h"]) == 74 and abs(out["autonomy_h"] - feb.autonomy_h) < 1e-6
    assert abs(out["comp."] + out["parasitics"] + out["cond_fan"] - out["demand"]) < 1e-6
    return out


# ---------------------------------------------------------------- drawing helpers
Pt = tuple[float, float]


class Sheet:
    """Full-figure axes in inches, with drafting helpers."""

    def __init__(self, fig: plt.Figure) -> None:
        self.fig = fig
        self.ax = fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, FIG_W)
        self.ax.set_ylim(0, FIG_H)
        self.ax.axis("off")
        self.renderer = fig.canvas.get_renderer()

    # -- text
    def text(self, x: float, y: float, s: str, size: float = FS_S, color: str = INK,
             ha: str = "left", va: str = "center", bold: bool = False, rot: float = 0.0,
             mono: bool = False, z: float = 8.0) -> float:
        """Draw text; returns its width in inches."""
        t = self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, rotation=rot,
                         fontweight="bold" if bold else "normal", zorder=z, linespacing=1.18,
                         fontfamily=MONO if mono else "IBM Plex Sans KR")
        bb = t.get_window_extent(self.renderer)
        return bb.width / self.fig.dpi

    def tag(self, x: float, y: float, code: str, name: str = "", ha: str = "left",
            color: str = INK) -> None:
        """Mono part tag followed by a Korean name on one row."""
        if ha == "left":
            w = self.text(x, y, code, FS_T, color, mono=True)
            if name:
                self.text(x + w + 0.05, y, name, FS_T, color, bold=True)
        else:
            w = self.text(x, y, name, FS_T, color, "right", bold=True) if name else -0.05
            self.text(x - w - 0.05, y, code, FS_T, color, "right", mono=True)

    # -- primitives
    def line(self, xs: list[float], ys: list[float], color: str = INK, lw: float = W025,
             ls: str | tuple = "-", z: float = 3.0, cap: str = "butt") -> None:
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle=cap,
                     dash_capstyle="butt", solid_joinstyle="miter")

    def rect(self, x: float, y: float, w: float, h: float, fc: str = "none", ec: str = INK,
             lw: float = W050, ls: str | tuple = "-", z: float = 2.0) -> None:
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
                                    joinstyle="miter"))

    def circle(self, x: float, y: float, r: float, fc: str = "white", ec: str = INK,
               lw: float = W035, z: float = 4.0, ls: str | tuple = "-") -> None:
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))

    def dot(self, x: float, y: float, r: float = 0.03, color: str = INK, z: float = 6.0) -> None:
        self.ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=z))

    def head(self, tip: Pt, d: Pt, color: str = INK, z: float = 5.0, scale: float = 1.0,
             wscale: float | None = None) -> None:
        """The one arrowhead: filled triangle, tip at `tip`, pointing along unit vector d."""
        n = math.hypot(*d)
        dx, dy = d[0] / n, d[1] / n
        L, W = ARROW_L * scale, ARROW_W * (scale if wscale is None else wscale)
        bx, by = tip[0] - dx * L, tip[1] - dy * L
        pts = [tip, (bx - dy * W / 2, by + dx * W / 2), (bx + dy * W / 2, by - dx * W / 2)]
        self.ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", zorder=z))

    def arrow(self, p0: Pt, p1: Pt, color: str = INK, lw: float = W025, ls: str | tuple = "-",
              z: float = 4.0, scale: float = 1.0, wscale: float | None = None) -> None:
        """Shaft plus filled head at p1."""
        d = (p1[0] - p0[0], p1[1] - p0[1])
        n = math.hypot(*d)
        k = ARROW_L * scale * 0.9 / n
        self.line([p0[0], p1[0] - d[0] * k], [p0[1], p1[1] - d[1] * k], color, lw, ls, z)
        self.head(p1, d, color, z + 0.1, scale, wscale)

    def hatch(self, x: float, y: float, w: float, h: float, angle: float, spacing: float,
              lw: float, color: str = INK, z: float = 2.5) -> None:
        """Thin continuous hatch lines at `angle` degrees, clipped to the rectangle."""
        a = math.radians(angle)
        d, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        corners = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
        proj = [cx * n[0] + cy * n[1] for cx, cy in corners]
        big = math.hypot(w, h) * 2
        c = math.ceil(min(proj) / spacing) * spacing
        while c <= max(proj):
            p0 = (c * n[0] - big * d[0], c * n[1] - big * d[1])
            p1 = (c * n[0] + big * d[0], c * n[1] + big * d[1])
            seg = _clip(p0, p1, x, y, x + w, y + h)
            if seg is not None:
                self.line([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]], color, lw, z=z)
            c += spacing

    def foam(self, x: float, y: float, w: float, h: float, vertical: bool, pitch: float,
             lw: float = W018, z: float = 2.5) -> None:
        """PU insulation pattern: zig-zag between the two parallel layer boundaries."""
        if vertical:       # layer thickness along x, run along y
            n = max(int(h / pitch), 1)
            ys = [y + h * k / n for k in range(n + 1)]
            xs = [x + (w if k % 2 else 0.0) for k in range(n + 1)]
        else:
            n = max(int(w / pitch), 1)
            xs = [x + w * k / n for k in range(n + 1)]
            ys = [y + (h if k % 2 else 0.0) for k in range(n + 1)]
        self.line(xs, ys, INK, lw, z=z)

    def dc_mark(self, x: float, y: float, w: float = 0.09) -> None:
        """DC symbol: solid bar over a dashed bar."""
        self.line([x - w / 2, x + w / 2], [y + 0.012, y + 0.012], INK, W025, z=6)
        self.line([x - w / 2, x + w / 2], [y - 0.012, y - 0.012], INK, W025,
                  ls=(0, (1.6, 1.4)), z=6)

    def balloon(self, x: float, y: float, num: str, r: float = 0.058) -> None:
        self.circle(x, y, r, "white", INK, W025, z=7)
        self.text(x, y, num, FS_T, INK, "center", z=8)

    # -- dimensioning (filled arrowheads, extension lines with gap and overshoot)
    def dim_h(self, x0: float, x1: float, y: float, label: str, feat_y: float | None,
              color: str = INK, ext: bool = True) -> None:
        """Horizontal dimension; text above and centred; outside arrows if the span is short."""
        if ext and feat_y is not None:
            s = 1.0 if y > feat_y else -1.0
            for x in (x0, x1):
                self.line([x, x], [feat_y + s * GAP, y + s * OVER], color, W025, z=2)
        if x1 - x0 >= 2 * ARROW_L + 0.03:
            self.line([x0, x1], [y, y], color, W025)
            self.head((x0, y), (-1, 0), color)
            self.head((x1, y), (1, 0), color)
        else:
            self.line([x0 - 0.1, x1 + 0.1], [y, y], color, W025)
            self.head((x0, y), (1, 0), color)
            self.head((x1, y), (-1, 0), color)
        self.text((x0 + x1) / 2, y + 0.012, label, FS_S, color, "center", "bottom")

    def dim_v(self, y0: float, y1: float, x: float, label: str, feat_x: float | None,
              color: str = INK, ext: bool = True) -> None:
        """Vertical dimension; text rotated, above (left of) the line and centred."""
        if ext and feat_x is not None:
            s = 1.0 if x > feat_x else -1.0
            for y in (y0, y1):
                self.line([feat_x + s * GAP, x + s * OVER], [y, y], color, W025, z=2)
        lo, hi = sorted((y0, y1))
        if hi - lo >= 2 * ARROW_L + 0.03:
            self.line([x, x], [lo, hi], color, W025)
            self.head((x, lo), (0, -1), color)
            self.head((x, hi), (0, 1), color)
        else:
            self.line([x, x], [lo - 0.1, hi + 0.1], color, W025)
            self.head((x, lo), (0, 1), color)
            self.head((x, hi), (0, -1), color)
        self.text(x - 0.012, (lo + hi) / 2, label, FS_S, color, "right", "center", rot=90.0)


def _clip(p0: Pt, p1: Pt, xmin: float, ymin: float, xmax: float, ymax: float) -> tuple[Pt, Pt] | None:
    """Liang-Barsky clip of a segment to a rectangle."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, p0[0] - xmin), (dx, xmax - p0[0]), (-dy, p0[1] - ymin), (dy, ymax - p0[1])):
        if p == 0:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            if r > t1:
                return None
            t0 = max(t0, r)
        else:
            if r < t0:
                return None
            t1 = min(t1, r)
    return (p0[0] + t0 * dx, p0[1] + t0 * dy), (p0[0] + t1 * dx, p0[1] + t1 * dy)


def panel_title(sh: Sheet, x: float, y: float, letter: str, title: str) -> None:
    sh.text(x, y, letter, FS_LETTER, INK, bold=True)
    sh.text(x + 0.26, y, title, FS_TITLE, INK, bold=True)


def swatch(sh: Sheet, x: float, y: float, kind: str, w: float = 0.2, h: float = 0.075) -> None:
    """Materials legend swatch. kind: steel | foam | frp | air | unspec."""
    if kind == "unspec":
        sh.rect(x, y - h / 2, w, h, fc=MID, ec=INK, lw=W035)
        return
    sh.rect(x, y - h / 2, w, h, fc="white", ec=INK, lw=W035)
    if kind == "steel":
        sh.hatch(x, y - h / 2, w, h, 45, 0.028, W013)
    elif kind == "frp":
        sh.hatch(x, y - h / 2, w, h, 135, 0.016, W013)
    elif kind == "foam":
        sh.foam(x, y - h / 2, w, h, vertical=False, pitch=0.05)


# ---------------------------------------------------------------- panel (a)
def draw_section(sh: Sheet, crate_mean: np.ndarray) -> None:
    """Panel (a): section A-A through the pod, width x height, at mid-depth, to scale."""
    s = S_MAIN
    x0, y0 = 0.93, 1.48

    def X(mm: float) -> float:
        return x0 + mm * s

    def Z(mm: float) -> float:
        return y0 + mm * s

    z_roof = EXT_H - WALL
    z_cold0 = z_roof - CAV_H
    z_bulk0 = z_cold0 - BULK
    z_bay0 = z_bulk0 - MECH

    sh.rect(0.05, 0.45, 5.05, 3.80, ec=INK, lw=W025, z=1)

    # ---- sandwich walls: PU zig-zag between steel (outer, heavy line) and FRP (inner, medium line)
    def sandwich(x: float, z: float, w: float, h: float, vertical: bool) -> None:
        sh.rect(X(x), Z(z), w * s, h * s, fc="white", ec=INK, lw=W050, z=2)
        sh.foam(X(x), Z(z), w * s, h * s, vertical, pitch=0.075)

    sandwich(0, 80, WALL, z_roof - 80, True)
    sandwich(EXT_W - WALL, 80, WALL, z_roof - 80, True)
    sandwich(0, z_roof, EXT_W, WALL, False)
    sandwich(0, 0, EXT_W, 80, False)
    # bulkhead: PU only
    sh.rect(X(WALL), Z(z_bulk0), (EXT_W - 2 * WALL) * s, BULK * s, fc="white", ec=INK,
            lw=W050, z=2)
    sh.foam(X(WALL), Z(z_bulk0), (EXT_W - 2 * WALL) * s, BULK * s, False, pitch=0.05)
    # steel skin on the outside (0.7 mm line), FRP liner on the inside (0.35 mm line); both over-scale
    for xs_, ys_ in (([X(0)] * 2, [Z(0), Z(EXT_H)]), ([X(EXT_W)] * 2, [Z(0), Z(EXT_H)]),
                     ([X(0), X(EXT_W)], [Z(EXT_H)] * 2), ([X(0), X(EXT_W)], [Z(0)] * 2)):
        sh.line(xs_, ys_, INK, W070, z=5, cap="projecting")
    for xs_, ys_ in (([X(WALL)] * 2, [Z(80), Z(z_roof)]),
                     ([X(EXT_W - WALL)] * 2, [Z(80), Z(z_roof)]),
                     ([X(WALL), X(EXT_W - WALL)], [Z(z_roof)] * 2),
                     ([X(WALL), X(EXT_W - WALL)], [Z(80)] * 2)):
        sh.line(xs_, ys_, INK, W035, z=5)
    # 100 mm the repo does not itemise: unhatched, labelled
    sh.rect(X(WALL), Z(80), (EXT_W - 2 * WALL) * s, 100 * s, fc="white", ec=GREY, lw=W025,
            ls=(0, (4, 3)), z=3)
    sh.text(X(EXT_W / 2), Z(130), "unspecified 100", FS_S, GREY, "center")
    # legs (material not specified)
    for lx in (50, EXT_W - 120):
        sh.rect(X(lx), Z(-LEG), 70 * s, LEG * s, fc=MID, ec=INK, lw=W035, z=2)

    # mechanical bay
    sh.rect(X(160), Z(z_bay0 + 20), 230 * s, 130 * s, fc="white", ec=INK, lw=W035, z=4)
    sh.circle(X(275), Z(z_bay0 + 85), 38 * s, "none", INK, W035)
    sh.text(X(275), Z(z_bay0 + 190), "Compressor", FS_S, INK, "center")
    cw_, ch_ = 80 * s, 200 * s
    sh.rect(X(1215), Z(z_bay0 + 20), cw_, ch_, fc="white", ec=INK, lw=W035, z=4)
    for k in range(1, 5):
        sh.line([X(1215) + k * cw_ / 5] * 2, [Z(z_bay0 + 20), Z(z_bay0 + 20) + ch_], INK, W013, z=5)
    sh.text(X(1010), Z(z_bay0 + 125), "Condenser\n+ 12 V fan", FS_S, INK, "center")
    sh.text(X(EXT_W / 2), Z(z_bay0 + 125), "Mech. rm", FS_S, GREY, "center")

    # cold space: crates, coil
    cx0 = WALL
    tmp = crate_mean.reshape(P.CRATE_NX, P.CRATE_NY, P.CRATE_NZ)
    iy_mid = P.CRATE_NY // 2
    for ix in range(P.CRATE_NX):
        for iz in range(P.CRATE_NZ):
            xx = cx0 + CH_X + ix * (CR_X + CH_X)
            zz = z_cold0 + iz * (CR_Z + GAP_Z)
            sh.rect(X(xx), Z(zz), CR_X * s, CR_Z * s, fc="white", ec=INK, lw=W035, z=4)
            sh.text(X(xx + CR_X / 2), Z(zz + CR_Z / 2), f"{tmp[ix, iy_mid, iz]:.1f}", FS_S,
                    ACCENT, "center")
    coil_x = cx0 + COIL_X0 * DX
    coil_z = z_cold0 + (P.NZ - 1) * DZ
    sh.rect(X(coil_x), Z(coil_z), COIL_W * s, DZ * s, fc="white", ec=INK, lw=W035, z=5)
    nf = 24
    for k in range(1, nf):
        sh.line([X(coil_x) + k * COIL_W * s / nf] * 2, [Z(coil_z), Z(coil_z + DZ)], INK, W013, z=5.2)
    # air path (concept)
    for k in range(P.CRATE_NX + 1):
        xc = cx0 + CH_X / 2 + k * (CR_X + CH_X)
        sh.arrow((X(xc), Z(z_cold0 + STACK_H - 20)), (X(xc), Z(z_cold0 + 90)), GREY, W025,
                 ls=(0, (4, 2)), z=3)
    # door leaf (material not specified) with EPDM gasket line on the outer face
    sh.rect(X(EXT_W - WALL), Z(z_cold0 + DOOR_MARGIN), DOOR_T * s, (CAV_H - 2 * DOOR_MARGIN) * s,
            fc=MID, ec=INK, lw=W035, z=6)
    sh.line([X(EXT_W - WALL + DOOR_T)] * 2, [Z(z_cold0 + DOOR_MARGIN), Z(z_cold0 + CAV_H - DOOR_MARGIN)],
            INK, W070, z=7)

    # ---- view label and detail marker
    sh.text(X(0), 4.02, "Section A-A", FS_TITLE, INK, bold=True)
    sh.line([X(0), X(0) + 0.62], [3.945, 3.945], INK, W070)
    rb = 0.085
    bx, bz = X(EXT_W - 120), Z(EXT_H - WALL / 2)
    sh.circle(bx, bz, rb, "none", INK, W018, z=7, ls=(0, (4, 2)))
    sh.text(bx + 0.08, bz + 0.12, "B", FS_S, INK, "center", bold=True)

    # ---- dimensions. Left chain (smallest nearest), then overall
    xa, xb = X(0) - 0.17, X(0) - 0.40
    for za, zb, lab in ((z_roof, EXT_H, "80"), (z_cold0, z_roof, f"{CAV_H:.0f}"),
                        (z_bulk0, z_cold0, f"{BULK:.0f}"), (z_bay0, z_bulk0, f"{MECH:.0f}"),
                        (0, z_bay0, f"{BASE:.0f}")):
        sh.dim_v(Z(za), Z(zb), xa, lab, None)
    sh.dim_v(Z(0), Z(EXT_H), xb, f"{EXT_H:.0f}", None)
    for z in (0, z_bay0, z_bulk0, z_cold0, z_roof, EXT_H):
        sh.line([X(0) - GAP, xb - OVER], [Z(z)] * 2, INK, W025, z=2)
    # bottom chains
    yb1, yb2, yb3 = Z(-LEG) - 0.17, Z(-LEG) - 0.34, Z(-LEG) - 0.51
    edges = [WALL]
    for _ in range(P.CRATE_NX):
        edges += [edges[-1] + CH_X, edges[-1] + CH_X + CR_X]
    edges.append(edges[-1] + CH_X)
    for k in range(len(edges) - 1):
        sh.dim_h(X(edges[k]), X(edges[k + 1]), yb1, f"{edges[k + 1] - edges[k]:.0f}", None)
    sh.dim_h(X(WALL), X(EXT_W - WALL), yb2, f"{CAV_W:.0f}", None)
    sh.dim_h(X(0), X(EXT_W), yb3, f"{EXT_W:.0f}", None)
    for xx, ylow in [(e, yb1) for e in edges] + [(WALL, yb2), (EXT_W - WALL, yb2), (0, yb3),
                                                    (EXT_W, yb3)]:
        sh.line([X(xx)] * 2, [Z(-LEG) - GAP, ylow - OVER], INK, W025, z=2)
    # right chain: stack 980 and plenum 60
    xr = X(EXT_W) + 0.17
    sh.dim_v(Z(z_cold0), Z(z_cold0 + STACK_H), xr, f"{STACK_H:.0f}", None)
    sh.dim_v(Z(z_cold0 + STACK_H), Z(z_roof), xr, f"{PLENUM:.0f}", None)
    for z in (z_cold0, z_cold0 + STACK_H, z_roof):
        sh.line([X(EXT_W) + GAP, xr + OVER], [Z(z)] * 2, INK, W025, z=2)

    # ---- balloons on the section -> parts list
    bxc = 3.40
    items = [
        ("4", (X(coil_x + COIL_W), Z(coil_z + DZ / 2)), 3.40),
        ("5", (X(1265), Z(1150)), 3.12),
        ("6", (X(EXT_W - WALL + DOOR_T), Z(700)), 2.62),
        ("7", (X(1250), Z(z_bulk0 + 25)), 2.20),
        ("8", (X(1300), Z(z_bay0 + 235)), 1.95),
        ("9", (X(EXT_W - 50), Z(-25)), 1.55),
    ]
    for num, tip, by in items:
        sh.line([tip[0], bxc - 0.058], [tip[1], by], INK, W018, z=6)
        sh.dot(tip[0], tip[1], 0.017, INK, z=7)
        sh.balloon(bxc, by, num)

    # ---- key view with cutting plane
    kx, ky, kw, kh = 3.56, 3.80, 0.56, 0.40
    sh.rect(kx, ky, kw, kh, fc="white", ec=INK, lw=W035)
    sh.rect(kx + WALL * kw / EXT_W, ky + WALL * kh / EXT_D, (EXT_W - 2 * WALL) * kw / EXT_W,
            (EXT_D - 2 * WALL) * kh / EXT_D, ec=INK, lw=W018)
    yc = ky + kh / 2
    sh.line([kx - 0.1, kx + kw + 0.1], [yc, yc], INK, W025, ls=(0, (8, 2, 1.5, 2)), z=6)
    for xe, sgn in ((kx - 0.1, 1), (kx + kw + 0.1, -1)):
        sh.line([xe, xe + sgn * 0.07], [yc, yc], INK, W070, z=7)
        sh.arrow((xe, yc), (xe, yc + 0.11), INK, W050, z=7)
        sh.text(xe - sgn * 0.03 - (0.045 if sgn > 0 else -0.045) * 0, yc - 0.075, "A", FS_T, INK,
                "center", mono=True)
    sh.text(kx + kw + 0.2, ky + 0.30, "Key view (plan)", FS_T, INK)
    sh.text(kx + kw + 0.2, ky + 0.19, "Cut plane A-A", FS_T, INK)
    sh.text(kx + kw + 0.2, ky + 0.08, "Arrows = view", FS_T, GREY)

    # ---- detail B (thickness direction enlarged; PU foam broken)
    m = s * DETAIL_MAG
    t_steel, t_frp, foam_draw = SKIN * m, LINER * m, 0.50
    dx0, dy0, dh = 3.62, 2.95, 0.50
    xs0, xs1 = dx0, dx0 + t_steel
    xf1 = xs1 + foam_draw
    xr1 = xf1 + t_frp
    sh.hatch(xs0, dy0, t_steel, dh, 45, 0.016, W013)
    sh.hatch(xf1, dy0, t_frp, dh, 135, 0.009, W013)
    sh.foam(xs1, dy0, foam_draw, dh, True, pitch=0.09)
    for xx in (xs0, xs1, xf1, xr1):
        sh.line([xx, xx], [dy0, dy0 + dh], INK, W035 if xx in (xs1, xf1) else W050, z=4)
    sh.line([xs0, xr1], [dy0, dy0], INK, W035, z=4)
    sh.line([xs0, xr1], [dy0 + dh, dy0 + dh], INK, W035, z=4)
    yd1, yd2 = dy0 + dh + 0.10, dy0 + dh + 0.22
    sh.dim_h(xs0, xs1, yd1, "3", dy0 + dh)
    sh.dim_h(xs1, xf1, yd1, f"{FOAM:.0f}", dy0 + dh)
    sh.dim_h(xf1, xr1, yd1, "3", dy0 + dh)
    sh.dim_h(xs0, xr1, yd2, f"{WALL:.0f}", dy0 + dh, ext=False)
    for xx in (xs0, xr1):
        sh.line([xx, xx], [yd1 + OVER, yd2 + OVER], INK, W025, z=2)
    xbr = (xs1 + xf1) / 2
    for dxo in (-0.17, 0.17):     # break marks on the 74 dimension line
        sh.line([xbr + dxo - 0.012, xbr + dxo + 0.012], [yd1 - 0.03, yd1 + 0.03], INK, W025, z=6)
    for xc, num, tip_y in ((xs0 + t_steel / 2, "1", dy0 + 0.1), ((xs1 + xf1) / 2 - 0.12, "2", dy0 + 0.1),
                           (xf1 + t_frp / 2, "3", dy0 + 0.1)):
        by = dy0 - 0.12
        sh.line([xc, xc], [tip_y, by + 0.058], INK, W018, z=6)
        sh.dot(xc, tip_y, 0.017, INK, z=7)
        sh.balloon(xc, by, num)
    sh.text(xr1 + 0.12, dy0 + 0.44, "Detail B", FS_S, INK, bold=True)
    sh.text(xr1 + 0.12, dy0 + 0.33, "Scale ×10", FS_T, INK)
    sh.text(xr1 + 0.12, dy0 + 0.22, "PU foam cut", FS_T, GREY)
    sh.text(xr1 + 0.12, dy0 + 0.11, "Same, all 6 faces", FS_T, INK)

    # ---- parts list + materials legend
    px, py, pp = 3.50, 2.62, 0.102
    sh.text(px, py + 0.08, "Parts list · materials", FS_S, INK, bold=True)
    sh.line([px, 5.0], [py + 0.0, py + 0.0], INK, W018, z=2)
    y = py - 0.09
    for num, kind, label in (("1", "steel", "Steel sheet 3 · outer skin"), ("2", "foam", "PU foam 74"),
                             ("3", "frp", "FRP 3 · inner liner")):
        sh.balloon(px + 0.06, y, num)
        swatch(sh, px + 0.17, y, kind, 0.22, 0.07)
        sh.text(px + 0.45, y, label, FS_T, INK)
        y -= pp
    rows: list[tuple[str, list[str]]] = [
        ("4", ["Evaporator coil face", f"{COIL_W:.0f} × {COIL_D:.0f} (model)"]),
        ("5", ["Crates 36", "3 × 3 × 4 · 10 kg", f"{CR_X:.0f} × {CR_Y:.0f} × {CR_Z:.0f}"]),
        ("6", ["Door 55 · EPDM", f"Width {DOOR_W:.0f} · 3 hinges"]),
        ("7", ["Sealed bulkhead PU 50"]),
        ("8", ["Machine room 250"]),
        ("9", ["Legs 50 · base plate 80"]),
    ]
    for num, lines in rows:
        sh.balloon(px + 0.06, y, num)
        for k, ln in enumerate(lines):
            sh.text(px + 0.17, y, ln, FS_T, INK, bold=(k == 0 and len(lines) > 1))
            y -= pp
    # legend (swatches and notes)
    y -= 0.02
    sh.line([px, 5.0], [y + 0.05, y + 0.05], INK, W018, z=2)
    y -= 0.04
    swatch(sh, px, y, "air", 0.22, 0.07)
    sh.text(px + 0.28, y, "Air layer · no hatching", FS_T, INK)
    y -= pp
    swatch(sh, px, y, "unspec", 0.22, 0.07)
    sh.text(px + 0.28, y, "Unspecified (door, legs)", FS_T, INK)
    y -= pp
    for t1, col in (("Number in crate (°C)", ACCENT), ("13 °C setpoint mean, model", ACCENT),
                    ("Grey arrows = air path", GREY), ("(concept; incl. machine room)", GREY)):
        sh.text(px, y, t1, FS_T, col)
        y -= pp

    # ---- title block strip (bottom left)
    ty0, th = 0.50, 0.26
    cells = [0.10, 0.88, 1.74, 2.76, 3.40]
    sh.rect(cells[0], ty0, cells[-1] - cells[0], th, ec=INK, lw=W035, z=2)
    for cx_ in cells[1:-1]:
        sh.line([cx_, cx_], [ty0, ty0 + th], INK, W025, z=2)
    sh.text(cells[0] + 0.05, ty0 + 0.17, "Section A-A", FS_S, INK, bold=True)
    sh.text(cells[0] + 0.05, ty0 + 0.06, "Depth centre", FS_T, INK)
    sh.text(cells[1] + 0.05, ty0 + 0.17, "Units: mm", FS_S, INK, bold=True)
    sh.text(cells[1] + 0.05, ty0 + 0.06, "3rd-angle proj.", FS_T, INK)
    # graphic scale bar for the sheet scale (graduations are drawing aids, not data)
    bar_mm = 400.0
    bx0, by0 = cells[2] + 0.08, ty0 + 0.09
    seg = bar_mm / 2 * s
    for k in range(2):
        sh.rect(bx0 + k * seg, by0, seg, 0.04, fc=INK if k == 0 else "white", ec=INK, lw=W025)
    for k, lab in enumerate(("0", "200", "400")):
        sh.text(bx0 + k * seg, by0 + 0.115, lab, FS_T, INK, "center")
    sh.text(bx0 + 2 * seg + 0.06, by0 + 0.02, "mm", FS_T, INK)
    # third-angle projection symbol: end view (circles) on the LEFT, truncated cone on the right
    cx0, cy0 = cells[3] + 0.17, ty0 + th / 2
    for r, lw in ((0.085, W025), (0.045, W025)):
        sh.circle(cx0, cy0, r, "none", INK, lw, z=6)
    sh.line([cx0 - 0.11, cx0 - 0.09], [cy0, cy0], INK, W013, z=6)
    sh.line([cx0 + 0.09, cx0 + 0.11], [cy0, cy0], INK, W013, z=6)
    tx = cx0 + 0.20
    sh.ax.add_patch(Polygon([(tx, cy0 + 0.085), (tx + 0.17, cy0 + 0.045), (tx + 0.17, cy0 - 0.045),
                             (tx, cy0 - 0.085)], closed=True, fc="none", ec=INK, lw=W025, zorder=6))
    sh.line([tx - 0.04, tx + 0.22], [cy0, cy0], INK, W013, ls=(0, (8, 2, 1.5, 2)), z=6)


# ---------------------------------------------------------------- panel (b)
def draw_loop(sh: Sheet, b: dict[str, float]) -> None:
    """Panel (b): refrigeration loop, drawn counter-clockwise with the repo's parts and numbers."""
    sh.rect(5.25, 2.62, 5.50, 1.63, ec=INK, lw=W025, z=1)
    xL, xR, yT, yB, ym = 6.15, 7.40, 3.80, 2.98, 3.39
    cx, hw, hh = 6.78, 0.38, 0.11                  # heat exchanger boxes: centre x, half width/height
    r_out, r_in = 0.19, 0.115                      # hermetic shell, compressor
    cap_lo, cap_hi = 3.31, 3.53

    def pipe(xs: list[float], ys: list[float]) -> None:
        sh.line(xs, ys, INK, W070, z=3, cap="projecting")

    # pipes (orthogonal runs only), flow counter-clockwise
    pipe([xR, xR, cx + hw], [ym + r_out, yT, yT])             # discharge riser, then left to condenser
    pipe([cx - hw, xL, xL], [yT, yT, cap_hi])                  # condenser outlet, down the left side
    pipe([xL, xL, cx - hw], [cap_lo, yB, yB])                  # below capillary, then right to evaporator
    pipe([cx + hw, xR, xR], [yB, yB, ym - r_out])              # evaporator outlet, up to suction
    # capillary: narrow elongated coil, labelled, dimensions undetermined
    zy = np.linspace(cap_hi, cap_lo, 11)
    sh.line([xL + (0.035 if k % 2 else -0.035) for k in range(11)], list(zy), INK, W035, z=5)
    # heat exchangers (outline 0.35, coil 0.35)
    for yc_ in (yT, yB):
        sh.rect(cx - hw, yc_ - hh, 2 * hw, 2 * hh, fc="white", ec=INK, lw=W035, z=4)
        zx = np.linspace(cx - hw + 0.06, cx + hw - 0.06, 9)
        sh.line(list(zx), [yc_ + (0.06 if k % 2 else -0.06) for k in range(9)], INK, W035, z=5)
    # compressor: V in a circle inside a hermetic shell, suction (wide) at the bottom, discharge at the top
    sh.circle(xR, ym, r_out, "white", INK, W035, z=4)
    sh.circle(xR, ym, r_in, "white", INK, W035, z=5)
    top = (xR, ym + r_in)
    for sgn in (-1, 1):
        sh.line([top[0], xR + sgn * r_in * math.cos(math.radians(30))],
                [top[1], ym - r_in * math.sin(math.radians(30))], INK, W035, z=6)
    # flow arrowheads on every run
    sh.head((xR, 3.74), (0, 1), INK, 6, 1.3, 2.3)
    sh.head((cx + hw + 0.14, yT), (-1, 0), INK, 6, 1.3, 2.3)
    sh.head((cx - hw - 0.18, yT), (-1, 0), INK, 6, 1.3, 2.3)
    sh.head((xL, 3.68), (0, -1), INK, 6, 1.3, 2.3)
    sh.head((xL, 3.22), (0, -1), INK, 6, 1.3, 2.3)
    sh.head((xL + 0.14, yB), (1, 0), INK, 6, 1.3, 2.3)
    sh.head((cx + hw + 0.14, yB), (1, 0), INK, 6, 1.3, 2.3)
    sh.head((xR, 3.12), (0, 1), INK, 6, 1.3, 2.3)

    # state points on ticks
    def state(num: str, px: float, py: float, dx: float, dy: float) -> tuple[float, float]:
        rr = 0.055
        ex, ey = px + dx, py + dy
        sh.line([px, ex], [py, ey], INK, W025, z=6)
        c = (ex + math.copysign(rr, dx) if dx else ex, ey + math.copysign(rr, dy) if dy else ey)
        sh.circle(c[0], c[1], rr, "white", INK, W035, z=7)
        sh.text(c[0], c[1], num, FS_T, INK, "center", z=8)
        return c

    t_evap = SETPOINT_C - EM.EVAP_APPROACH_K
    t_cond = b["t_amb_day"] + EM.COND_APPROACH_K
    q_evap, p_el = RATED[RPM_HOLD][1], RATED[RPM_HOLD][2]
    q_cond = q_evap + p_el
    c1 = state("1", xR, 3.03, 0.07, 0)
    c2 = state("2", xR, 3.66, 0.07, 0)
    c3 = state("3", 6.25, yT, 0, 0.07)
    c4 = state("4", xL, 3.10, -0.07, 0)
    sh.text(c1[0] + 0.09, c1[1], f"+{t_evap:.0f} °C", FS_S, ACCENT, bold=True)
    sh.text(c2[0] + 0.09, c2[1], "Discharge", FS_S, INK)
    sh.text(c3[0] - 0.09, c3[1], f"{t_cond:.1f} °C", FS_S, ACCENT, "right", bold=True)
    sh.text(c4[0] - 0.09, c4[1], f"+{t_evap:.0f} °C", FS_S, ACCENT, "right", bold=True)

    # tags
    sh.tag(6.24, 3.60, "COND", "Condenser")
    sh.tag(6.24, 3.17, "EVAP", "Evaporator")
    sh.tag(xR - r_out - 0.03, 3.45, "COMP", "Compressor", ha="right")
    sh.text(xR - r_out - 0.03, 3.34, "BD80CN", FS_T, INK, "right", mono=True)
    sh.tag(xL - 0.07, 3.47, "CAP", "Capillary", ha="right")
    sh.text(xL - 0.07, 3.36, "size TBD", FS_T, GREY, "right")

    # condenser: heat out and fan + air stream
    sh.arrow((6.52, yT + hh - 0.03), (6.52, 4.00), INK, W050, z=6, scale=1.4, wscale=2.2)
    sh.text(6.44, 4.08, f"Heat rejected {q_cond:.0f} W calc.", FS_T, ACCENT, "right")
    fan = (7.0, 4.08)
    sh.circle(fan[0], fan[1], 0.06, "white", INK, W035, z=5)
    for ang in (90, 210, 330):
        a = math.radians(ang)
        sh.line([fan[0], fan[0] + 0.05 * math.cos(a)], [fan[1], fan[1] + 0.05 * math.sin(a)], INK,
                W035, z=6)
    for xa_ in (6.92, 7.0, 7.08):
        sh.arrow((xa_, 4.015), (xa_, 3.925), GREY, W025, ls=(0, (3, 2)), z=3, scale=0.8)
        sh.arrow((xa_, yT - hh), (xa_, 3.595), GREY, W025, ls=(0, (3, 2)), z=3, scale=0.8)
    sh.text(7.14, 4.08, f"Ambient {b['t_amb_day']:.1f} °C", FS_T, INK)
    # evaporator: heat in and cold-store air path
    sh.arrow((6.52, 2.73), (6.52, yB - hh), INK, W050, z=6, scale=1.4, wscale=2.2)
    sh.text(6.44, 2.715, f"Abs. {q_evap:.0f} W datasheet", FS_T, INK, "right")
    for xa_ in (6.92, 7.0, 7.08):
        sh.arrow((xa_, 2.745), (xa_, yB - hh - 0.005), GREY, W025, ls=(0, (3, 2)), z=3, scale=0.8)
        sh.arrow((xa_, yB + hh), (xa_, 3.20), GREY, W025, ls=(0, (3, 2)), z=3, scale=0.8)
    sh.text(7.14, 2.715, f"Cold-store air {SETPOINT_C:.0f} °C", FS_T, INK)
    # compressor: work in
    sh.arrow((7.98, ym), (xR + r_out + 0.01, ym), INK, W050, z=6, scale=1.4, wscale=2.2)
    sh.text(7.62, ym + 0.10, f"Power {p_el:.1f} W", FS_T, INK)
    sh.text(7.62, ym - 0.10, "datasheet", FS_T, INK)

    # right column: compressor datasheet and design points (strings unchanged)
    x = 8.3
    top, dy = 4.12, 0.118
    head: list[tuple[str, str]] = [
        ("Secop BD80CN (101Z0403)", INK),
        ("R290 · 12/24 V DC · 2,000–3,500 rpm", INK),
        (f"Charge limit {MAX_CHARGE_G} g max (compressor limit)", INK),
        (f"Cond. limit {COND_LIMIT_C} °C cont. · {COND_LIMIT_SHORT_C} °C short", INK),
        ("Datasheet rating: evap +5, cond 45, amb 32 °C", GREY),
    ]
    y = top
    for k, (t1, col) in enumerate(head):
        sh.text(x, y, t1, FS_S, col, bold=(k == 0))
        y -= dy
    cols = (x, x + 0.55, x + 1.15, x + 1.85)
    for cx_, t1 in zip(cols, ("rpm", "Cooling", "Power", "COP")):
        sh.text(cx_, y, t1, FS_S, GREY)
    y -= dy
    for rpm in (RPM_HOLD, RPM_BOOST):
        vals = (f"{rpm:,}", f"{RATED[rpm][1]:.0f} W", f"{RATED[rpm][2]:.1f} W",
                f"{RATED_COP[rpm]:.2f}")
        for cx_, t1 in zip(cols, vals):
            sh.text(cx_, y, t1, FS_S, INK)
        y -= dy
    tail: list[tuple[str, str]] = [
        (f"System COP {b['cop']:.2f} (Feb model, Carnot {EM.CARNOT_FRACTION:.3f})", ACCENT),
        (f"Evaporating {t_evap:.0f} °C = setpoint {SETPOINT_C:.0f} − {EM.EVAP_APPROACH_K:.0f} K", ACCENT),
        (f"Condensing {t_cond:.1f} °C = ambient {b['t_amb_day']:.1f} + {EM.COND_APPROACH_K:.0f} K", ACCENT),
        ("Capillary · evap. coil UA target 30 W/K", INK),
    ]
    for t1, col in tail:
        sh.text(x, y, t1, FS_S, col)
        y -= dy


# ---------------------------------------------------------------- panel (c)
def fuse(sh: Sheet, x: float, y: float, w: float = 0.16, h: float = 0.07) -> None:
    """Fuse symbol: rectangle with the conductor running through it."""
    sh.rect(x, y - h / 2, w, h, fc="white", ec=INK, lw=W035, z=5)
    sh.line([x, x + w], [y, y], INK, W035, z=6)


def draw_electrical(sh: Sheet, b: dict[str, float]) -> None:
    """Panel (c): single-line diagram PV1 - F2 - MPPT1 - bus - F1 - BAT1, load on the bus."""
    sh.rect(5.25, 0.45, 3.20, 1.72, ec=INK, lw=W025, z=1)
    yc = 1.62
    cond = W050
    # PV1: square with diagonal, two incoming arrows
    pv0, pv1 = 5.33, 5.65
    sh.rect(pv0, yc - 0.16, pv1 - pv0, 0.32, fc="white", ec=INK, lw=W035, z=4)
    sh.line([pv0, pv1], [yc - 0.16, yc + 0.16], INK, W035, z=5)
    for xr_ in (5.42, 5.54):
        sh.arrow((xr_ - 0.09, 1.93), (xr_, yc + 0.16 + 0.005), INK, W025, z=5, scale=0.9)
    sh.text(5.64, 1.92, "PV1", FS_T, INK, mono=True)
    sh.text(5.33, 2.07, f"Supply {b['supply']:,.0f} Wh/day", FS_S, ACCENT)
    sh.text(5.68, yc + 0.075, "+", FS_T, INK, "center")
    sh.text(5.68, yc - 0.085, "-", FS_T, INK, "center")
    # conductors
    sh.line([pv1, 5.80], [yc, yc], INK, cond)
    fuse(sh, 5.80, yc)
    sh.line([5.96, 6.16], [yc, yc], INK, cond)
    sh.dc_mark(6.06, yc + 0.07)
    sh.text(5.88, yc + 0.085, "F2", FS_T, INK, "center", mono=True)
    sh.text(5.88, yc - 0.20, "rating TBD", FS_T, GREY, "center")
    # MPPT1: converter rectangle split by a diagonal, DC in both halves
    m0, m1 = 6.16, 6.74
    sh.rect(m0, yc - 0.17, m1 - m0, 0.34, fc="white", ec=INK, lw=W035, z=4)
    sh.line([m0, m1], [yc - 0.17, yc + 0.17], INK, W035, z=5)
    sh.dc_mark(m0 + 0.14, yc + 0.095, 0.1)
    sh.dc_mark(m1 - 0.14, yc - 0.095, 0.1)
    sh.text(6.45, 1.88, "MPPT1", FS_T, INK, "center", mono=True)
    # bus
    bus = 7.04
    sh.line([m1, bus], [yc, yc], INK, cond)
    sh.dc_mark(6.89, yc + 0.07)
    sh.dot(bus, yc, 0.03)
    sh.line([bus, bus], [yc, 1.84], INK, cond)
    sh.rect(6.74, 1.84, 0.60, 0.26, fc="white", ec=INK, lw=W035, z=4)
    sh.tag(6.78, 2.03, "LOAD", "Load")
    sh.text(6.78, 1.92, f"{b['demand']:,.0f} Wh/d", FS_T, ACCENT)
    # F1 between bus and battery
    sh.line([bus, 7.22], [yc, yc], INK, cond)
    fuse(sh, 7.22, yc)
    sh.line([7.38, 7.60], [yc, yc], INK, cond)
    sh.dc_mark(7.49, yc + 0.07)
    sh.text(7.30, yc + 0.085, "F1", FS_T, INK, "center", mono=True)
    sh.text(7.30, yc - 0.20, "rating TBD", FS_T, GREY, "center")
    # BAT1: pairs of long-thin and short-thick plates, polarity
    for xl_, xs_ in ((7.66, 7.72), (7.80, 7.86)):
        sh.line([xl_, xl_], [yc - 0.13, yc + 0.13], INK, W035, z=5)
        sh.line([xs_, xs_], [yc - 0.065, yc + 0.065], INK, W070, z=5)
    sh.line([7.60, 7.66], [yc, yc], INK, cond)
    sh.line([7.86, 7.96], [yc, yc], INK, cond)
    sh.text(7.62, yc + 0.095, "+", FS_T, INK, "center")
    sh.text(7.94, yc + 0.075, "-", FS_T, INK, "center")
    sh.text(7.78, 1.88, "BAT1", FS_T, INK, "center", mono=True)
    sh.text(8.38, 2.07, "earthing TBD", FS_T, GREY, "right")
    # ratings and names beside the elements
    rows_pv = ("Solar", "450 W (STC)", "Fixed tilt 8–10°", "Module size TBD")
    rows_mp = ("Charge controller", "Victron", "SmartSolar", "MPPT 100/50")
    rows_bt = ("Battery LiFePO4", "12.8 V · 400 Ah", "4 series × 4 parallel")
    for xx, rows in ((5.31, rows_pv), (6.27, rows_mp), (7.28, rows_bt)):
        for k, t1 in enumerate(rows):
            col = GREY if t1 in ("Module size TBD", "4 series × 4 parallel") else INK
            sh.text(xx, 1.28 - 0.10 * k, t1, FS_T, col, bold=(k == 0))
    nameplate = 12.8 * 400 / 1000.0
    lines = [
        ("16 × EVE LF100LA · cell 3.2 V 100 Ah · 118.5 × 160 × 50.1 mm", INK),
        (f"4S4P = 12.8 V · 400 Ah = {nameplate:.2f} kWh (nameplate)", INK),
        (f"Model usable {C.BATTERY_KWH} kWh × {C.BATTERY_USABLE_DOD} = "
         f"{b['usable_wh'] / 1000:.2f} kWh available", ACCENT),
    ]
    y = 0.865
    for t1, col in lines:
        sh.text(5.31, y, t1, FS_S, col)
        y -= 0.10
    sh.text(5.31, 0.54, f"No-sun {b['autonomy_h']:.0f} h", FS_TITLE + 1.5, ACCENT, bold=True)
    sh.text(6.66, 0.54, f"= {b['usable_wh']:,.0f} Wh ÷ {b['demand']:,.0f} Wh/day × 24 h", FS_S,
            ACCENT)


# ---------------------------------------------------------------- panel (d)
def draw_budget(sh: Sheet, b: dict[str, float]) -> None:
    """Panel (d): the ledger behind the demand, supply and autonomy numbers (unchanged)."""
    sh.rect(8.55, 0.45, 2.20, 1.72, ec=INK, lw=W025, z=1)
    bar_x0, bar_scale = 9.95, 0.72 / b["thermal"]
    rows: list[tuple[str, float, str, bool]] = [
        ("Conduction", b["conduction"], GREY, False),
        ("Ventilation", b["infiltration"], GREY, False),
        ("Pulldown", b["pulldown"], GREY, False),
        ("Respiration", b["respiration"], GREY, False),
        ("Total heat load", b["thermal"], ACCENT, True),
        (f"÷ COP {b['cop']:.2f} comp.", b["comp."], GREY, False),
        ("Controls · evap. fan", b["parasitics"], GREY, False),
        ("Condenser fan", b["cond_fan"], GREY, False),
        ("Elec. demand", b["demand"], ACCENT, True),
        (f"Solar {C.ARRAY_W:.0f} W supply", b["supply"], ACCENT, True),
    ]
    y = 2.06
    step = 0.118
    for label, val, col, strong in rows:
        sh.text(8.62, y, label, FS_S, ACCENT if strong else INK, bold=strong)
        sh.text(9.88, y, f"{val:,.0f}", FS_S, ACCENT if strong else INK, "right", bold=strong)
        sh.rect(bar_x0, y - 0.035, max(val * bar_scale, 0.006), 0.07, fc=col, ec="none", z=3)
        y -= step
        if label in ("Respiration", "Elec. demand"):
            sh.line([8.62, 10.7], [y + step / 2 + 0.003] * 2, MID, W018, z=2)
    sh.text(8.62, y, "Supply − demand", FS_S, ACCENT, bold=True)
    sh.text(9.88, y, f"+{b['margin']:,.0f}", FS_S, ACCENT, "right", bold=True)
    y -= step
    sh.text(8.62, y, "Compr. run", FS_S, INK)
    sh.text(9.88, y, f"{b['run_h']:.1f} h/day", FS_S, ACCENT, "right")
    sh.text(8.62, 0.56, f"Wh/day · Ho Feb · {SETPOINT_C:.0f} °C · rounded", FS_S, GREY)


# ---------------------------------------------------------------- main
def main() -> None:
    """Build the figure, verify glyphs, write the PNG."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    setup_fonts()
    data = json.loads(THERMAL_JSON.read_text())
    crate_mean = np.array(data["steady_state"]["crate_mean_c"])
    assert crate_mean.size == 36 == P.CRATE_NX * P.CRATE_NY * P.CRATE_NZ
    b = energy_budget()
    log.info("budget: %s", {k: round(v, 2) for k, v in b.items()})

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")
    sh = Sheet(fig)
    draw_section(sh, crate_mean)
    draw_loop(sh, b)
    draw_electrical(sh, b)
    draw_budget(sh, b)
    panel_title(sh, 0.05, 4.42, "a", "Cold-store section · width × height, depth centre · dimensions mm")
    panel_title(sh, 5.25, 4.42, "b", "Refrigeration cycle · R290 (propane)")
    panel_title(sh, 5.25, 2.40, "c", "Power · battery · autonomy")
    panel_title(sh, 8.55, 2.40, "d", "Energy budget")
    sh.text(0.05, 0.22,
            "Design values · model calculation · component datasheets · Ho, Ghana, February basis", FS_S, INK)
    sh.text(0.05, 0.09, "Sources: hardware_spec.md · cad/harvestguard_pod.scad · sim/pod_thermal_3d.py · "
            "sim/ghana_energy_model.py · COMPRESSOR_DECISION.md (HarvestGuard repository).", FS_S, GREY)
    # colour key
    kx = 4.9
    for col, lab, dx in ((INK, "Black: design / datasheet", 1.55), (ACCENT, "Violet: model calculation", 1.55),
                         (GREY, "Grey: unspecified / concept", 1.5)):
        sh.line([kx, kx + 0.14], [0.22, 0.22], col, W070)
        sh.text(kx + 0.18, 0.22, lab, FS_T, col)
        kx += dx
    log.info("every one of %d drawn characters is in its font", verify_glyphs(fig))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI, facecolor="white")
    plt.close(fig)
    log.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
