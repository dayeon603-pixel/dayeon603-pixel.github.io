"""Aegis wafer figure, third version: fab-style board drawing plus model results.

(a) bench control board, top view, drawn to scale with KiCad footprint geometry, silkscreen
     designators, dimension lines, a title block and the netlist's P28V grouping, plus a 4x detail
     of heater channel 1 with its airwires.
(b) allowable power density along the coolant path: closed form and the 14-block discrete optimum.
(c) total power: uniform, 14-block, continuous grading.
(d) temperature along the flow from the two-dimensional conjugate solve.

Sources (all read-only, in ~/ventures/aegis-wafer)
  (a) hardware/bench_control_placement.csv (centres, rotation, footprint), hardware/placement_gen.py
       (BOARD_W_MM, BOARD_H_MM, EDGE_KEEPOUT_MM, TC_ISOLATION_MM), hardware/netlist_gen.py (nets),
       hardware/BENCH_CONTROL_BOARD.md (28 V, 47 ohm, 12 A fuse, 2 oz copper).
  (b)-(d) are RECOMPUTED here by importing analysis/optimal_grading.py, discrete_optimum.py and
       conjugate_2d.py; the healing length and the channel edge are read from results/sweep.json.
       They are model results, not measurements. Each is asserted against the value in
       docs/ABSTRACT_draft.md "Numbers, and where each comes from".
Footprint pad geometry is the standard KiCad library geometry as drawn here; the fuseholder clip
spacing and the vertical-TO-220 pad offset are drafting assumptions (see the report).
Deterministic: no randomness, no clock.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
import numpy as np  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle,
)
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

log = logging.getLogger("aegis_base")

REPO: Final = Path("/Users/chloekang/ventures/aegis-wafer")
FONT_PATHS: Final = tuple(
    f"/Users/chloekang/Library/Fonts/IBMPlexSansKR-{w}.otf" for w in ("Regular", "Bold")
)
PLACEMENT_CSV: Final = REPO / "hardware" / "bench_control_placement.csv"
SWEEP_JSON: Final = REPO / "results" / "sweep.json"
OUT: Final = Path("/Users/chloekang/dayeon603-pixel.github.io/img/fig_aegis.png")

# ---- style ----
INK, DARK, GREY, MID, LIGHT = "#222222", "#4A4846", "#8A8784", "#BDBBB8", "#E4E2DF"
ACCENT = "#5F5C8F"
PAD_C = "#5A5754"
LW: Final = 0.8
HAIR: Final = 0.35
FS: Final = 7.0
FS_TICK: Final = 6.5
FS_TITLE: Final = 8.5
FS_LETTER: Final = 12.0
FS_SILK: Final = 3.9
FS_TB: Final = 6.0
CONDENSE: Final = 0.80
FIG_W_IN, FIG_H_IN, DPI = 10.8, 4.6, 300
SHEET_W: Final = 6.35  # drawing sheet width, inches (panel a)

# ---- board facts, placement_gen.py ----
BOARD_W, BOARD_H = 240.0, 180.0
EDGE_KEEPOUT = 3.0
TC_ISOLATION = 25.0
N_CH, N_TC_BAR, N_TC_COOL = 14, 14, 2

# ---- drawing scale (inches per mm) ----
S_MAIN: Final = 0.016
S_DETAIL: Final = S_MAIN * 4.0
BOARD_OX, BOARD_OY = 0.50, 1.07

# strings drawn through TextPath (invisible to fig.findobj), checked for glyphs too
_PATH_STRINGS: list[str] = []


def setup_fonts() -> None:
    """Register IBM Plex Sans KR and set matplotlib defaults."""
    for p in FONT_PATHS:
        font_manager.fontManager.addfont(p)
    plt.rcParams.update({
        "font.family": "IBM Plex Sans KR", "axes.unicode_minus": False,
        "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "font.size": FS,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def verify_glyphs(fig: plt.Figure) -> int:
    """Every drawn character must exist in both OTFs; mathtext is forbidden.

    Args:
        fig: Finished figure.

    Returns:
        Number of distinct characters drawn.

    Raises:
        RuntimeError: On mathtext or a glyph missing from either font.
    """
    drawn: set[str] = set("".join(_PATH_STRINGS))
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if "$" in s:
            raise RuntimeError(f"mathtext in {s!r}")
        drawn |= set(s)
    drawn -= {"\n"}
    for path in FONT_PATHS:
        font = TTFont(path)
        cmap: set[int] = set()
        for table in font["cmap"].tables:
            cmap |= set(table.cmap)
        font.close()
        missing = sorted(c for c in drawn if ord(c) not in cmap)
        if missing:
            raise RuntimeError(f"{path} is missing {[(c, hex(ord(c))) for c in missing]}")
    return len(drawn)


# ===================================================================== model numbers (b)-(d)
@dataclass(frozen=True)
class Model:
    """Recomputed model results; see module docstring for sources."""

    heal_mm: float
    edge_mm: float
    lam_mm: float
    q_in: float
    q_out: float
    q_uniform: float
    p_uniform_kw: float
    p_opt_kw: float
    p_disc_kw: float
    gain_pct: float
    gain_disc_pct: float
    step_flux: np.ndarray  # W/cm2 per block
    x_mm: np.ndarray
    si_u: np.ndarray
    si_g: np.ndarray
    cool_u: np.ndarray
    cool_g: np.ndarray
    inlet_c: float
    limit_c: float
    flow_l_min: float


def compute_model() -> Model:
    """Recompute every physics number from the repo's own modules and results.

    Returns:
        The model results.

    Raises:
        AssertionError: If a recomputed value disagrees with ABSTRACT_draft.md's table.
    """
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REPO / "analysis"))
    import conjugate_2d as c2  # type: ignore[import-not-found]
    import discrete_optimum as do  # type: ignore[import-not-found]
    import optimal_grading as og  # type: ignore[import-not-found]
    from thermal_1d import CM2_PER_M2  # type: ignore[import-not-found]
    from wafer_scale import TSMC_FLOW_L_MIN  # type: ignore[import-not-found]

    sweep = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))
    heal = float(sweep["h1_spreading"]["healing_length_mm"])
    edge = float(sweep["h1_spreading"]["wafer_edge_mm"])

    ch = og.wafer_channel()
    area_cm2 = ch.area_m2 * CM2_PER_M2
    q_prof = og.optimal_flux_profile(ch, np.array([0.0, ch.edge_m])) / 1e4
    q_in, q_out = float(q_prof[0]), float(q_prof[1])
    p_u = og.uniform_total_power_w(ch)
    p_o = og.optimal_total_power_w(ch)
    q_uni = p_u / area_cm2
    n = do.BENCH_CELL_COUNT
    powers = do.discrete_cell_powers_w(ch, n)
    p_d = float(powers.sum())
    step_flux = powers * n / area_cm2

    nx, ny = 120, 40
    f_u, _ = c2.scale_shape_to_limit(ch, c2.uniform_shape(nx, ny))
    f_g, _ = c2.scale_shape_to_limit(ch, c2.graded_shape(ch, nx, ny))
    x = (np.arange(nx) + 0.5) * ch.edge_m / nx * 1e3

    m = Model(
        heal_mm=heal, edge_mm=edge, lam_mm=ch.grading_length_m * 1e3, q_in=q_in, q_out=q_out,
        q_uniform=q_uni, p_uniform_kw=p_u / 1e3, p_opt_kw=p_o / 1e3, p_disc_kw=p_d / 1e3,
        gain_pct=(p_o / p_u - 1) * 100, gain_disc_pct=(p_d / p_u - 1) * 100,
        step_flux=step_flux, x_mm=x, si_u=f_u.silicon_c.max(axis=1), si_g=f_g.silicon_c.max(axis=1),
        cool_u=f_u.coolant_c, cool_g=f_g.coolant_c, inlet_c=ch.inlet_c, limit_c=ch.limit_c,
        flow_l_min=TSMC_FLOW_L_MIN,
    )
    # ABSTRACT_draft.md "Numbers, and where each comes from" (lines 154-165)
    checks = [
        ("healing length 3.65 mm", round(m.heal_mm, 2), 3.65),
        ("uniform ceiling 35.6 W/cm2", round(m.q_uniform, 1), 35.6),
        ("inlet flux 56.0", round(m.q_in, 1), 56.0),
        ("outlet flux 31.6", round(m.q_out, 1), 31.6),
        ("P uniform 16.5 kW", round(m.p_uniform_kw, 1), 16.5),
        ("P graded 19.7 kW", round(m.p_opt_kw, 1), 19.7),
        ("gain 19.7 %", round(m.gain_pct, 1), 19.7),
        ("lam 376 mm", round(m.lam_mm), 376),
        ("edge 215 mm", round(m.edge_mm), 215),
        ("inlet 40 C", m.inlet_c, 40.0),
        ("flow 10 L/min", m.flow_l_min, 10.0),
        ("limit 105 C", m.limit_c, 105.0),
    ]
    for name, got, want in checks:
        assert got == want, f"{name}: recomputed {got}, document {want}"
        log.info("verified  %-28s recomputed %s", name, got)
    log.info("14-block total %.3f kW (+%.2f %%), 2D peak uniform %.2f / graded %.2f C",
             m.p_disc_kw, m.gain_disc_pct, m.si_u.max(), m.si_g.max())
    return m


# ===================================================================== drawing primitives
def silk(ax: plt.Axes, x: float, y: float, s: str, size: float = FS_SILK, ha: str = "center",
         va: str = "center", rot: float = 0.0, color: str = INK, bold: bool = False) -> None:
    """Draw condensed silkscreen text (Plex Sans KR scaled to 80% width) in inch coordinates.

    Args:
        ax: Sheet axes (data units are inches).
        x: Anchor x, inches.
        y: Anchor y, inches.
        s: Text.
        size: Font size, points.
        ha: left, center or right.
        va: bottom, center or top (relative to cap height).
        rot: Rotation, degrees.
        color: Fill colour.
        bold: Bold face.
    """
    _PATH_STRINGS.append(s)
    fp = FontProperties(family="IBM Plex Sans KR", weight="bold" if bold else "regular")
    tp = TextPath((0, 0), s, size=size, prop=fp)
    bb = tp.get_extents()
    cap = size * 0.72
    dx = {"left": 0.0, "center": bb.width / 2 + bb.x0, "right": bb.x1}[ha]
    dy = {"bottom": 0.0, "center": cap / 2, "top": cap}[va]
    tr = (Affine2D().translate(-dx, -dy).scale(CONDENSE / 72.0, 1 / 72.0).rotate_deg(rot)
          .translate(x, y) + ax.transData)
    ax.add_patch(PathPatch(tp, fc=color, ec="none", lw=0, transform=tr, zorder=6))


class View:
    """Affine map from board millimetres to sheet inches."""

    def __init__(self, ax: plt.Axes, s: float, ox: float, oy: float, x0: float = 0.0,
                 y0: float = 0.0) -> None:
        self.ax, self.s, self.ox, self.oy, self.x0, self.y0 = ax, s, ox, oy, x0, y0

    def p(self, x: float, y: float) -> tuple[float, float]:
        """Board mm to sheet inches."""
        return self.ox + (x - self.x0) * self.s, self.oy + (y - self.y0) * self.s

    def line(self, pts: list[tuple[float, float]], lw: float = HAIR, color: str = INK,
             ls: str | tuple = "-", z: float = 3, cap: str = "butt") -> None:
        """Polyline in mm."""
        q = [self.p(*a) for a in pts]
        self.ax.plot([a[0] for a in q], [a[1] for a in q], color=color, lw=lw, ls=ls, zorder=z,
                     solid_capstyle=cap)

    def rect(self, cx: float, cy: float, w: float, h: float, fc: str = "none", ec: str = INK,
             lw: float = HAIR, z: float = 3, ls: str = "-") -> None:
        """Centred rectangle in mm."""
        x, y = self.p(cx - w / 2, cy - h / 2)
        self.ax.add_patch(Rectangle((x, y), w * self.s, h * self.s, fc=fc, ec=ec, lw=lw, zorder=z,
                                    ls=ls))

    def circ(self, cx: float, cy: float, r: float, fc: str = "none", ec: str = INK,
             lw: float = HAIR, z: float = 3) -> None:
        """Circle in mm."""
        self.ax.add_patch(Circle(self.p(cx, cy), r * self.s, fc=fc, ec=ec, lw=lw, zorder=z))

    def pad(self, cx: float, cy: float, d: float, drill: float | None = None,
            square: bool = False, z: float = 4) -> None:
        """Filled pad (round, or square for pin 1) with a drill hole."""
        if square:
            self.rect(cx, cy, d, d, fc=PAD_C, ec=PAD_C, lw=0.2, z=z)
        else:
            self.circ(cx, cy, d / 2, fc=PAD_C, ec=PAD_C, lw=0.2, z=z)
        if drill:
            self.circ(cx, cy, drill / 2, fc="white", ec="none", lw=0, z=z + 0.1)


# ===================================================================== footprints
Pins = dict[str, tuple[float, float]]


def fp_to220(v: View, cx: float, cy: float) -> Pins:
    """TO-220-3 vertical: 10.0 x 4.5 body, tab strip, pads on 2.54 mm pitch (pin 1 square)."""
    v.rect(cx, cy, 10.0, 4.5)
    v.line([(cx - 5.0, cy + 0.9), (cx + 5.0, cy + 0.9)])  # tab edge
    py = cy - 0.9
    pins: Pins = {}
    for k, name in enumerate(("1", "2", "3")):
        px = cx + (k - 1) * 2.54
        v.pad(px, py, 1.9, 1.1, square=(k == 0))
        pins[name] = (px, py)
    return pins


def fp_terminal(v: View, cx: float, cy: float) -> Pins:
    """2-position terminal block, 5.08 mm pitch: 10.16 x 9.8 body, two wire entries, pin 1 square."""
    v.rect(cx, cy, 10.16, 9.8)
    for dx in (-2.54, 2.54):
        v.circ(cx + dx, cy + 2.2, 1.9)
        v.line([(cx + dx - 1.3, cy + 2.2), (cx + dx + 1.3, cy + 2.2)])
        v.rect(cx + dx, cy - 3.9, 3.6, 1.6)  # wire entry mouth
    pins: Pins = {}
    for k, name in enumerate(("1", "2")):
        px = cx + (-2.54 if k == 0 else 2.54)
        v.pad(px, cy - 1.0, 2.6, 1.4, square=(k == 0))
        pins[name] = (px, cy - 1.0)
    return pins


def fp_radial(v: View, cx: float, cy: float) -> Pins:
    """Radial electrolytic D16.0 mm, 7.5 mm pitch, polarity plus at pin 1."""
    v.circ(cx, cy, 8.0)
    pins: Pins = {}
    for name, px in (("1", cx - 3.75), ("2", cx + 3.75)):
        v.pad(px, cy, 2.4, 1.2, square=(name == "1"))
        pins[name] = (px, cy)
    v.line([(cx - 3.75 - 1.1, cy + 4.6), (cx - 3.75 + 1.1, cy + 4.6)])
    v.line([(cx - 3.75, cy + 3.5), (cx - 3.75, cy + 5.7)])
    return pins


def fp_axial(v: View, cx: float, cy: float) -> Pins:
    """Axial DIN0207: 6.3 x 2.5 body, 10.16 mm lead span."""
    v.rect(cx, cy, 6.3, 2.5)
    v.line([(cx - 5.08, cy), (cx - 3.15, cy)])
    v.line([(cx + 3.15, cy), (cx + 5.08, cy)])
    pins: Pins = {}
    for name, px in (("1", cx - 5.08), ("2", cx + 5.08)):
        v.pad(px, cy, 1.6, 0.8)
        pins[name] = (px, cy)
    return pins


def fp_disc(v: View, cx: float, cy: float) -> Pins:
    """Disc capacitor D5.0 x W2.5, 5.0 mm pitch."""
    v.rect(cx, cy, 5.0, 2.5)
    pins: Pins = {}
    for name, px in (("1", cx - 2.5), ("2", cx + 2.5)):
        v.pad(px, cy, 1.6, 0.8)
        pins[name] = (px, cy)
    return pins


def fp_fuse(v: View, cx: float, cy: float) -> Pins:
    """5 x 20 mm cartridge fuseholder: 26 x 10 body, cartridge outline, clip pads."""
    v.rect(cx, cy, 26.0, 10.0)
    v.rect(cx, cy, 20.0, 5.0)
    clip = 11.25  # drafting assumption: cartridge 20 mm plus clip seats
    pins: Pins = {}
    for name, px in (("1", cx - clip), ("2", cx + clip)):
        v.pad(px, cy, 3.0, 1.6, square=(name == "1"))
        pins[name] = (px, cy)
    return pins


def fp_dip(v: View, cx: float, cy: float) -> Pins:
    """DIP switch 2 position: 9.78 x 7.26 body, 7.62 mm row spacing, two sliders."""
    v.rect(cx, cy, 9.78, 7.26)
    for dy in (-1.27, 1.27):
        v.rect(cx, cy + dy, 2.4, 1.6)
    pins: Pins = {}
    for name, (dx, dy) in {"1": (-3.81, 1.27), "2": (-3.81, -1.27),
                           "3": (3.81, -1.27), "4": (3.81, 1.27)}.items():
        v.pad(cx + dx, cy + dy, 1.6, 0.8, square=(name == "1"))
        pins[name] = (cx + dx, cy + dy)
    return pins


def fp_header(v: View, cx: float, cy: float, n: int) -> Pins:
    """1 x n pin header, 2.54 mm pitch, drawn with the row along x as placement_gen.BODY sizes it."""
    v.rect(cx, cy, 2.54 * n, 2.54)
    pins: Pins = {}
    for k in range(n):
        px = cx + (k - (n - 1) / 2) * 2.54
        v.pad(px, cy, 1.7, 1.0, square=(k == 0))
        pins[str(k + 1)] = (px, cy)
    return pins


def fp_testpoint(v: View, cx: float, cy: float) -> Pins:
    """Test point pad D2.0 mm."""
    v.circ(cx, cy, 1.0, fc=PAD_C, ec=PAD_C, lw=0.2, z=4)
    return {"1": (cx, cy)}


def draw_footprint(v: View, fp: str, cx: float, cy: float) -> Pins:
    """Dispatch on the KiCad footprint name.

    Args:
        v: View.
        fp: Footprint name without library prefix.
        cx: Centre x, mm.
        cy: Centre y, mm.

    Returns:
        Pad positions by pin number, mm.

    Raises:
        KeyError: Unknown footprint.
    """
    if fp.startswith("TO-220"):
        return fp_to220(v, cx, cy)
    if fp.startswith("TerminalBlock"):
        return fp_terminal(v, cx, cy)
    if fp.startswith("CP_Radial"):
        return fp_radial(v, cx, cy)
    if fp.startswith("R_Axial"):
        return fp_axial(v, cx, cy)
    if fp.startswith("C_Disc"):
        return fp_disc(v, cx, cy)
    if fp.startswith("Fuseholder"):
        return fp_fuse(v, cx, cy)
    if fp.startswith("SW_DIP"):
        return fp_dip(v, cx, cy)
    if fp.startswith("PinHeader"):
        return fp_header(v, cx, cy, int(fp.split("1x")[1][:2]))
    if fp.startswith("TestPoint"):
        return fp_testpoint(v, cx, cy)
    if fp.startswith("Arduino"):
        v.rect(cx, cy, 101.6, 53.3, lw=0.5)
        return {}
    raise KeyError(fp)


# ===================================================================== dimension lines
def dim_line(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], off: float,
             text: str, size: float = 5.0, text_off: float = 0.0) -> None:
    """Dimension with extension lines, filled arrowheads and the value set in the line.

    Args:
        ax: Sheet axes (inches).
        p0: First feature point, inches.
        p1: Second feature point, inches.
        off: Signed offset of the dimension line from the feature, inches (left of p0->p1 is +).
        text: Value string.
        size: Text size, points.
        text_off: Shift of the text along the line, inches.
    """
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ln = math.hypot(dx, dy)
    ux, uy = dx / ln, dy / ln
    nx, ny = -uy, ux
    sg = 1.0 if off >= 0 else -1.0
    a = (p0[0] + nx * off, p0[1] + ny * off)
    b = (p1[0] + nx * off, p1[1] + ny * off)
    for p, e in ((p0, a), (p1, b)):
        s0 = (p[0] + nx * 0.025 * sg, p[1] + ny * 0.025 * sg)
        s1 = (e[0] + nx * 0.035 * sg, e[1] + ny * 0.035 * sg)
        ax.plot([s0[0], s1[0]], [s0[1], s1[1]], color=INK, lw=HAIR, zorder=5)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>,head_length=2.6,head_width=1.0",
                                 mutation_scale=1, color=INK, lw=HAIR, shrinkA=0, shrinkB=0,
                                 zorder=5))
    ang = math.degrees(math.atan2(dy, dx))
    if ang > 90 or ang <= -90:
        ang += 180
    mx = (a[0] + b[0]) / 2 + ux * text_off
    my = (a[1] + b[1]) / 2 + uy * text_off
    _PATH_STRINGS.append(text)
    t = ax.text(mx, my, text, fontsize=size, rotation=ang, ha="center", va="center", color=INK,
                zorder=7, rotation_mode="anchor",
                bbox=dict(fc="white", ec="none", pad=0.6))
    t.set_zorder(7)


# ===================================================================== panel (a)
def load_parts() -> list[tuple[str, float, float, str]]:
    """Read the placement CSV: (ref, x_mm, y_mm, footprint without library prefix)."""
    out: list[tuple[str, float, float, str]] = []
    with PLACEMENT_CSV.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(float(r["rotation_deg"])) % 180 != 0:
                raise ValueError(f"{r['ref']} rotated; drawing assumes 0 deg")
            out.append((r["ref"], float(r["x_mm"]), float(r["y_mm"]),
                        r["footprint"].split(":", 1)[1]))
    return out


def draw_sheet(ax: plt.Axes, parts: list[tuple[str, float, float, str]]) -> None:
    """Panel (a): the fab-style sheet."""
    ax.set_xlim(0, SHEET_W)
    ax.set_ylim(0, FIG_H_IN)
    ax.axis("off")
    # sheet frame
    ax.add_patch(Rectangle((0.04, 0.04), SHEET_W - 0.08, 4.22, fc="white", ec=INK, lw=0.6,
                           zorder=0))
    v = View(ax, S_MAIN, BOARD_OX, BOARD_OY)
    bx0, by0 = v.p(0, 0)
    bx1, by1 = v.p(BOARD_W, BOARD_H)
    ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc="white", ec=INK, lw=1.0,
                           zorder=1))
    # 3 mm placement keepout (placement_gen.EDGE_KEEPOUT_MM)
    kx0, ky0 = v.p(EDGE_KEEPOUT, EDGE_KEEPOUT)
    kx1, ky1 = v.p(BOARD_W - EDGE_KEEPOUT, BOARD_H - EDGE_KEEPOUT)
    ax.add_patch(Rectangle((kx0, ky0), kx1 - kx0, ky1 - ky0, fc="none", ec=GREY, lw=0.3,
                           ls=(0, (3, 2)), zorder=2))

    # thermocouple isolation halo (placement_gen.TC_ISOLATION_MM), clipped to the board
    tc = [(x, y, fp) for r, x, y, fp in parts if r.startswith("J_TC")]
    hx0 = min(x - 2.54 * int(fp.split("1x")[1][:2]) / 2 for x, y, fp in tc)
    hx1 = max(x + 2.54 * int(fp.split("1x")[1][:2]) / 2 for x, y, fp in tc)
    hy0 = min(y for x, y, fp in tc) - 1.27
    hy1 = max(y for x, y, fp in tc) + 1.27
    halo = Rectangle(v.p(hx0 - TC_ISOLATION, hy0 - TC_ISOLATION),
                     (hx1 - hx0 + 2 * TC_ISOLATION) * S_MAIN,
                     (hy1 - hy0 + 2 * TC_ISOLATION) * S_MAIN, fc="none", ec=DARK, lw=0.4,
                     ls=(0, (6, 2, 1, 2)), zorder=2)
    ax.add_patch(halo)
    halo.set_clip_path(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, transform=ax.transData))

    # footprints
    pins: dict[str, Pins] = {}
    for ref, x, y, fp in parts:
        pins[ref] = draw_footprint(v, fp, x, y)
    byref = {r: (x, y, fp) for r, x, y, fp in parts}

    # P28V airwires (netlist_gen: SW1.2, C_BULK.1, J_H1..14 pin 1)
    def air(a: tuple[float, float], b: tuple[float, float]) -> None:
        v.line([a, b], lw=0.45, color=INK, ls=(0, (2, 1.5)), z=2.5)

    air(pins["SW1"]["2"], pins["C_BULK"]["1"])
    row1 = [pins[f"J_H{i}"]["1"] for i in range(1, 8)]
    row2 = [pins[f"J_H{i}"]["1"] for i in range(8, 15)]
    air(pins["C_BULK"]["1"], row1[0])
    for a, b in zip(row1, row1[1:]):
        air(a, b)
    for a, b in zip(row2, row2[1:]):
        air(a, b)

    # silkscreen designators
    def sil(txt: str, x: float, y: float, **kw: object) -> None:
        sx, sy = v.p(x, y)
        silk(ax, sx, sy, txt, **kw)  # type: ignore[arg-type]

    for r in ("J_PWR", "F1", "SW1"):
        x, y, _ = byref[r]
        sil(r, x, y + 7.2)
    sil("C_BULK", 90.0, 14.0 + 10.2)
    for r, x, y, fp in parts:
        if r.startswith("J_TC"):
            sil(r, x, y + 3.6)
    for r in ("TP_3V3", "RSS", "J_LC", "J_PUMP"):
        x, y, _ = byref[r]
        sil(r, x, y + 3.6)
    ax_, ay_, _ = byref["A1"]
    sil("A1  Arduino Mega 2560", ax_ - 50.0, ay_ + 26.65 - 3.5, ha="left", size=4.6, bold=True)
    # channel numbers in "copper" (BENCH_CONTROL_BOARD.md layout constraint 5)
    for i in range(1, N_CH + 1):
        x, y, _ = byref[f"J_H{i}"]
        sil(str(i), x, 2.3 if i <= 7 else y + 8.4, size=5.0, bold=True)
    sil("Channel number = J_H·Q·CD·RG·RPD suffix", 168.0, 95.0, size=4.6)
    sil("P28V airwire", 104.0, 2.0, ha="right", size=4.2)

    # halo label and dimension
    sil("Thermocouple isolation 25 mm", 124.0, hy0 - TC_ISOLATION + 3.0, ha="left", size=4.6)

    # detail A marker on the board
    ax.add_patch(Rectangle(v.p(108.0, 2.5), 24.0 * S_MAIN, 44.5 * S_MAIN, fc="none", ec=INK,
                           lw=0.5, ls=(0, (5, 1.5, 1, 1.5)), zorder=5))
    sil("A", 110.5, 49.5, size=6.0, bold=True)

    # overall dimensions
    dim_line(ax, (bx0, by1), (bx1, by1), 0.13, "240", size=5.5)
    dim_line(ax, (bx0, by0), (bx0, by1), 0.14, "180", size=5.5)
    # channel column pitch (CSV: 16 mm)
    dim_line(ax, v.p(120.0, 45.0), v.p(136.0, 45.0), 0.0, "16", size=4.6)

    # detail A, 4x
    draw_detail(ax, parts)

    # notes (lower left)
    nx0, ny0 = 0.12, 0.93
    notes = [
        ("Notes", True),
        ("1. Dimensions in mm. Part positions are centre coordinates from the placement CSV.", False),
        ("2. Pads and outlines are KiCad footprint geometry, drawn to scale.", False),
        ("3. Only body-outline overlap checked. Pad clearance not yet checked.", False),
        ("4. Dotted = P28V net airwire (netlist). GND omitted.", False),
        ("5. Dashed = 3 mm edge placement keep-out.", False),
    ]
    for k, (t, b) in enumerate(notes):
        silk(ax, nx0, ny0 - 0.105 * k, t, size=FS_TB - 0.4, ha="left", bold=b)
    # scale bar 50 mm
    sb0 = (0.30, 0.17)
    sb1 = (0.30 + 50 * S_MAIN, 0.17)
    ax.plot([sb0[0], sb1[0]], [sb0[1], sb1[1]], color=INK, lw=1.4, solid_capstyle="butt",
            zorder=5)
    for k in range(6):
        xx = sb0[0] + k * 10 * S_MAIN
        ax.plot([xx, xx], [sb0[1] - 0.025, sb0[1] + 0.025], color=INK, lw=HAIR, zorder=5)
    silk(ax, sb0[0], sb0[1] + 0.085, "0", size=4.6)
    silk(ax, sb1[0], sb1[1] + 0.085, "50 mm", size=4.6)

    draw_title_block(ax, len(parts))


def draw_detail(ax: plt.Axes, parts: list[tuple[str, float, float, str]]) -> None:
    """Detail A: heater channel 1 at 4x with real pads, designators, pitches and airwires."""
    cx_mm = 120.0
    v = View(ax, S_DETAIL, 5.20, 1.30, x0=cx_mm, y0=3.0)
    ch1 = [(r, x, y, fp) for r, x, y, fp in parts if r in ("J_H1", "Q1", "CD1", "RG1", "RPD1")]
    pins: dict[str, Pins] = {}
    for r, x, y, fp in ch1:
        pins[r] = draw_footprint(v, fp, x, y)
    # designators to the left, as silkscreen does
    for r, x, y, fp in ch1:
        sx, sy = v.p(x - 8.0, y)
        silk(ax, sx, sy, r, size=5.6, ha="right")
    # airwires with net names (netlist_gen.build)
    def air(a: tuple[float, float], b: tuple[float, float], ls: str | tuple = (0, (2, 1.5))) -> None:
        v.line([a, b], lw=0.5, color=GREY, ls=ls, z=2.5)

    q, rg, rpd, cd, jh = (pins[k] for k in ("Q1", "RG1", "RPD1", "CD1", "J_H1"))
    air(q["1"], rg["2"])          # N_GATE1
    air(rg["2"], rpd["1"])
    air(q["2"], cd["1"])          # N_DRAIN1
    air(q["2"], jh["2"])
    air(q["3"], cd["2"])          # GND
    air(cd["2"], rpd["2"])
    # net labels at the right of the stack
    def net(txt: str, anchor: tuple[float, float], dx: float, dy: float) -> None:
        sx, sy = v.p(anchor[0] + dx, anchor[1] + dy)
        silk(ax, sx, sy, txt, size=4.6, ha="left", color=DARK)

    net("GND", q["3"], 2.2, -2.6)
    net("N_GATE1", rg["2"], 1.4, 1.9)
    net("N_DRAIN1", jh["2"], 2.0, -6.2)
    net("P28V", jh["1"], -2.6, -6.2)
    net("N_PWM1", rg["1"], -1.4, 1.9)
    sx, sy = v.p(*q["1"])
    silk(ax, sx - 0.07, sy + 0.08, "1", size=4.6)
    # pitches
    for a, b, t, off in (
        (jh["1"], jh["2"], "5.08", -0.50),
        (q["1"], q["2"], "2.54", -0.20),
        (rg["1"], rg["2"], "10.16", -0.13),
    ):
        dim_line(ax, v.p(*a), v.p(*b), off, t, size=4.6)
    # vertical chain of CSV y centres: 12, 7, 6, 6
    ys = [10.0, 22.0, 29.0, 35.0, 41.0]
    xr = cx_mm + 8.6
    for a, b in zip(ys, ys[1:]):
        dim_line(ax, v.p(xr, a), v.p(xr, b), -0.0 + 0.17, f"{b - a:g}", size=4.6)
    sx, sy = v.p(cx_mm - 11.0, 47.2)
    silk(ax, sx, sy, "Detail A  channel 1  (4x)", size=6.0, ha="left", bold=True)


def draw_title_block(ax: plt.Axes, n_parts: int) -> None:
    """Fab-drawing title block, lower right of the sheet."""
    x0, x1, y0 = 2.02, SHEET_W - 0.08, 0.08
    row_h, hdr_h, st_h = 0.165, 0.21, 0.21
    h = hdr_h + 3 * row_h + st_h
    ax.add_patch(Rectangle((x0, y0), x1 - x0, h, fc="white", ec=INK, lw=0.8, zorder=4))
    ytop = y0 + h
    # header row
    ax.plot([x0, x1], [ytop - hdr_h] * 2, color=INK, lw=0.5, zorder=5)
    silk(ax, x0 + 0.07, ytop - hdr_h / 2, "Bench control board  placement", size=8.0, ha="left", bold=True)
    silk(ax, x1 - 0.07, ytop - hdr_h / 2, "Top view · drawn to scale", size=5.6, ha="right")
    xm = (x0 + x1) / 2
    lab_w = 0.50
    rows = [
        (("Board", f"{BOARD_W:g} × {BOARD_H:g} mm"), ("Parts", f"{n_parts} (placement CSV)")),
        (("Heater", f"{N_CH} channels · 28 V · 47R"), ("Thermocouple", f"{N_TC_BAR + N_TC_COOL} inputs (14 + 2)")),
        (("Power", "28 V 10 A · fuse 12 A"), ("Copper", "outer 2 oz · layer count TBD")),
    ]
    for k, (l, r) in enumerate(rows):
        yc = ytop - hdr_h - row_h * (k + 0.5)
        ax.plot([x0, x1], [ytop - hdr_h - row_h * (k + 1)] * 2, color=MID, lw=0.4, zorder=5)
        for xs, (lab, val) in ((x0, l), (xm, r)):
            silk(ax, xs + 0.06, yc, lab, size=FS_TB, ha="left", color=GREY)
            silk(ax, xs + lab_w, yc, val, size=FS_TB, ha="left")
    ax.plot([xm, xm], [ytop - hdr_h, y0 + st_h], color=MID, lw=0.4, zorder=5)
    ax.plot([x0, x1], [y0 + st_h] * 2, color=INK, lw=0.5, zorder=5)
    silk(ax, x0 + 0.07, y0 + st_h / 2, "Placement draft · before design rule check · not fabricated", size=7.4, ha="left",
         bold=True)


# ===================================================================== panels (b)-(d)
def style_axes(ax: plt.Axes) -> None:
    """Journal axes."""
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
    ax.tick_params(colors=INK, labelsize=FS_TICK, length=3.0, width=LW, pad=2)
    ax.set_facecolor("white")


def draw_profile(ax: plt.Axes, m: Model) -> None:
    """Panel (b): q(x) closed form with the 14-block discrete optimum."""
    style_axes(ax)
    x = np.linspace(0.0, m.edge_mm, 400)
    q = m.q_in * np.exp(-x / m.lam_mm)
    n = len(m.step_flux)
    edges = np.linspace(0.0, m.edge_mm, n + 1)
    ax.plot([0, m.edge_mm], [m.q_uniform] * 2, color=GREY, lw=LW, ls=(0, (4, 2)))
    xs = np.repeat(edges, 2)[1:-1]
    ys = np.repeat(m.step_flux, 2)
    ax.plot(xs, ys, color=INK, lw=0.6, drawstyle="default")
    ax.plot(x, q, color=ACCENT, lw=LW * 1.5)
    ax.set_xlim(0, m.edge_mm + 6)
    ax.set_ylim(0, 66)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("Position along coolant channel (mm)", fontsize=FS, color=INK, labelpad=2)
    ax.set_ylabel("Allowable power\ndensity (W/cm²)", fontsize=FS, color=INK, labelpad=2)
    ax.text(4, m.q_in + 2.0, f"{m.q_in:.1f}", ha="left", va="bottom", fontsize=FS, color=ACCENT)
    ax.text(m.edge_mm, m.q_out - 2.8, f"{m.q_out:.1f}", ha="right", va="top", fontsize=FS,
            color=ACCENT)
    ax.text(m.edge_mm + 4, m.q_uniform + 1.6, f"Uniform {m.q_uniform:.1f}", ha="right", va="bottom",
            fontsize=FS, color=GREY)
    ax.text(100, 53.5, "Continuously graded", ha="left", va="bottom", fontsize=FS, color=ACCENT,
            fontweight="bold")
    ax.text(150, 22.5, "14 zones", ha="center", va="top", fontsize=FS, color=INK)
    ax.plot([0, m.heal_mm], [6, 6], color=INK, lw=3.0, solid_capstyle="butt")
    ax.text(m.heal_mm + 6, 6, f"Healing length {m.heal_mm:.2f} mm", ha="left", va="center",
            fontsize=FS, color=INK)


def draw_totals(ax: plt.Axes, m: Model) -> None:
    """Panel (c): total power, three allocations."""
    style_axes(ax)
    vals = [m.p_uniform_kw, m.p_disc_kw, m.p_opt_kw]
    ax.bar([0], [vals[0]], color=GREY, width=0.62, lw=0)
    ax.bar([1], [vals[1]], facecolor="white", edgecolor=ACCENT, hatch="/////", width=0.62, lw=0.8)
    ax.bar([2], [vals[2]], color=ACCENT, width=0.62, lw=0)
    ax.set_xticks([0, 1, 2], ["Uniform", "14 zones", "Graded"], fontsize=FS_TICK)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 31)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_ylabel("Total power (kW)", fontsize=FS, color=INK, labelpad=2)
    gains = [None, m.gain_disc_pct, m.gain_pct]
    for xv, v, g in zip((0, 1, 2), vals, gains):
        ax.text(xv, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=FS, color=INK,
                fontweight="bold")
        if g is not None:
            ax.text(xv, v + 4.6, f"+{g:.1f}%", ha="center", va="bottom", fontsize=FS - 1.2,
                    color=ACCENT, fontweight="bold")


def draw_temperature(ax: plt.Axes, m: Model) -> None:
    """Panel (d): logic-plane and coolant temperature along the flow, 2-D conjugate solve."""
    style_axes(ax)
    ax.axhline(m.limit_c, color=INK, lw=0.5, ls=(0, (1, 1.5)))
    ax.plot(m.x_mm, m.cool_u, color=GREY, lw=LW, ls=(0, (4, 2)))
    ax.plot(m.x_mm, m.si_u, color=GREY, lw=LW * 1.4)
    ax.plot(m.x_mm, m.cool_g, color=ACCENT, lw=LW, ls=(0, (4, 2)))
    ax.plot(m.x_mm, m.si_g, color=ACCENT, lw=LW * 1.5)
    ax.set_xlim(0, m.edge_mm + 4)
    ax.set_ylim(30, 122)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_yticks([40, 60, 80, 100])
    ax.set_xlabel("Position along coolant channel (mm)", fontsize=FS, color=INK, labelpad=2)
    ax.set_ylabel("Temperature (°C)", fontsize=FS, color=INK, labelpad=2)
    ax.text(m.edge_mm + 2, m.limit_c + 2.5, f"Limit {m.limit_c:.0f} °C", ha="right", va="bottom",
            fontsize=FS, color=INK)
    ax.text(3, m.si_u[0] - 3.0, f"Logic layer uniform ({m.si_u[0]:.0f} → {m.si_u[-1]:.0f})", ha="left",
            va="top", fontsize=FS, color=GREY)
    ax.text(3, m.limit_c + 3.0, "Logic layer graded (pinned at limit)", ha="left", va="bottom", fontsize=FS,
            color=ACCENT, fontweight="bold")
    ax.text(60, m.inlet_c - 2.0, f"Coolant inlet {m.inlet_c:.0f}", ha="left", va="top", fontsize=FS,
            color=GREY)
    ax.text(m.edge_mm + 2, 50.0, f"Coolant outlet  uniform {m.cool_u[-1]:.1f}  /  graded "
            f"{m.cool_g[-1]:.1f}", ha="right", va="top", fontsize=FS, color=DARK)


def main() -> None:
    """Compute, draw, verify glyphs, write the PNG."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    setup_fonts()
    m = compute_model()
    parts = load_parts()
    log.info("placement parts %d", len(parts))

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    axs = fig.add_axes((0, 0, SHEET_W / FIG_W_IN, 1))
    draw_sheet(axs, parts)

    def box(l: float, b: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes((l / FIG_W_IN, b / FIG_H_IN, w / FIG_W_IN, h / FIG_H_IN))

    axb = box(7.05, 3.22, 1.95, 0.98)
    axc = box(9.62, 3.22, 1.13, 0.98)
    axd = box(7.05, 0.98, 3.67, 1.18)
    draw_profile(axb, m)
    draw_totals(axc, m)
    draw_temperature(axd, m)

    # panel letters and titles
    def head(x_in: float, y_in: float, letter: str, title: str) -> None:
        fig.text(x_in / FIG_W_IN, y_in / FIG_H_IN, letter, fontsize=FS_LETTER,
                 fontweight="bold", color=INK, ha="left", va="center")
        fig.text((x_in + 0.24) / FIG_W_IN, y_in / FIG_H_IN, title, fontsize=FS_TITLE,
                 fontweight="bold", color=INK, ha="left", va="center")

    head(0.06, 4.43, "a", "Bench control board top view · part placement")
    head(6.50, 4.43, "b", "Streamwise allowable power density")
    head(9.30, 4.43, "c", "Total power")
    head(6.50, 2.40, "d", "Streamwise temperature (two-dimensional coupled solution)")
    fig.text(6.50 / FIG_W_IN, 0.42 / FIG_H_IN,
             "b, c, d: model calculation, not a measurement. Inlet 40 °C, flow 10 L/min, limit 105 °C,\n"
             "wafer 215 mm single-row coolant channel. 14 zones = exact solution for uniform power density per zone.",
             fontsize=FS - 1.0, color=GREY, ha="left", va="center", linespacing=1.35)
    fig.text(6.50 / FIG_W_IN, 0.14 / FIG_H_IN,
             "a: this board has not been built. Placement draft, before design rule check.",
             fontsize=FS - 1.0, color=GREY, ha="left", va="center")

    log.info("every one of %d drawn characters is in both OTFs", verify_glyphs(fig))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI, facecolor="white")
    plt.close(fig)
    from PIL import Image
    with Image.open(OUT) as im:
        log.info("wrote %s  %d x %d px  aspect %.3f", OUT, im.width, im.height,
                 im.width / im.height)


if __name__ == "__main__":
    main()
