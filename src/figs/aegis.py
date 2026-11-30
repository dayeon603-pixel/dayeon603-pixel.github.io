"""Aegis wafer figure, sixth version: tone pass on fig5 (one neutral provenance label, no
disclaimers; no number or dimension changed), plan strip in the accent ramp, layer labels moved
off the leader lines, lighter title block.

Fifth version: panel (a) redrawn to drafting convention.

Same content, same numbers as aegis_sections.py (which this imports for the repo-constant gate,
the text engine and the model; nothing is copied). What changes is how it is drawn:
  - stepped line weights (draft_kit.W013 ... W100), outline about twice the thin lines;
  - hatched sections, one hatch per material, a materials legend keyed to numbered balloons;
  - cutting planes A-A (along a channel centre line) and B-B drawn on the plan view;
  - dimensions with one filled arrowhead, extension gaps and overshoot, text above the line,
    smallest dimension nearest the part, parallel dimensions evenly spaced outside the view;
  - centre lines on the channels of section B-B, title block with scale, unit note, status and a
    third-angle projection symbol.
Panels (b)-(d) are the unchanged aegis_base plots, with line weights and ticks restyled
to the same weight set after they are drawn. These are drafting conventions applied as good
practice, not a claim of conformity to any standard.
Deterministic: no randomness, no clock.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_kit as dk  # noqa: E402
import aegis_base as f3  # noqa: E402
import aegis_sections as f4  # noqa: E402
from matplotlib.patches import Rectangle as _R  # noqa: E402,F401

log = logging.getLogger("aegis")

INK, DARK, GREY, MID, ACCENT = f3.INK, f3.DARK, f3.GREY, f3.MID, f3.ACCENT
UM: Final = f4.UM
MIN_PT: Final = 5.8   # smallest label size (fig4 used 5.4)
S_PLAN, S_SEC, S_XS = f4.S_PLAN, f4.S_SEC, f4.S_XS
T_SUB_UM, T_DIE_UM, T_TIM_UM = f4.T_SUB_UM, f4.T_DIE_UM, f4.T_TIM_UM
CH_W_UM, CH_H_UM, PITCH_UM, N_DRAM = f4.CH_W_UM, f4.CH_H_UM, f4.PITCH_UM, f4.N_DRAM
SHEET_W, FIG_W_IN, FIG_H_IN, DPI = f3.SHEET_W, f3.FIG_W_IN, f3.FIG_H_IN, f3.DPI

# ---- hatches, one per material; angle and spacing identical in every view ----
HATCH: Final = {
    "sub": (45.0, 0.050),    # silicon substrate
    "dram": (135.0, 0.028),  # DRAM dies
    "tim": (45.0, 0.034),    # thermal interface material
    "wall": (135.0, 0.045),  # microchannel wall, material not given in the repo
}
BALLOON_R: Final = 0.08     # about twice the text height, same for every balloon on the sheet
BALLOON_PT: Final = 6.0
RAMP_LO: Final = (0.93, 0.925, 0.955)  # lightest block, tint of the accent
RAMP_HI: Final = (0.45, 0.44, 0.62)    # largest allowed density, accent family


def make_text(ax: plt.Axes) -> dk.TextFn:
    """Text callback for draft_kit, drawn with the figure's condensed text engine."""

    def fn(x: float, y: float, s: str, size: float = MIN_PT, ha: str = "left",
           va: str = "center", color: str = INK, bold: bool = False, rot: float = 0.0,
           bg: bool = False) -> None:
        f4.txt(ax, x, y, s, size=size, ha=ha, va="bottom" if va == "baseline" else va,
               color=color, bold=bold, rot=rot, bg=bg and rot == 0.0)

    return fn


def scale_bar(ax: plt.Axes, txf: dk.TextFn, x: float, y: float, length_mm: float, s: float,
              n_ticks: int, label: str) -> None:
    """Scale bar of length_mm at scale s (in/mm)."""
    dk.line(ax, [(x, y), (x + length_mm * s, y)], lw=dk.W100, z=5)
    for k in range(n_ticks + 1):
        xx = x + k * length_mm * s / n_ticks
        dk.line(ax, [(xx, y - 0.03), (xx, y + 0.03)], lw=dk.W018, z=5)
    txf(x, y + 0.075, "0", size=MIN_PT, ha="center", va="center")
    txf(x + length_mm * s, y + 0.075, label, size=MIN_PT, ha="center", va="center")


def zig_h(ax: plt.Axes, x0: float, x1: float, y: float, amp: float = 0.012, step: float = 0.07
          ) -> None:
    """Thin zig-zag break line along x."""
    n = max(2, int(round((x1 - x0) / step)))
    xs = np.linspace(x0, x1, n + 1)
    dk.line(ax, [(float(x), y + (amp if k % 2 else -amp)) for k, x in enumerate(xs)],
            lw=dk.W025, z=4)


def zig_v(ax: plt.Axes, x: float, y0: float, y1: float, amp: float = 0.025, n: int = 10) -> None:
    """Thin zig-zag break line along y."""
    ys = np.linspace(y0, y1, n + 1)
    dk.line(ax, [(x + (amp if k % 2 else -amp), float(y)) for k, y in enumerate(ys)],
            lw=dk.W025, z=4.5)


# ===================================================================== plan view
def draw_plan(ax: plt.Axes, tx: dk.TextFn, m: f3.Model, dims: dict[str, float]) -> dict[str, float]:
    """Plan view with the allocation shading, cutting planes A-A and B-B, dimensions.

    Returns:
        Layout values other parts of the sheet need (strip bottom y).
    """
    x0, ytop = 0.50, 3.74
    hh = f4.W_SHOW_MM * S_PLAN
    y0 = ytop - hh
    x1 = x0 + m.edge_mm * S_PLAN
    blk = dims["block_mm"]
    n = len(m.step_flux)
    lo, hi = float(m.step_flux.min()), float(m.step_flux.max())
    for k in range(n):
        t = (float(m.step_flux[k]) - lo) / (hi - lo)  # 1 = largest allowed density
        fc = tuple(RAMP_LO[i] + (RAMP_HI[i] - RAMP_LO[i]) * t for i in range(3))
        ax.add_patch(Rectangle((x0 + k * blk * S_PLAN, y0), blk * S_PLAN, hh,
                               fc=fc, ec="none", zorder=2))
        if 0 < k < n:
            dk.line(ax, [(x0 + k * blk * S_PLAN, y0), (x0 + k * blk * S_PLAN, ytop)],
                    lw=dk.W035, color="white", z=3)
        tx(x0 + (k + 0.5) * blk * S_PLAN, y0 + hh - 0.075, str(k + 1), size=MIN_PT, ha="center",
           bold=True, color="white" if t > 0.55 else INK)
    # outline: heavy sides, thin break lines top and bottom (the die is 215 mm wide, 30 mm drawn)
    dk.line(ax, [(x0, y0), (x0, ytop)], lw=dk.W050, z=4)
    dk.line(ax, [(x1, y0), (x1, ytop)], lw=dk.W050, z=4)
    zig_h(ax, x0, x1, ytop)
    zig_h(ax, x0, x1, y0)
    # schematic channels (the real pitch is 0.6 mm, 358 of them); the second is cut by A-A
    levels = [y0 + hh * (k + 0.8) / 5.6 - 0.02 for k in range(4)]
    y_cut = levels[1]
    for k in (0, 2, 3):
        dk.line(ax, [(x0 + 0.08, levels[k]), (x1 - 0.08 - dk.ARROW_LEN_IN, levels[k])],
                lw=dk.W018, color=DARK, z=4)
        dk.arrowhead(ax, (x1 - 0.08, levels[k]), (1.0, 0.0), DARK, z=4)
    # inlet and outlet
    ym = y0 + hh / 2
    dk.line(ax, [(0.10, ym), (x0 - dk.ARROW_LEN_IN, ym)], lw=dk.W035, z=4)
    dk.arrowhead(ax, (x0, ym), (1.0, 0.0), z=4)
    tx(0.10, ym + 0.17, "Inlet", bold=True)
    tx(0.10, ym + 0.085, f"{m.inlet_c:.0f} °C")
    tx(0.10, ym - 0.085, f"{m.flow_l_min:.0f} L/min")
    dk.line(ax, [(x1, ym), (x1 + 0.27 - dk.ARROW_LEN_IN, ym)], lw=dk.W035, z=4)
    dk.arrowhead(ax, (x1 + 0.27, ym), (1.0, 0.0), z=4)
    tx(x1 + 0.03, ym + 0.09, "Outlet", bold=True)
    # cutting planes: A-A along a channel centre line, B-B across the channels
    dk.cutting_plane(ax, tx, (x0 - 0.14, y_cut), (x1 + 0.12, y_cut), (0.0, -1.0), "A", size=6.5)
    xb = x0 + 107.5 * S_PLAN
    dk.cutting_plane(ax, tx, (xb, y0 - 0.12), (xb, ytop + 0.12), (1.0, 0.0), "B", size=6.5)
    # dimension above: the span, outside the view, clear of the cutting-plane letters
    dk.dim_h(ax, tx, x0, x1, ytop + 0.27, ytop, f"{m.edge_mm:.0f} mm  single coolant channel (streamwise)",
             size=6.0)
    tx(0.12, 4.17, "Plan · where the 14-zone allocation sits", size=7.4, bold=True)
    tx(6.22, 4.17, "Width is also 215 mm, only 30 mm drawn", size=MIN_PT, ha="right", color=GREY)
    # below: healing length (smallest, nearest) then block width, parallel lines
    yh, yw = y0 - 0.20, y0 - 0.38
    h_end = x0 + m.heal_mm * S_PLAN
    dk.dim_h(ax, tx, x0, h_end, yh, y0, "", size=MIN_PT, color=ACCENT)
    tx(h_end + 1.5 * dk.ARROW_LEN_IN + 0.07, yh,
       f"Healing length {m.heal_mm:.2f} mm, {m.heal_mm / blk:.2f}× the zone width", color=ACCENT,
       bold=True, bg=True)
    dk.dim_h(ax, tx, x0, x0 + blk * S_PLAN, yw, y0, f"{blk:.2f}", size=MIN_PT)
    for j in range(7):
        gt = 1.0 - j / 6.0
        ax.add_patch(Rectangle((3.55 + j * 0.06, yh - 0.04), 0.06, 0.08, ec="none", zorder=3,
                               fc=tuple(RAMP_LO[i] + (RAMP_HI[i] - RAMP_LO[i]) * gt
                                        for i in range(3))))
    tx(3.55 + 7 * 0.06 + 0.07, yh, "Zone 1 = highest allowable density, 14 = lowest (steps in b)", color=DARK)
    scale_bar(ax, tx, 4.30, y0 - 0.38, 50.0, S_PLAN, 5, "50 mm")
    return {"y0": y0}


# ===================================================================== section A-A
def draw_section(ax: plt.Axes, tx: dk.TextFn, m: f3.Model) -> None:
    """Section A-A: real layer thicknesses at 0.5 in/mm, hatched per material, inlet end."""
    xs0, yb = 1.20, 1.32
    length = f4.SEC_LEN_MM * S_SEC
    u = S_SEC / 1000.0  # inches per um
    y_sub = yb + T_SUB_UM * u
    y_dram = y_sub + N_DRAM * T_DIE_UM * u
    y_tim = y_dram + T_TIM_UM * u
    y_ch = y_tim + CH_H_UM * u
    xr = xs0 + length
    dk.hatch_region(ax, dk.rect_pts(xs0, yb, length, y_sub - yb), angle_deg=HATCH["sub"][0],
                    spacing_in=HATCH["sub"][1])
    dk.hatch_region(ax, dk.rect_pts(xs0, y_sub, length, y_dram - y_sub),
                    angle_deg=HATCH["dram"][0], spacing_in=HATCH["dram"][1])
    dk.hatch_region(ax, dk.rect_pts(xs0, y_dram, length, y_tim - y_dram),
                    angle_deg=HATCH["tim"][0], spacing_in=HATCH["tim"][1])
    for k in range(1, N_DRAM):  # die boundaries
        yy = y_sub + k * T_DIE_UM * u
        dk.line(ax, [(xs0, yy), (xr, yy)], lw=dk.W018, z=3)
    dk.line(ax, [(xs0, y_dram), (xr, y_dram)], lw=dk.W035, z=3.2)
    dk.line(ax, [(xs0, y_tim), (xr, y_tim)], lw=dk.W035, z=3.2)
    # outline: left edge and bottom heavy, channel top is not defined (cover thickness not given)
    dk.line(ax, [(xs0, yb), (xs0, y_ch)], lw=dk.W050, z=4)
    dk.line(ax, [(xs0, yb), (xr, yb)], lw=dk.W050, z=4)
    dk.line(ax, [(xs0, y_ch), (xr, y_ch)], lw=dk.W025, z=4, ls=dk.HIDDEN)
    zig_v(ax, xr, yb, y_ch)
    # logic plane (heat source plane): heavy line, thickness not given in the repo
    dk.line(ax, [(xs0 - 0.04, y_sub), (xr + 0.04, y_sub)], lw=dk.W070, z=5)
    # labels, with white pads that interrupt the hatching
    tx(xs0 + 0.08, (yb + y_sub) / 2 - 0.06, "Substrate (silicon wafer, lateral spreading layer)", size=6.0, bg=True)
    tx(xs0 + 0.08, y_sub + N_DRAM * T_DIE_UM * u / 2,
       f"{N_DRAM} DRAM dies, {T_DIE_UM:g} {UM} each · {N_DRAM} bonds, thickness not specified", size=6.0,
       bg=True)
    tx(xs0 + 0.08, (y_dram + y_tim) / 2, "TIM", size=5.8, bg=True)
    ymid = (y_tim + y_ch) / 2
    tx(xs0 + 0.08, ymid, "Coolant channel (same channel as section B-B) · cavity", size=6.0)
    dk.line(ax, [(xs0 + 1.95, ymid), (xs0 + 2.55 - dk.ARROW_LEN_IN, ymid)], lw=dk.W035, z=4)
    dk.arrowhead(ax, (xs0 + 2.55, ymid), (1.0, 0.0), z=4)
    lg = f"Logic layer heat-generating face · limit {m.limit_c:.0f} °C"
    LX = xs0 + 1.00
    tx(LX, y_sub - 0.115, lg, size=6.4, bold=True, bg=True)
    tx(LX + f4.text_w(lg, 6.2, True) + 0.10, y_sub - 0.115, "(thickness not specified)", size=MIN_PT,
       color=GREY, bg=True)
    tx(xs0 + 0.0, y_ch + 0.115, f"Coolant inlet {m.inlet_c:.0f} °C, total {m.flow_l_min:.0f} L/min",
       size=6.0)
    # title with scale beside it
    tx(0.14, y_ch + 0.245, "Section A-A", size=7.4, bold=True)
    tx(0.14 + f4.text_w("Section A-A", 7.4, True) + 0.12, y_ch + 0.245, "Scale 0.5 in/mm", size=6.0)
    tx(0.14 + f4.text_w("Section A-A", 7.4, True) + 0.12 + f4.text_w("Scale 0.5 in/mm", 6.0) + 0.14,
       y_ch + 0.245, "Longitudinal section · channel centerline, inlet side 6.4 mm", size=6.0)
    # vertical dimensions, parallel, smallest nearest the part, evenly spaced
    for k, (lo, hi, val) in enumerate((
            (y_dram, y_tim, T_TIM_UM), (y_sub, y_dram, N_DRAM * T_DIE_UM),
            (y_tim, y_ch, CH_H_UM), (yb, y_sub, T_SUB_UM))):
        dk.dim_v(ax, tx, lo, hi, xs0 - 0.19 * (k + 1), xs0, f"{val:g}", size=MIN_PT)
    # healing length against the stack, accent (computed result)
    yh = yb - 0.17
    dk.dim_h(ax, tx, xs0, xs0 + m.heal_mm * S_SEC, yh, yb,
             f"Healing length {m.heal_mm:.2f} mm", size=6.0, color=ACCENT, bold=True)
    scale_bar(ax, tx, 3.55, yh, 2.0, S_SEC, 2, "2 mm")
    # balloons keyed to the materials legend
    x_b = xr + 0.20
    xd = xr - 0.28
    targets = [
        (1, (xd, yb + 0.20), 1.42, "dot"),
        (2, (xd, y_sub), 1.66, "arrow"),
        (3, (xd, (y_sub + y_dram) / 2 + 0.0), 1.87, "dot"),
        (4, (xd, (y_dram + y_tim) / 2), 2.08, "dot"),
        (5, (xd, ymid), 2.29, "dot"),
    ]
    for n, tgt, yy, kind in targets:
        dk.balloon(ax, (x_b, yy), tgt, n, BALLOON_R, BALLOON_PT, end=kind)


# ===================================================================== section B-B
def draw_cross(ax: plt.Axes, tx: dk.TextFn, dims: dict[str, float]) -> None:
    """Section B-B at 1 in/mm: two channels, 300 x 450 um on a 600 um pitch, centre lines."""
    xb, yb = 4.84, 1.60
    u = S_XS / 1000.0
    h = CH_H_UM * u
    top = yb + h
    pts = [0.0, 0.15, 0.45, 0.75, 1.05, 1.20]  # mm: half wall, ch, wall, ch, half wall
    for a, b in ((pts[0], pts[1]), (pts[2], pts[3]), (pts[4], pts[5])):
        dk.hatch_region(ax, dk.rect_pts(xb + a * S_XS, yb, (b - a) * S_XS, h),
                        angle_deg=HATCH["wall"][0], spacing_in=HATCH["wall"][1])
    for x in pts[1:5]:  # cut faces of the walls, visible outline
        dk.line(ax, [(xb + x * S_XS, yb), (xb + x * S_XS, top)], lw=dk.W050, z=4)
    for yy in (yb, top):  # bottom and cover are not defined in the repo
        dk.line(ax, [(xb, yy), (xb + 1.2 * S_XS, yy)], lw=dk.W025, z=3.5, ls=dk.HIDDEN)
    # centre lines: wall centre planes at both ends, each channel both ways
    over = 0.07
    for x in (0.0, 1.20):
        dk.chain(ax, (xb + x * S_XS, yb - over), (xb + x * S_XS, top + over), z=4.5)
    for x in (0.30, 0.90):
        dk.chain(ax, (xb + x * S_XS, yb - over), (xb + x * S_XS, top + over), z=4.5)
    dk.chain(ax, (xb - over, yb + h / 2), (xb + 1.2 * S_XS + over, yb + h / 2), z=4.5)
    tx(xb + 0.30 * S_XS, yb + h / 2 + 0.10, "channel", size=6.0, ha="center", bg=True)
    tx(xb + 0.90 * S_XS, yb + h / 2 + 0.10, "channel", size=6.0, ha="center", bg=True)
    # dimensions: smallest nearest, outside the view
    dk.dim_h(ax, tx, xb + 0.15, xb + 0.45, top + 0.12, top, f"{CH_W_UM:g}", size=MIN_PT)
    dk.dim_h(ax, tx, xb + 0.45, xb + 0.75, top + 0.12, top, f"Wall {CH_W_UM:g}", size=MIN_PT)
    dk.dim_h(ax, tx, xb + 0.15, xb + 0.75, top + 0.30, top + 0.12, f"Pitch {PITCH_UM:g}",
             size=MIN_PT)
    dk.dim_v(ax, tx, yb, top, xb + 1.20 + 0.20, xb + 1.20, f"{CH_H_UM:g}", size=MIN_PT)
    tx(xb - 0.02, top + 0.44, "Section B-B", size=7.4, bold=True)
    tx(xb - 0.02 + f4.text_w("Section B-B", 7.4, True) + 0.12, top + 0.44, "Scale 1 in/mm", size=6.0)
    dk.balloon(ax, (xb + 0.60, yb - 0.17), (xb + 0.60, yb + 0.10), 6, BALLOON_R, BALLOON_PT,
               end="dot")
    tx(xb - 0.02, yb - 0.30, f"Hydraulic diameter {dims['d_h_um']:.0f} {UM} (computed)", color=DARK)
    tx(xb - 0.02, yb - 0.39, f"{dims['channels']:.0f} parallel coolant channels (215 mm / pitch)", color=DARK)
    tx(xb - 0.02, yb - 0.465, "Wall = channel width (assumed),", color=GREY)
    tx(xb - 0.02, yb - 0.54, "floor and cover thickness not specified", color=GREY)
    scale_bar(ax, tx, xb + 0.62, yb - 0.68, 0.5, S_XS, 1, "0.5 mm")


# ===================================================================== legend and title block
def draw_legend(ax: plt.Axes, tx: dk.TextFn) -> None:
    """Materials legend: numbered rows keyed to the balloons, swatch hatched as in the views."""
    rows_y = (0.985, 0.885)
    cols_x = (0.60, 1.75, 3.78)
    tx(0.12, rows_y[0], "Materials", size=5.8, bold=True)
    entries = [
        ("1", "sub", "Silicon substrate"), ("2", None, "Logic layer (thickness not specified, heavy line)"),
        ("3", "dram", "DRAM die"), ("4", "tim", "TIM"),
        ("5", "void", "Coolant channel (cavity, no hatching)"), ("6", "wall", "Coolant channel wall (material not specified)"),
    ]
    sw_w, sw_h = 0.30, 0.09
    for i, (num, key, name) in enumerate(entries):
        col, row = i % 3, i // 3
        x, y = cols_x[col], rows_y[row]
        ax.text(x, y, num, fontsize=BALLOON_PT, family="Menlo", ha="right", va="center_baseline",
                color=INK, zorder=7)
        sx = x + 0.07
        if key in HATCH:
            ang, sp = HATCH[key]
            dk.hatch_region(ax, dk.rect_pts(sx, y - sw_h / 2, sw_w, sw_h), angle_deg=ang,
                            spacing_in=sp)
            ax.add_patch(Rectangle((sx, y - sw_h / 2), sw_w, sw_h, fc="none", ec=INK,
                                   lw=dk.W035, zorder=4))
        elif key == "void":
            ax.add_patch(Rectangle((sx, y - sw_h / 2), sw_w, sw_h, fc="white", ec=INK,
                                   lw=dk.W025, zorder=4, ls=dk.HIDDEN))
        else:
            dk.line(ax, [(sx, y), (sx + sw_w, y)], lw=dk.W070, z=5)
        tx(sx + sw_w + 0.06, y, name, size=5.2 if key == "wall" else MIN_PT)


def draw_title_block(ax: plt.Axes, tx: dk.TextFn, m: f3.Model, dims: dict[str, float]) -> None:
    """Title block, bottom right: title, scales, unit note, status, projection symbol."""
    x0, x1, y0 = 0.10, SHEET_W - 0.08, 0.08
    hdr, row, st = 0.16, 0.12, 0.18
    h = hdr + 3 * row + st
    ytop = y0 + h
    ax.add_patch(Rectangle((x0, y0), x1 - x0, h, fc="white", ec=INK, lw=dk.W050, zorder=4))
    dk.line(ax, [(x0, ytop - hdr), (x1, ytop - hdr)], lw=dk.W025, z=5)
    tx(x0 + 0.07, ytop - hdr / 2, "Wafer thermal design model drawing", size=7.4, bold=True)
    tx(x1 - 0.07, ytop - hdr / 2,
       f"Scale plan {S_PLAN:g} · A-A {S_SEC:g} · B-B {S_XS:g} in/mm  |  dimensions in mm (A-A, B-B in {UM})",
       size=6.0, ha="right")
    xm = (x0 + x1) / 2
    lab = 0.48
    lab_r = 0.74  # right column label is wider in English
    rows = [
        (("Wafer", f"{m.edge_mm:.0f} mm square equivalent, 46 225 mm²"),
         ("Coolant channel", f"{CH_W_UM:g} × {CH_H_UM:g} {UM} · pitch {PITCH_UM:g} · 215 mm single row")),
        (("Stack", f"substrate {T_SUB_UM:g} · logic layer · DRAM {T_DIE_UM:g} × {N_DRAM} · TIM {T_TIM_UM:g} {UM}"),
         ("Allocation", f"{len(m.step_flux)} zones · zone width {dims['block_mm']:.2f} mm · uniform within zone")),
        (("Conditions", f"inlet {m.inlet_c:.0f} °C · {m.flow_l_min:.0f} L/min · limit {m.limit_c:.0f} °C"),
         ("Not specified", "logic layer, bond, cold plate thickness, manifold: no value in the repository")),
    ]
    for k, (l, r) in enumerate(rows):
        yc = ytop - hdr - row * (k + 0.5)
        dk.line(ax, [(x0, ytop - hdr - row * (k + 1)), (x1, ytop - hdr - row * (k + 1))],
                lw=dk.W018, color=MID, z=5)
        for xs, lw_, (lb, val) in ((x0, lab, l), (xm, lab_r, r)):
            tx(xs + 0.06, yc, lb, size=MIN_PT + 0.0, color=GREY)
            tx(xs + lw_, yc, val, size=5.2 if lb == "Not specified" else MIN_PT + 0.0)
    dk.line(ax, [(xm, ytop - hdr), (xm, y0 + st)], lw=dk.W018, color=MID, z=5)
    dk.line(ax, [(x0, y0 + st), (x1, y0 + st)], lw=dk.W018, color=MID, z=5)
    tx(x0 + 0.07, y0 + st / 2, "Source: dimensions are values as recorded in the repository", size=6.2, color=DARK)
    sym_h = 0.12
    tx(x1 - 0.07 - (1.5 * sym_h + sym_h + 0.07) - 0.08, y0 + st / 2, "Third-angle projection", size=6.0,
       ha="right")
    dk.third_angle_symbol(ax, x1 - 0.07 - (sym_h + 0.07 + 1.5 * sym_h), y0 + st / 2, sym_h)


def draw_sheet(ax: plt.Axes, m: f3.Model, dims: dict[str, float]) -> None:
    """Panel (a) sheet."""
    ax.set_xlim(0, SHEET_W)
    ax.set_ylim(0, FIG_H_IN)
    ax.axis("off")
    ax.add_patch(Rectangle((0.04, 0.04), SHEET_W - 0.08, 4.22, fc="white", ec=INK, lw=dk.W050,
                           zorder=0))
    tx = make_text(ax)
    draw_plan(ax, tx, m, dims)
    draw_section(ax, tx, m)
    draw_cross(ax, tx, dims)
    draw_legend(ax, tx)
    draw_title_block(ax, tx, m, dims)


# ===================================================================== plots (b)-(d)
def restyle_plot(ax: plt.Axes) -> None:
    """Snap the plot's line weights to the drawing's weight set and match tick typography."""
    for s in ax.spines.values():
        s.set_linewidth(dk.W025)
    ax.tick_params(width=dk.W025, length=3.0, colors=INK, labelsize=f3.FS_TICK, pad=2)
    for ln in ax.lines:
        _snap_line(ln)
    for p in ax.patches:
        if p.get_linewidth() > 0:
            p.set_linewidth(dk.W035)


def _snap_line(ln: Line2D) -> None:
    lw = ln.get_linewidth()
    solid = isinstance(ln.get_linestyle(), str) and ln.get_linestyle() == "-"
    accent = ln.get_color() == ACCENT
    if lw >= 2.5:
        ln.set_linewidth(dk.W100)  # healing-length mark
    elif accent:
        ln.set_linewidth(dk.W070 if solid else dk.W035)
    elif ln.get_color() == GREY:
        ln.set_linewidth(dk.W050 if solid else dk.W035)
    elif lw <= 0.55:
        ln.set_linewidth(dk.W018)
    else:
        ln.set_linewidth(dk.W035)


def main() -> None:
    """Compute, draw, verify glyphs, write the PNG."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    f3.setup_fonts()
    dk.setup_kit()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.linewidth": dk.W025,
                         "xtick.major.width": dk.W025, "ytick.major.width": dk.W025})
    m = f3.compute_model()
    dims = f4.load_repo_dims()
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    axs = fig.add_axes((0, 0, SHEET_W / FIG_W_IN, 1))
    draw_sheet(axs, m, dims)

    def box(l: float, b: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes((l / FIG_W_IN, b / FIG_H_IN, w / FIG_W_IN, h / FIG_H_IN))

    plots = (box(7.05, 3.22, 1.95, 0.98), box(9.62, 3.22, 1.13, 0.98), box(7.05, 0.98, 3.67, 1.18))
    f3.draw_profile(plots[0], m)
    f3.draw_totals(plots[1], m)
    f3.draw_temperature(plots[2], m)
    for a in plots:
        restyle_plot(a)
    plots[1].tick_params(axis="x", labelsize=f3.FS_TICK - 1.2)  # wider English tick labels

    def head(x_in: float, y_in: float, letter: str, title: str) -> None:
        fig.text(x_in / FIG_W_IN, y_in / FIG_H_IN, letter, fontsize=f3.FS_LETTER,
                 fontweight="bold", color=INK, ha="left", va="center")
        fig.text((x_in + 0.24) / FIG_W_IN, y_in / FIG_H_IN, title, fontsize=f3.FS_TITLE,
                 fontweight="bold", color=INK, ha="left", va="center")

    head(0.06, 4.43, "a", "Wafer stack section and coolant channel · 14-zone layout")
    head(6.50, 4.43, "b", "Streamwise allowable power density")
    head(9.30, 4.43, "c", "Total power")
    head(6.50, 2.40, "d", "Streamwise temperature (two-dimensional coupled solution)")
    fig.text(6.50 / FIG_W_IN, 0.30 / FIG_H_IN,
             "Model calculation. Inlet 40 °C, flow 10 L/min, limit 105 °C, wafer 215 mm single-row coolant channel.\n"
             "14 zones = exact solution for uniform power density per zone.",
             fontsize=f3.FS - 1.0, color=GREY, ha="left", va="center", linespacing=1.35)

    log.info("every one of %d drawn characters is in both OTFs", f3.verify_glyphs(fig))
    f3.OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f3.OUT, dpi=DPI, facecolor="white")
    plt.close(fig)
    from PIL import Image
    with Image.open(f3.OUT) as im:
        log.info("wrote %s  %d x %d px  aspect %.3f", f3.OUT, im.width, im.height,
                 im.width / im.height)


if __name__ == "__main__":
    main()
