"""Aegis wafer figure, fourth version: wafer-scale stack drawing plus model results.

(a) the thing the model is about, drawn to scale from the repo's own constants:
     - plan view: 215 mm flow path, the 14 allocation blocks, inlet / outlet, the 3.65 mm healing
       length beside block 1;
     - longitudinal section A at the inlet end (0.5 in/mm): substrate, logic plane, 8 DRAM dies,
       TIM, coolant channel, with the healing length dimensioned against the stack;
     - cross-section B of the microchannel (1 in/mm): 300 x 450 um on a 600 um pitch.
    The bench control board of aegis_base.py is NOT in this figure.
(b)-(d) are the unchanged panels of aegis_base.py (imported, not copied), recomputed from
     analysis/*.py and asserted against docs/ABSTRACT_draft.md.

Every dimension in (a) is read from the repo (all read-only, ~/ventures/aegis-wafer):
  net_compute.py   CHANNEL_WIDTH_M, CHANNEL_HEIGHT_M (l.64-65), pitch = 2 x width (l.317),
                   channel_count = int(edge / pitch) (l.321)
  thermal_1d.py    DIE_THICKNESS_HBM3_8HI_M (l.324), TIM_THICKNESS_M (l.334), reference_stack (l.389)
  conjugate_2d.py  SUBSTRATE_THICKNESS_M (l.50)
  wafer_scale.py   TSMC_FLOW_L_MIN (l.66), TSMC_INLET_C (l.70), WAFER_DIE_AREA_M2 (l.56)
  optimal_grading  Channel.edge_m = sqrt(area) (l.121-123); discrete_optimum.BENCH_CELL_COUNT (l.149)
  results/sweep.json  h1_spreading.healing_length_mm, wafer_edge_mm
Quantities the repo does not give are left undimensioned and said so on the drawing.
Deterministic: no randomness, no clock.
"""
from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aegis_base as f3  # noqa: E402

log = logging.getLogger("aegis_sections")

INK, DARK, GREY, MID, LIGHT, ACCENT = f3.INK, f3.DARK, f3.GREY, f3.MID, f3.LIGHT, f3.ACCENT
HAIR: Final = f3.HAIR
FIG_W_IN, FIG_H_IN, DPI = f3.FIG_W_IN, f3.FIG_H_IN, f3.DPI
SHEET_W: Final = f3.SHEET_W
UM: Final = "\u339b"  # square MU M: micrometre sign (U+00B5 and Greek mu are not in the font)
MIN_PT: Final = 5.4  # smallest label size

# ---- repo constants, read from the modules and asserted against the values drawn ----
N_DRAM: Final = 8
T_SUB_UM, T_DIE_UM, T_TIM_UM = 775.0, 55.0, 250.0
CH_W_UM, CH_H_UM, PITCH_UM = 300.0, 450.0, 600.0

# ---- drawing scales, inches per mm ----
S_PLAN: Final = 0.0250
S_SEC: Final = 0.50
S_XS: Final = 1.00
W_SHOW_MM: Final = 30.0  # width of the plan strip actually drawn (the die is 215 mm wide)
SEC_LEN_MM: Final = 6.4  # length of the section drawn, from the inlet edge


def load_repo_dims() -> dict[str, float]:
    """Read the dimensions from the repo modules and check them against the drawn constants.

    Returns:
        Derived values: channel count, hydraulic diameter (um), block width (mm).

    Raises:
        AssertionError: If a repo value disagrees with the constant this drawing uses.
    """
    import conjugate_2d as c2  # type: ignore[import-not-found]
    import discrete_optimum as do  # type: ignore[import-not-found]
    import net_compute as nc  # type: ignore[import-not-found]
    import optimal_grading as og  # type: ignore[import-not-found]
    import thermal_1d as t1  # type: ignore[import-not-found]

    ch = og.wafer_channel()
    hyd = nc.wafer_hydraulics(ch)
    stack = t1.reference_stack(N_DRAM)
    dies = [la for la in stack.upward if la.name.startswith("dram_die")]
    checks = [
        ("substrate um", c2.SUBSTRATE_THICKNESS_M * 1e6, T_SUB_UM),
        ("die um", t1.DIE_THICKNESS_HBM3_8HI_M * 1e6, T_DIE_UM),
        ("TIM um", t1.TIM_THICKNESS_M * 1e6, T_TIM_UM),
        ("channel width um", nc.CHANNEL_WIDTH_M * 1e6, CH_W_UM),
        ("channel height um", nc.CHANNEL_HEIGHT_M * 1e6, CH_H_UM),
        ("dram dies", float(len(dies)), float(N_DRAM)),
        ("die layer um", dies[0].thickness_m * 1e6, T_DIE_UM),
        ("blocks", float(do.BENCH_CELL_COUNT), 14.0),
        ("pitch um", hyd.channel_width_m * 2.0 * 1e6, PITCH_UM),
    ]
    for name, got, want in checks:
        assert abs(got - want) < 1e-6, f"{name}: repo {got}, drawing {want}"
        log.info("repo dimension  %-18s %g", name, got)
    d_h = 2.0 * CH_W_UM * CH_H_UM / (CH_W_UM + CH_H_UM)
    return {"channels": float(hyd.channel_count), "d_h_um": d_h,
            "block_mm": ch.edge_m * 1e3 / do.BENCH_CELL_COUNT}


# ===================================================================== drawing helpers
def text_w(s: str, size: float, bold: bool = False) -> float:
    """Width in inches of a label as f3.silk draws it (condensed)."""
    fp = FontProperties(family="IBM Plex Sans KR", weight="bold" if bold else "regular")
    return TextPath((0, 0), s, size=size, prop=fp).get_extents().width * f3.CONDENSE / 72.0


def txt(ax: plt.Axes, x: float, y: float, s: str, size: float = MIN_PT, ha: str = "left",
        va: str = "center", color: str = INK, bold: bool = False, rot: float = 0.0,
        bg: bool = False) -> None:
    """Condensed label (same engine as the old sheet); bg puts a white pad behind it."""
    if not s:
        return
    if bg:
        w = text_w(s, size, bold) + 0.06
        x_l = {"left": x - 0.03, "center": x - w / 2, "right": x - w + 0.03}[ha]
        ax.add_patch(Rectangle((x_l, y - 0.045), w, 0.09, fc="white", ec="none", zorder=5.5))
    f3.silk(ax, x, y, s, size=size, ha=ha, va=va, color=color, bold=bold, rot=rot)


def seg(ax: plt.Axes, pts: list[tuple[float, float]], lw: float = HAIR, color: str = INK,
        ls: str | tuple = "-", z: float = 3) -> None:
    """Polyline in inches."""
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=lw, ls=ls, zorder=z,
            solid_capstyle="butt")


def arrow(ax: plt.Axes, a: tuple[float, float], b: tuple[float, float], color: str = INK,
          both: bool = False, lw: float = HAIR) -> None:
    """Filled-head arrow a -> b (or both ends)."""
    style = "<|-|>,head_length=2.6,head_width=1.0" if both else "-|>,head_length=2.6,head_width=1.0"
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=1, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=5))


def hdim(ax: plt.Axes, x0: float, x1: float, y: float, y_feat: float, label: str,
         color: str = INK, out: bool = False, size: float = MIN_PT, bold: bool = False) -> None:
    """Horizontal dimension: extension lines from y_feat to y, arrows, label centred or outside.

    Args:
        ax: Sheet axes.
        x0: Left feature x, inches.
        x1: Right feature x, inches.
        y: Dimension line y.
        y_feat: y of the feature the extension lines start at.
        label: Value text.
        color: Line and text colour.
        out: Put the label to the right of the right arrow (for spans too short to hold it).
        size: Text size.
        bold: Bold text.
    """
    sg = 1.0 if y >= y_feat else -1.0
    for x in (x0, x1):
        seg(ax, [(x, y_feat + 0.02 * sg), (x, y + 0.035 * sg)], color=color, z=5)
    arrow(ax, (x0, y), (x1, y), color=color, both=True)
    if out:
        txt(ax, x1 + 0.05, y, label, size=size, color=color, bold=bold)
    else:
        txt(ax, (x0 + x1) / 2, y, label, size=size, ha="center", color=color, bold=bold, bg=True)


def vdim(ax: plt.Axes, y0: float, y1: float, x: float, x_feat: float, label: str,
         label_side: str = "left", color: str = INK, size: float = MIN_PT) -> None:
    """Vertical dimension with horizontal label beside the line."""
    sg = 1.0 if x >= x_feat else -1.0
    for y in (y0, y1):
        seg(ax, [(x_feat + 0.02 * sg, y), (x + 0.035 * sg, y)], color=color, z=5)
    arrow(ax, (x, y0), (x, y1), color=color, both=True)
    if label_side == "left":
        txt(ax, x - 0.05, (y0 + y1) / 2, label, size=size, ha="right", color=color)
    else:
        txt(ax, x + 0.05, (y0 + y1) / 2, label, size=size, ha="left", color=color)


def zig(ax: plt.Axes, x0: float, x1: float, y: float, amp: float = 0.025, n: int = 12) -> None:
    """Zig-zag break line along x."""
    xs = np.linspace(x0, x1, n + 1)
    ys = [y + (amp if k % 2 else -amp) for k in range(n + 1)]
    seg(ax, list(zip(xs, ys)), lw=0.5, color=INK, z=4)


def zigv(ax: plt.Axes, x: float, y0: float, y1: float, amp: float = 0.025, n: int = 8) -> None:
    """Zig-zag break line along y."""
    ys = np.linspace(y0, y1, n + 1)
    xs = [x + (amp if k % 2 else -amp) for k in range(n + 1)]
    seg(ax, list(zip(xs, ys)), lw=0.5, color=INK, z=4)


def rect(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str = "none", ec: str = INK,
         lw: float = HAIR, z: float = 3, ls: str | tuple = "-") -> None:
    """Rectangle in inches."""
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def scale_bar(ax: plt.Axes, x: float, y: float, length_mm: float, s: float, n_ticks: int,
              label: str) -> None:
    """Scale bar of length_mm at scale s (in/mm) with n_ticks intervals."""
    seg(ax, [(x, y), (x + length_mm * s, y)], lw=1.4, z=5)
    for k in range(n_ticks + 1):
        xx = x + k * length_mm * s / n_ticks
        seg(ax, [(xx, y - 0.025), (xx, y + 0.025)], z=5)
    txt(ax, x, y + 0.07, "0", ha="center")
    txt(ax, x + length_mm * s, y + 0.07, label, ha="center")


# ===================================================================== panel (a)
def draw_plan(ax: plt.Axes, m: f3.Model, dims: dict[str, float]) -> None:
    """Plan view: 215 mm flow path, 14 blocks shaded by the allocation of panel (b)."""
    x0, ytop = 0.50, 3.80
    hh = W_SHOW_MM * S_PLAN
    y0 = ytop - hh
    x1 = x0 + m.edge_mm * S_PLAN
    blk = dims["block_mm"]
    n = len(m.step_flux)
    lo, hi = float(m.step_flux.min()), float(m.step_flux.max())
    for k in range(n):
        t = (float(m.step_flux[k]) - lo) / (hi - lo)  # 1 = largest allowed density
        g = 0.90 - 0.40 * t
        rect(ax, x0 + k * blk * S_PLAN, y0, blk * S_PLAN, hh, fc=(g, g * 0.995, g * 0.99),
             ec=INK, lw=0.3, z=2)
        txt(ax, x0 + (k + 0.5) * blk * S_PLAN, y0 + hh - 0.075, str(k + 1), ha="center", bold=True)
    # five schematic channels (the real pitch is 0.6 mm, 358 of them)
    for k in range(5):
        yy = y0 + hh * (k + 0.8) / 5.6 - 0.02
        if k == 4:
            continue
        arrow(ax, (x0 + 0.08, yy), (x1 - 0.08, yy), color=DARK, lw=0.5)
    # cut edges top and bottom (the die is 215 mm wide, 30 mm drawn)
    seg(ax, [(x0, y0), (x0, ytop)], lw=0.8, z=4)
    seg(ax, [(x1, y0), (x1, ytop)], lw=0.8, z=4)
    seg(ax, [(x0, ytop), (x1, ytop)], lw=0.5, ls=(0, (6, 2, 1, 2)), color=INK, z=4)
    seg(ax, [(x0, y0), (x1, y0)], lw=0.5, ls=(0, (6, 2, 1, 2)), color=INK, z=4)
    # inlet and outlet
    arrow(ax, (0.10, y0 + hh / 2), (x0, y0 + hh / 2))
    txt(ax, 0.10, y0 + hh / 2 + 0.17, "Inlet", bold=True)
    txt(ax, 0.10, y0 + hh / 2 + 0.085, f"{m.inlet_c:.0f} °C")
    txt(ax, 0.10, y0 + hh / 2 - 0.085, f"{m.flow_l_min:.0f} L/min")
    arrow(ax, (x1, y0 + hh / 2), (x1 + 0.27, y0 + hh / 2))
    txt(ax, x1 + 0.03, y0 + hh / 2 + 0.09, "Outlet", bold=True)
    # span dimension
    hdim(ax, x0, x1, ytop + 0.14, ytop, f"{m.edge_mm:.0f} mm  single coolant channel (streamwise)", size=5.6)
    txt(ax, 0.12, 4.15, "Plan · where the 14-zone allocation sits", size=7.2, bold=True)
    txt(ax, 3.45, 4.15, "Width is also 215 mm, only 30 mm drawn", size=MIN_PT, color=GREY)
    # section A marker and cut B
    a_w = SEC_LEN_MM * S_PLAN
    rect(ax, x0, y0 - 0.02, a_w, hh + 0.04, ec=INK, lw=0.6, z=5, ls=(0, (5, 1.5, 1, 1.5)))
    xb = x0 + 107.5 * S_PLAN
    seg(ax, [(xb, y0 - 0.06), (xb, ytop + 0.04)], lw=0.6, ls=(0, (5, 1.5, 1, 1.5)), z=5)
    txt(ax, xb, y0 - 0.10, "B", ha="center", size=6.5, bold=True)
    txt(ax, x0 + a_w + 0.04, y0 - 0.02, "A", size=6.5, bold=True, va="top")
    # block width and healing length, to the same scale, below the strip
    yb = y0 - 0.20
    hdim(ax, x0, x0 + blk * S_PLAN, yb, y0, f"{blk:.2f}", size=MIN_PT)
    yh = y0 - 0.36
    hdim(ax, x0, x0 + m.heal_mm * S_PLAN, yh, yb, "", color=ACCENT, out=True)
    seg(ax, [(x0, yh), (x0 + m.heal_mm * S_PLAN, yh)], lw=2.6, color=ACCENT, z=6)
    txt(ax, x0 + m.heal_mm * S_PLAN + 0.07, yh, f"Healing length {m.heal_mm:.2f} mm, "
        f"{m.heal_mm / blk:.2f}× the zone width", color=ACCENT, bold=True)
    txt(ax, 3.40, yb, "Zone 1 = highest allowable density, 14 = lowest (steps in b)", color=DARK)
    scale_bar(ax, 4.30, y0 - 0.38, 50.0, S_PLAN, 5, "50 mm")


def draw_section(ax: plt.Axes, m: f3.Model) -> None:
    """Longitudinal section A: the real layer thicknesses at 0.5 in/mm, inlet end."""
    xs0, yb = 1.15, 1.32
    L = SEC_LEN_MM * S_SEC
    u = S_SEC / 1000.0  # inches per um
    ys = {"sub0": yb}
    y_sub = yb + T_SUB_UM * u
    y_dram = y_sub + N_DRAM * T_DIE_UM * u
    y_tim = y_dram + T_TIM_UM * u
    y_ch = y_tim + CH_H_UM * u
    # layers
    rect(ax, xs0, yb, L, y_sub - yb, fc=LIGHT, z=2)
    for k in range(N_DRAM):
        rect(ax, xs0, y_sub + k * T_DIE_UM * u, L, T_DIE_UM * u, fc="white", lw=0.3, z=2)
    rect(ax, xs0, y_dram, L, y_tim - y_dram, fc=MID, z=2)
    rect(ax, xs0, y_tim, L, y_ch - y_tim, fc="white", z=2)
    seg(ax, [(xs0, y_ch), (xs0 + L, y_ch)], lw=0.5, ls=(0, (4, 2)), color=GREY, z=4)
    # logic plane (heat source plane): heavy line, thickness not given in the repo
    seg(ax, [(xs0 - 0.04, y_sub), (xs0 + L + 0.04, y_sub)], lw=1.6, z=5)
    # break at the right (the layers and the channel continue to 215 mm)
    xr = xs0 + L
    zigv(ax, xr, yb, y_ch)
    # in-layer labels
    txt(ax, xs0 + 0.08, (yb + y_sub) / 2, "Substrate (silicon wafer, lateral spreading layer)", size=5.6)
    txt(ax, xs0 + 0.08, y_sub + N_DRAM * T_DIE_UM * u / 2,
        f"{N_DRAM} DRAM dies, {T_DIE_UM:g} {UM} each · {N_DRAM} bonds, thickness not specified", size=5.6, bg=True)
    txt(ax, xs0 + 0.08, (y_dram + y_tim) / 2, "TIM", size=5.2)
    txt(ax, xs0 + 0.08, (y_tim + y_ch) / 2, "Coolant channel (same channel as section B-B)", size=5.6)
    arrow(ax, (xs0 + 2.35, (y_tim + y_ch) / 2), (xs0 + 2.95, (y_tim + y_ch) / 2))
    # left dimension chain
    xd, xf = xs0 - 0.20, xs0
    vdim(ax, yb, y_sub, xd, xf, f"{T_SUB_UM:g}")
    vdim(ax, y_sub, y_dram, xd, xf, f"{N_DRAM * T_DIE_UM:g}")
    vdim(ax, y_dram, y_tim, xd, xf, f"{T_TIM_UM:g}")
    vdim(ax, y_tim, y_ch, xd, xf, f"{CH_H_UM:g}")
    txt(ax, xd - 0.30, yb - 0.06, f"dimensions in {UM}", color=GREY)
    # logic plane call-out
    lg = f"Logic layer heat-generating face · limit {m.limit_c:.0f} °C"
    txt(ax, xs0 + 1.55, y_sub - 0.11, lg, size=6.2, bold=True)
    txt(ax, xs0 + 1.55 + text_w(lg, 6.2, True) + 0.07, y_sub - 0.11, "(thickness not specified)",
        size=MIN_PT, color=GREY)
    # inlet condition above the channel
    arrow(ax, (xs0 - 0.02, y_ch + 0.115), (xs0 + 0.30, y_ch + 0.115))
    txt(ax, xs0 + 0.34, y_ch + 0.115, f"Coolant inlet {m.inlet_c:.0f} °C, total {m.flow_l_min:.0f} L/min",
        size=5.6)
    txt(ax, xs0, y_ch + 0.245, "Longitudinal section A · channel centerline, inlet side 6.4 mm (scale 0.5 in/mm)",
        size=7.2, bold=True)
    # healing length, to scale against the stack, in accent (computed result)
    yh = yb - 0.15
    hdim(ax, xs0, xs0 + m.heal_mm * S_SEC, yh, yb, "", color=ACCENT)
    seg(ax, [(xs0, yh), (xs0 + m.heal_mm * S_SEC, yh)], lw=2.6, color=ACCENT, z=6)
    txt(ax, xs0 + m.heal_mm * S_SEC + 0.08, yh, f"Healing length {m.heal_mm:.2f} mm", color=ACCENT,
        bold=True, size=6.2)
    scale_bar(ax, 3.70, yh, 2.0, S_SEC, 2, "2 mm")
    # undimensioned items, said on the drawing


def draw_cross(ax: plt.Axes, dims: dict[str, float]) -> None:
    """Cross-section B at 1 in/mm: two channels, 300 x 450 um on a 600 um pitch."""
    xb, yb = 4.78, 1.62
    u = S_XS / 1000.0
    h = CH_H_UM * u
    pts = [0.0, 0.15, 0.45, 0.75, 1.05, 1.20]  # mm: half wall, ch, wall, ch, half wall
    walls = [(pts[0], pts[1]), (pts[2], pts[3]), (pts[4], pts[5])]
    for a, b in walls:
        rect(ax, xb + a * S_XS, yb, (b - a) * S_XS, h, fc=LIGHT, ec="none", z=2)
    for x in pts[1:5]:
        seg(ax, [(xb + x * S_XS, yb), (xb + x * S_XS, yb + h)], lw=0.8, z=4)
    for yy in (yb, yb + h):
        seg(ax, [(xb, yy), (xb + 1.2 * S_XS, yy)], lw=0.5, ls=(0, (3, 2)), color=GREY, z=3)
    txt(ax, xb + 0.30 * S_XS, yb + h / 2, "channel", ha="center", size=5.6)
    # dimensions
    top = yb + h
    hdim(ax, xb + 0.15, xb + 0.45, top + 0.10, top, f"{CH_W_UM:g}")
    hdim(ax, xb + 0.45, xb + 0.75, top + 0.10, top, f"Wall {CH_W_UM:g}", size=MIN_PT)
    hdim(ax, xb + 0.15, xb + 0.75, top + 0.26, top + 0.10, f"Pitch {PITCH_UM:g}")
    vdim(ax, yb, top, xb + 1.20 + 0.14, xb + 1.20, f"{CH_H_UM:g}", label_side="right")
    txt(ax, xb - 0.02, top + 0.42, "Cross section B", size=7.2, bold=True)
    txt(ax, xb - 0.02, yb - 0.10, f"Hydraulic diameter {dims['d_h_um']:.0f} {UM} (computed)", color=DARK)
    txt(ax, xb - 0.02, yb - 0.20, f"{dims['channels']:.0f} parallel coolant channels (215 mm / pitch)",
        color=DARK)
    txt(ax, xb - 0.02, yb - 0.30, "Wall = channel width (assumed), floor and cover thickness not specified", color=GREY)
    scale_bar(ax, xb + 0.62, yb - 0.50, 0.5, S_XS, 1, "0.5 mm")


def draw_title_block(ax: plt.Axes, m: f3.Model, dims: dict[str, float]) -> None:
    """Title block: wafer span, channel, layer stack, allocation, conditions, status."""
    x0, x1, y0 = 0.10, SHEET_W - 0.08, 0.08
    hdr, row, st = 0.19, 0.145, 0.19
    nrow = 3
    h = hdr + nrow * row + st
    rect(ax, x0, y0, x1 - x0, h, fc="white", lw=0.8, z=4)
    ytop = y0 + h
    seg(ax, [(x0, ytop - hdr), (x1, ytop - hdr)], lw=0.5, z=5)
    txt(ax, x0 + 0.07, ytop - hdr / 2, "Wafer thermal design model drawing", size=8.0, bold=True)
    txt(ax, x1 - 0.07, ytop - hdr / 2, f"scale given per view · dimensions in {UM}, mm", size=5.6, ha="right")
    xm = (x0 + x1) / 2
    lab = 0.48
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
        seg(ax, [(x0, ytop - hdr - row * (k + 1))] * 1 + [(x1, ytop - hdr - row * (k + 1))],
            lw=0.4, color=MID, z=5)
        for xs, (lb, val) in ((x0, l), (xm, r)):
            txt(ax, xs + 0.06, yc, lb, size=MIN_PT + 0.4, color=GREY)
            txt(ax, xs + lab, yc, val, size=MIN_PT + 0.4)
    seg(ax, [(xm, ytop - hdr), (xm, y0 + st)], lw=0.4, color=MID, z=5)
    seg(ax, [(x0, y0 + st), (x1, y0 + st)], lw=0.5, z=5)
    txt(ax, x0 + 0.07, y0 + st / 2, "Model, not a measurement · device not built · dimensions are repository values only",
        size=7.0, bold=True)


def draw_sheet(ax: plt.Axes, m: f3.Model, dims: dict[str, float]) -> None:
    """Panel (a) sheet."""
    ax.set_xlim(0, SHEET_W)
    ax.set_ylim(0, FIG_H_IN)
    ax.axis("off")
    rect(ax, 0.04, 0.04, SHEET_W - 0.08, 4.22, fc="white", lw=0.6, z=0)
    draw_plan(ax, m, dims)
    draw_section(ax, m)
    draw_cross(ax, dims)
    draw_title_block(ax, m, dims)


def main() -> None:
    """Compute, draw, verify glyphs, write the PNG."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    f3.setup_fonts()
    m = f3.compute_model()
    dims = load_repo_dims()
    log.info("channels %d, D_h %.1f um, block %.3f mm", dims["channels"], dims["d_h_um"],
             dims["block_mm"])

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    axs = fig.add_axes((0, 0, SHEET_W / FIG_W_IN, 1))
    draw_sheet(axs, m, dims)

    def box(l: float, b: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes((l / FIG_W_IN, b / FIG_H_IN, w / FIG_W_IN, h / FIG_H_IN))

    f3.draw_profile(box(7.05, 3.22, 1.95, 0.98), m)
    f3.draw_totals(box(9.62, 3.22, 1.13, 0.98), m)
    f3.draw_temperature(box(7.05, 0.98, 3.67, 1.18), m)

    def head(x_in: float, y_in: float, letter: str, title: str) -> None:
        fig.text(x_in / FIG_W_IN, y_in / FIG_H_IN, letter, fontsize=f3.FS_LETTER,
                 fontweight="bold", color=INK, ha="left", va="center")
        fig.text((x_in + 0.24) / FIG_W_IN, y_in / FIG_H_IN, title, fontsize=f3.FS_TITLE,
                 fontweight="bold", color=INK, ha="left", va="center")

    head(0.06, 4.43, "a", "Wafer stack section and coolant channel · 14-zone layout")
    head(6.50, 4.43, "b", "Streamwise allowable power density")
    head(9.30, 4.43, "c", "Total power")
    head(6.50, 2.40, "d", "Streamwise temperature (two-dimensional coupled solution)")
    fig.text(6.50 / FIG_W_IN, 0.42 / FIG_H_IN,
             "b, c, d: model calculation, not a measurement. Inlet 40 °C, flow 10 L/min, limit 105 °C,\n"
             "wafer 215 mm single-row coolant channel. 14 zones = exact solution for uniform power density per zone.",
             fontsize=f3.FS - 1.0, color=GREY, ha="left", va="center", linespacing=1.35)
    fig.text(6.50 / FIG_W_IN, 0.14 / FIG_H_IN,
             "a: model drawing; the device has not been built. Missing dimensions are left blank.",
             fontsize=f3.FS - 1.0, color=GREY, ha="left", va="center")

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
