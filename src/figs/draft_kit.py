"""Drafting primitives shared by make_aegis_fig5.py and make_ns_closeup4.py.

Everything is drawn on a matplotlib axes whose data units are inches. The module only draws
geometry; text goes through a caller-supplied callback so each figure keeps its own text engine.

Conventions applied here are good practice, not certified compliance with any standard:
stepped line weights, 45 / 135 degree section hatching, chain-line cutting planes with
perpendicular view arrows, filled dimension arrowheads of one size, lettered balloons.
Deterministic: no randomness, no clock.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Final, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle, PathPatch, Polygon  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

Pt = tuple[float, float]
# text callback: (x, y, text, size, ha, va, bold, rot, bg) -> None ; va is "baseline" or "center"
TextFn = Callable[..., None]

MM_PT: Final = 72.0 / 25.4
# stepped line-weight set, millimetres converted to points
W013: Final = 0.13 * MM_PT      # hatching
W018: Final = 0.18 * MM_PT      # dimension, extension, leader, centre lines
W025: Final = 0.25 * MM_PT      # hidden lines, break lines, axes of plots
W035: Final = 0.35 * MM_PT      # internal visible edges
W050: Final = 0.50 * MM_PT      # visible outline
W070: Final = 0.70 * MM_PT      # heavy: cutting-plane ends, logic plane
W100: Final = 1.00 * MM_PT      # frame, scale bars

CHAIN: Final = (0, (11.0, 2.0, 2.0, 2.0))     # points; needs lines.scale_dashes = False
HIDDEN: Final = (0, (4.5, 2.2))
INK: Final = "#222222"
WHITE: Final = "#FFFFFF"

ARROW_LEN_IN: Final = 2.8 / 25.4          # about 3 mm
ARROW_HALF_W_IN: Final = ARROW_LEN_IN / 6.0   # full width one third of the length
EXT_GAP_IN: Final = 0.03                  # extension line stays clear of the feature
EXT_OVER_IN: Final = 0.05                 # and overshoots the dimension line
TEXT_RISE_IN: Final = 0.028               # dimension text baseline above the line
MENLO_PATH: Final = Path("/System/Library/Fonts/Menlo.ttc")


def setup_kit() -> None:
    """Register Menlo and make dash patterns absolute (points), independent of line width.

    Raises:
        FileNotFoundError: If Menlo is not installed where macOS keeps it.
        RuntimeError: If matplotlib cannot resolve the Menlo family afterwards.
    """
    if not MENLO_PATH.exists():
        raise FileNotFoundError(MENLO_PATH)
    font_manager.fontManager.addfont(str(MENLO_PATH))
    found = font_manager.findfont("Menlo", fallback_to_default=False)
    if "enlo" not in Path(found).name:
        raise RuntimeError(f"Menlo resolved to {found}")
    plt.rcParams["lines.scale_dashes"] = False
    plt.rcParams["hatch.linewidth"] = W013


def line(ax: plt.Axes, pts: Sequence[Pt], lw: float = W018, color: str = INK, z: float = 3.0,
         ls: object = "-") -> None:
    """Polyline in inches with butt caps."""
    ax.add_collection(LineCollection([list(pts)], colors=[color], linewidths=lw, zorder=z,
                                     linestyles=[ls], capstyle="butt"))


def chain(ax: plt.Axes, p0: Pt, p1: Pt, lw: float = W018, color: str = INK, z: float = 2.5
          ) -> None:
    """Thin chain (centre) line."""
    line(ax, [p0, p1], lw=lw, color=color, z=z, ls=CHAIN)


def arrowhead(ax: plt.Axes, tip: Pt, direction: Pt, color: str = INK, z: float = 6.0) -> None:
    """Filled arrowhead, about 3 mm long and a third as wide, pointing along ``direction``."""
    d = math.hypot(*direction)
    ux, uy = direction[0] / d, direction[1] / d
    bx, by = tip[0] - ux * ARROW_LEN_IN, tip[1] - uy * ARROW_LEN_IN
    nx, ny = -uy, ux
    ax.add_patch(Polygon([tip, (bx + nx * ARROW_HALF_W_IN, by + ny * ARROW_HALF_W_IN),
                          (bx - nx * ARROW_HALF_W_IN, by - ny * ARROW_HALF_W_IN)], closed=True,
                         fc=color, ec=color, lw=0.2, zorder=z))


def _signed_area(pts: Sequence[Pt]) -> float:
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                     for i in range(len(pts)))


def region_path(outer: Sequence[Pt], holes: Sequence[Sequence[Pt]] = ()) -> MPath:
    """Compound path: outer counter-clockwise, holes clockwise."""
    rings = [list(outer) if _signed_area(outer) > 0 else list(outer)[::-1]]
    rings += [list(h) if _signed_area(h) < 0 else list(h)[::-1] for h in holes]
    verts: list[Pt] = []
    codes: list[int] = []
    for r in rings:
        verts += r + [r[0]]
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(r) - 1) + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


def hatch_region(ax: plt.Axes, outer: Sequence[Pt], holes: Sequence[Sequence[Pt]] = (), *,
                 angle_deg: float, spacing_in: float, color: str = INK, lw: float = W013,
                 z: float = 2.0, fill: str = WHITE) -> None:
    """Section hatching: thin continuous parallel lines clipped to the region.

    The line family is anchored to the sheet origin, so the same angle and spacing give the same
    pattern for the same part in every view. The region is filled white first, so text with a
    white pad laid on top interrupts the hatching.
    """
    patch = PathPatch(region_path(outer, holes), fc=fill, ec="none", zorder=z)
    ax.add_patch(patch)
    xs = [p[0] for p in outer]
    ys = [p[1] for p in outer]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    th = math.radians(angle_deg)
    dx, dy = math.cos(th), math.sin(th)
    nx, ny = -dy, dx
    cs = [x * nx + y * ny for x in (x0, x1) for y in (y0, y1)]
    reach = math.hypot(x1 - x0, y1 - y0) + 0.1
    k0, k1 = math.floor(min(cs) / spacing_in), math.ceil(max(cs) / spacing_in)
    t0 = 0.5 * (x0 + x1) * dx + 0.5 * (y0 + y1) * dy      # position of the box centre along a line
    segs = []
    for k in range(k0, k1 + 1):
        c = k * spacing_in
        px, py = c * nx + t0 * dx, c * ny + t0 * dy
        segs.append([(px - dx * reach, py - dy * reach), (px + dx * reach, py + dy * reach)])
    lc = LineCollection(segs, colors=[color], linewidths=lw, zorder=z + 0.05, capstyle="butt")
    ax.add_collection(lc)
    lc.set_clip_path(patch)


def rect_pts(x: float, y: float, w: float, h: float) -> list[Pt]:
    """Corner list of an axis-aligned rectangle."""
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def dim_h(ax: plt.Axes, text: TextFn, x0: float, x1: float, y: float, y_feat: float, label: str,
          *, size: float, color: str = INK, side_label: bool = False, bold: bool = False) -> None:
    """Horizontal dimension; label above the line, centred, read from the bottom.

    Spans too short for two arrowheads get outside arrows and, with ``side_label``, the label to
    the right of the line.
    """
    sg = 1.0 if y >= y_feat else -1.0
    for x in (x0, x1):
        line(ax, [(x, y_feat + EXT_GAP_IN * sg), (x, y + EXT_OVER_IN * sg)], color=color, z=5)
    inside = (x1 - x0) >= 2.2 * ARROW_LEN_IN
    if inside:
        line(ax, [(x0, y), (x1, y)], color=color, z=5)
        arrowhead(ax, (x0, y), (-1.0, 0.0), color)
        arrowhead(ax, (x1, y), (1.0, 0.0), color)
    else:
        tail = 1.5 * ARROW_LEN_IN
        line(ax, [(x0 - tail, y), (x1 + tail, y)], color=color, z=5)
        arrowhead(ax, (x0, y), (1.0, 0.0), color)
        arrowhead(ax, (x1, y), (-1.0, 0.0), color)
    if label:
        if side_label:
            text(x1 + (0 if inside else 1.5 * ARROW_LEN_IN) + 0.05, y, label, size=size, ha="left",
                 va="center", color=color, bold=bold)
        else:
            text((x0 + x1) / 2.0, y + TEXT_RISE_IN, label, size=size, ha="center", va="baseline",
                 color=color, bold=bold, bg=True)


def dim_v(ax: plt.Axes, text: TextFn, y0: float, y1: float, x: float, x_feat: float, label: str,
          *, size: float, color: str = INK) -> None:
    """Vertical dimension; label beside the line, rotated to read from the right."""
    sg = 1.0 if x >= x_feat else -1.0
    for y in (y0, y1):
        line(ax, [(x_feat + EXT_GAP_IN * sg, y), (x + EXT_OVER_IN * sg, y)], color=color, z=5)
    inside = abs(y1 - y0) >= 2.2 * ARROW_LEN_IN
    lo, hi = min(y0, y1), max(y0, y1)
    if inside:
        line(ax, [(x, lo), (x, hi)], color=color, z=5)
        arrowhead(ax, (x, lo), (0.0, -1.0), color)
        arrowhead(ax, (x, hi), (0.0, 1.0), color)
    else:
        tail = 1.5 * ARROW_LEN_IN
        line(ax, [(x, lo - tail), (x, hi + tail)], color=color, z=5)
        arrowhead(ax, (x, lo), (0.0, 1.0), color)
        arrowhead(ax, (x, hi), (0.0, -1.0), color)
    text(x - TEXT_RISE_IN, (lo + hi) / 2.0, label, size=size, ha="center", va="baseline",
         color=color, rot=90.0, bg=True)


def cutting_plane(ax: plt.Axes, text: TextFn, p0: Pt, p1: Pt, view_dir: Pt, letter: str, *,
                  size: float, end_len: float = 0.15, arrow_len: float = 0.22,
                  color: str = INK) -> None:
    """Cutting-plane line: thin chain, heavy at both ends, perpendicular view arrows, letters.

    Args:
        p0: First end, inches.
        p1: Second end, inches.
        view_dir: Unit vector perpendicular to the plane, the direction the section is viewed.
        letter: Capital letter at both ends.
    """
    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    ux, uy = (p1[0] - p0[0]) / length, (p1[1] - p0[1]) / length
    a1 = (p0[0] + ux * end_len, p0[1] + uy * end_len)
    b0 = (p1[0] - ux * end_len, p1[1] - uy * end_len)
    line(ax, [p0, a1], lw=W070, color=color, z=6)
    line(ax, [b0, p1], lw=W070, color=color, z=6)
    line(ax, [a1, b0], lw=W018, color=color, z=6, ls=CHAIN)
    for p, out in ((p0, -1.0), (p1, 1.0)):
        tip = (p[0] + view_dir[0] * arrow_len, p[1] + view_dir[1] * arrow_len)
        line(ax, [p, tip], lw=W035, color=color, z=6)
        arrowhead(ax, tip, view_dir, color)
        lx = p[0] + ux * out * 0.085 + view_dir[0] * 0.07
        ly = p[1] + uy * out * 0.085 + view_dir[1] * 0.07
        text(lx, ly, letter, size=size, ha="center", va="center", color=color, bold=True)


def balloon(ax: plt.Axes, centre: Pt, target: Pt, n: int, r: float, size: float, *,
            end: str = "dot", z: float = 7.0) -> None:
    """Item balloon: circle with a Menlo number, leader to the part.

    Args:
        end: ``dot`` for a filled dot inside an outline, ``arrow`` for an arrowhead on an edge.
    """
    cx, cy = centre
    dx, dy = target[0] - cx, target[1] - cy
    d = math.hypot(dx, dy)
    ux, uy = dx / d, dy / d
    line(ax, [(cx + ux * r, cy + uy * r), target], lw=W018, z=z - 0.5)
    if end == "dot":
        ax.add_patch(Circle(target, 0.022, fc="white", ec="none", zorder=z - 0.6))
        ax.add_patch(Circle(target, 0.015, fc=INK, ec="none", zorder=z - 0.4))
    else:
        arrowhead(ax, target, (ux, uy), z=z - 0.4)
    ax.add_patch(Circle(centre, r, fc="white", ec=INK, lw=W035, zorder=z))
    ax.text(cx, cy, str(n), fontsize=size, family="Menlo", ha="center", va="center_baseline",
            color=INK, zorder=z + 0.5)


def third_angle_symbol(ax: plt.Axes, x: float, y: float, h: float) -> None:
    """Third-angle projection symbol: end view (two circles) on the left, truncated cone right.

    Args:
        x: Left edge, inches.
        y: Vertical centre, inches.
        h: Height of the large circle, inches.
    """
    r1, r2 = h / 2.0, h / 4.0
    cx = x + r1
    ax.add_patch(Circle((cx, y), r1, fc="none", ec=INK, lw=W035, zorder=6))
    ax.add_patch(Circle((cx, y), r2, fc="none", ec=INK, lw=W035, zorder=6))
    gap = 0.07
    tx0 = x + 2.0 * r1 + gap
    tl = 1.5 * h
    ax.add_patch(Polygon([(tx0, y + r1), (tx0 + tl, y + r2), (tx0 + tl, y - r2), (tx0, y - r1)],
                         closed=True, fc="none", ec=INK, lw=W035, zorder=6))
    over = 0.04
    chain(ax, (x - over, y), (tx0 + tl + over, y), z=6)
    chain(ax, (cx, y - r1 - over), (cx, y + r1 + over), z=6)
