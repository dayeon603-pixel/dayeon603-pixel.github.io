"""Shared drafting conventions for the electronics figures (fig_nv_hw, fig_at_sim).

Line-weight set, dash patterns, one filled arrowhead, font setup and the glyph
check. Good drafting practice only; no standard is claimed or printed.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from fontTools.ttLib import TTCollection, TTFont
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.patches import Polygon

log = logging.getLogger("draft_style")

# ---- fonts -----------------------------------------------------------------
FONT_DIR = Path("/Users/chloekang/Library/Fonts")
FONT_PATHS = [FONT_DIR / "IBMPlexSansKR-Regular.otf", FONT_DIR / "IBMPlexSansKR-Bold.otf"]
MONO_FILE = Path("/System/Library/Fonts/Menlo.ttc")
SANS, MONO = "IBM Plex Sans KR", "Menlo"

# ---- colour: ink and greys carry no meaning; ACCENT only on computed results ----
INK, GREY, FAINT, ACCENT, BG = "#1A1A1A", "#6B6B6B", "#C9C9C9", "#5F5C8F", "#FFFFFF"

# ---- stepped line weights, mm -> pt (1 mm = 2.835 pt) ----------------------------
MM_TO_PT = 2.835
STEPS_MM = (0.13, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0)
W013, W018, W025, W035, W050, W070, W100 = (round(s * MM_TO_PT, 3) for s in STEPS_MM)

# ---- dash patterns in points (rcParams lines.scale_dashes is False) ---------------
DASH = (0, (4.0, 2.0))
HIDDEN = (0, (3.5, 1.8))
CHAIN = (0, (9.0, 2.5, 1.5, 2.5))
CHAIN_FINE = (0, (6.0, 2.0, 1.2, 2.0))

# ---- one arrowhead: filled triangle, length and half width in points --------------
ARROW_L, ARROW_HW = 6.0, 2.1


def setup_fonts() -> None:
    """Register fonts and fix rcParams.

    Raises:
        FileNotFoundError: if a required font file is missing.
    """
    for p in [*FONT_PATHS, MONO_FILE]:
        if not p.is_file():
            raise FileNotFoundError(p)
        font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": SANS,
        "axes.unicode_minus": False,
        "lines.scale_dashes": False,
        "text.usetex": False,
    })


def arrowhead(ax: Axes, tip: tuple[float, float], direction: tuple[float, float],
              ppu: float = 1.0, color: str = INK, z: float = 6) -> None:
    """Draw the single filled arrowhead style.

    Args:
        ax: axes whose data units are equal on x and y.
        tip: arrow tip in data units.
        direction: unit-ish vector the arrow points along.
        ppu: points per data unit (1.0 when the axes is drawn in points).
        color: fill colour.
        z: zorder.
    """
    dx, dy = direction
    n = (dx * dx + dy * dy) ** 0.5
    dx, dy = dx / n, dy / n
    length, hw = ARROW_L / ppu, ARROW_HW / ppu
    bx, by = tip[0] - dx * length, tip[1] - dy * length
    pts = [tip, (bx - dy * hw, by + dx * hw), (bx + dy * hw, by - dx * hw)]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec=color, lw=0.0, joinstyle="miter", zorder=z))


def route(ax: Axes, pts: list[tuple[float, float]], lw: float, color: str = INK,
          ls: object = "-", arrow: bool = True, ppu: float = 1.0, z: float = 4) -> None:
    """Right-angle polyline with an optional filled arrowhead on the last segment.

    Args:
        ax: target axes.
        pts: vertices in data units; every segment must be horizontal or vertical.
        lw: line width, pt.
        color: colour.
        ls: line style.
        arrow: put the arrowhead at the last vertex.
        ppu: points per data unit.
        z: zorder.

    Raises:
        ValueError: on a diagonal segment or fewer than two points.
    """
    if len(pts) < 2:
        raise ValueError("need two points")
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if abs(x0 - x1) > 1e-9 and abs(y0 - y1) > 1e-9:
            raise ValueError(f"diagonal segment {(x0, y0)} -> {(x1, y1)}")
    pl = list(pts)
    if arrow:
        (x0, y0), (x1, y1) = pl[-2], pl[-1]
        d = ((x1 - x0), (y1 - y0))
        n = (d[0] ** 2 + d[1] ** 2) ** 0.5
        back = ARROW_L / ppu * 0.9
        pl[-1] = (x1 - d[0] / n * back, y1 - d[1] / n * back)
        arrowhead(ax, (x1, y1), d, ppu, color, z + 1)
    ax.plot([p[0] for p in pl], [p[1] for p in pl], color=color, lw=lw, ls=ls,
            solid_capstyle="butt", dash_capstyle="butt", solid_joinstyle="miter", zorder=z)


def dot(ax: Axes, x: float, y: float, ms: float = 3.4, color: str = INK, z: float = 7) -> None:
    """Junction dot."""
    ax.plot([x], [y], marker="o", ms=ms, mfc=color, mec=color, mew=0, ls="none", zorder=z)


def verify_glyphs(fig: plt.Figure) -> int:
    """Fail loudly when a drawn character is missing from its font, or mathtext appears.

    Args:
        fig: finished figure.

    Returns:
        Number of distinct characters checked.

    Raises:
        RuntimeError: on mathtext, Greek, or a missing glyph.
    """
    sans: set[str] = set()
    mono: set[str] = set()
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if not s:
            continue
        if "$" in s:
            raise RuntimeError(f"mathtext in {s!r}")
        if any(0x0370 <= ord(c) <= 0x03FF for c in s):
            raise RuntimeError(f"Greek in {s!r}")
        (mono if t.get_family()[0] == MONO else sans).update(s)
    sans -= {"\n", " "}
    mono -= {"\n", " "}
    for p in FONT_PATHS:
        f = TTFont(str(p))
        cm = {k for tb in f["cmap"].tables for k in tb.cmap}
        f.close()
        miss = sorted(c for c in sans if ord(c) not in cm)
        if miss:
            raise RuntimeError(f"{p.name} missing {[(c, hex(ord(c))) for c in miss]}")
    men = next(f for f in TTCollection(str(MONO_FILE), lazy=True).fonts
               if f["name"].getDebugName(6).startswith("Menlo-Regular"))
    mc = {k for tb in men["cmap"].tables for k in tb.cmap}
    miss = sorted(c for c in mono if ord(c) not in mc)
    if miss:
        raise RuntimeError(f"Menlo missing {miss}")
    return len(sans | mono)
