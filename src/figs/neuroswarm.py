"""NeuroSwarm hardware figure, fourth version: the third version redrawn to drafting convention.

Same content and numbers as make_ns_closeup3.py (left untouched). What changes is the drawing:
stepped line weights, hatched sections (one hatch per material, legend keyed to balloons),
a cutting plane A-A on the isometric key view, filled dimension arrowheads of one size with text
above the line, centre lines on pin, hole and unit axes, non-crossing balloons of one size, a title
block with scale, unit note and status, and a third-angle projection symbol. These are drafting
habits applied as good practice, not a claim of conformity to any standard. The drafting
primitives are in draft_kit.py.

Replaces img/fig_ns_closeup.png. Style follows
img/fig_aegis.png (make_aegis_fig5.py): matplotlib patches only, greyscale plus one accent
(#5F5C8F) used on computed results, square hairline boxes, bold panel letters.

Tone pass (v5 wording): one neutral label per region, no disclaimers. Every dimension is read from ~/ventures/neuroswarm (read only) or
computed by its own code, and anything the repo does not define is drawn as undefined (undefined).

Panels
  a  one module, to scale. Body = Kelvin cell (truncated octahedron) on a BCC lattice of
      constant 4.0 mm, the module of docs/goal_hand.md, packaging.md, rigid_blocks.md. Wall
      0.4 mm measured along each hexagonal face normal, so the cavity is the cell scaled by
      1 - 0.4 / 1.732 = 0.769 (packaging.md H-P2); that gives 0.462 mm on square faces.
      Latch from packaging.md H-P2: 0.3 mm steel pin, 0.4 mm engagement, 0.8 mm long, centres
      0.4 mm either side of the face centre, BMX050 SMA coil of rest length e behind it, return
      spring. Pin and hole placement are computed with neuroswarm.hardware.kelvin_latch.
  b  assembly simulation, docs/alignment.md H-A4, re-run by scripts/run_assembly.py --rule wide.
  c  face-magnet pull against gap, recomputed here with Magpylib 5.2.3 (cubes, as
      sims/face_magnet_4mm.py) and the repo's charge model (D42-N52, neuroswarm.missions.magnets).
  d  8 mm unit: antenna fit, power model (neuroswarm.power.budget); 4 mm hand: bus feed
      (docs/data/goal_hand.json, goal_hand_g7.json).

Run (needs matplotlib, fontTools, Magpylib, scipy; the repo's nsim env has them):
    PYTHONPATH=~/ventures/neuroswarm/src /opt/miniconda3/envs/nsim/bin/python \
        make_ns_closeup4.py --assembly <record from scripts/run_assembly.py --rule wide>
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Sequence

sys.dont_write_bytecode = True      # the repo is read only: never leave __pycache__ in it

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_kit as dk  # noqa: E402
import numpy as np  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

log = logging.getLogger("make_ns_closeup4")

# ---- files ----------------------------------------------------------------
REPO: Final = Path("/Users/chloekang/ventures/neuroswarm")
# This file is named neuroswarm.py, so the repo package must come first on the path or `import neuroswarm`
# would resolve to this script.
sys.path.insert(0, str(REPO / "src"))
OUT: Final = Path("/Users/chloekang/dayeon603-pixel.github.io/img/fig_ns_closeup.png")
CELLS: Final = REPO / "docs/goal/hand2_cells.json"
REC_GOAL_HAND: Final = REPO / "docs/data/goal_hand.json"
REC_G7: Final = REPO / "docs/data/goal_hand_g7.json"
REC_R5: Final = REPO / "docs/data/magnet_h_r5.json"
REC_A1: Final = REPO / "docs/data/alignment_h_a1.json"
REC_GAP: Final = REPO / "docs/data/magnet_gap.json"
FONT_PATHS: Final = tuple(
    f"/Users/chloekang/Library/Fonts/IBMPlexSansKR-{w}.otf" for w in ("Regular", "Bold"))

# ---- style (the deck's fig_aegis) -------------------------------------------
INK, DARK, GREY, MID, LIGHT = "#222222", "#4A4846", "#8A8784", "#BDBBB8", "#E4E2DF"
ACCENT: Final = "#5F5C8F"
ACCENT_TINT: Final = "#DEDDEC"      # the accent at about 20 percent, for the sim colour ramp
WHITE: Final = "#FFFFFF"
DPI: Final = 300
W_IN, H_IN = 11.0, 4.95             # 3300 x 1485 px, 2.22 : 1
LW: Final = dk.W050                 # visible outline (0.5 mm)
LW_M: Final = dk.W035               # internal visible edges (0.35 mm)
LW_H: Final = dk.W018               # dimensions, extension lines, leaders, centre lines (0.18 mm)
LW_HATCH: Final = dk.W013           # section hatching (0.13 mm)
LW_AX: Final = dk.W025              # plot axes, hidden lines, break lines (0.25 mm)
BALLOON_R: Final = 0.095            # one circle size for every balloon on the sheet
HATCH_PETG: Final = (45.0, 0.030)   # angle deg, spacing in: identical for the wall in every view
HATCH_STEEL: Final = (135.0, 0.020)  # pin, same everywhere
FS: Final = 7.5                     # body
FS_S: Final = 7.0                   # smallest type anywhere
FS_TITLE: Final = 9.0
FS_LETTER: Final = 13.0
DASH: Final = dk.HIDDEN
CHAIN: Final = dk.CHAIN

# ---- geometry, mm, all from the repo ------------------------------------------
LATTICE: Final = 4.0            # docs/goal_hand.md: BCC lattice constant of the render hand
WALL_HEX: Final = 0.4           # docs/power_budget.md shell, packaging.md H-P2 wall
HEX_DIST: Final = LATTICE * math.sqrt(3.0) / 4.0        # centre to hexagonal face, 1.732
SCALE_IN: Final = 1.0 - WALL_HEX / HEX_DIST             # 0.769, packaging.md line 80-81
PIN_D: Final = 0.30             # packaging.md H-P2
ENGAGE: Final = 0.40            # e, H-P2: the wall
PIN_LEN: Final = 2.0 * ENGAGE
PIN_OFF: Final = 0.40           # pin and hole centres either side of the face centre
COIL_OD: Final = 0.20           # BMX050 helix O.D., packaging.md line 76-77
SPRING_ENV_R: Final = 0.18      # H-P2 envelope radius
ANCHOR: Final = 0.08
MAGNET_SIDE: Final = 0.50       # rigid_blocks.md H-R5: largest cube between the pins
MCU_DIM: Final = (1.37, 0.86, 0.35)     # docs/module_feasibility.md
FREE_SPHERE_R: Final = 0.54     # packaging.md line 124-126, diagnostic
SECTION_Y: Final = -PIN_OFF     # section plane through the pin axes of the +x and -z faces
ANTENNA: Final = (8.0, 2.0, 2.0)        # Taoglas LA.02, docs/power_budget.md line 34
UNIT_EDGE: Final = 8.0          # docs/sprint.md
CELL_DIM: Final = (4.4, 3.0, 1.1)       # TDK CeraCharge 1812, docs/power_budget.md
CELL_MWH_UAH: Final = 100.0     # 100 uAh at 1.5 V
CELL_V: Final = 1.5


# ---- small helpers ---------------------------------------------------------------
def setup_fonts() -> None:
    """Register IBM Plex Sans KR and set matplotlib defaults."""
    for p in FONT_PATHS:
        font_manager.fontManager.addfont(p)
    plt.rcParams.update({
        "font.family": "IBM Plex Sans KR", "axes.unicode_minus": False, "axes.linewidth": LW_AX,
        "xtick.major.width": LW_AX, "ytick.major.width": LW_AX, "xtick.direction": "out",
        "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "font.size": FS, "svg.fonttype": "none",
    })
    dk.setup_kit()


def verify_glyphs(fig: plt.Figure) -> int:
    """Every character drawn must exist in both OTFs, or a fallback font is pulled in.

    Raises:
        RuntimeError: On mathtext or a glyph missing from either font.
    """
    drawn: set[str] = set()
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


Pt = tuple[float, float]


class Sheet:
    """Drawing helpers on a canvas whose data units are inches."""

    def __init__(self, ax: plt.Axes) -> None:
        self.ax = ax

    def seg(self, pts: Sequence[Pt], *, lw: float = LW_H, color: str = INK, z: float = 3.0,
            ls: object = "-") -> None:
        dk.line(self.ax, pts, lw=lw, color=color, z=z, ls=ls)

    def txt(self, x: float, y: float, s: str, *, fs: float = FS, ha: str = "left",
            va: str = "center_baseline", color: str = INK, bold: bool = False, rot: float = 0.0,
            z: float = 9.0) -> None:
        self.ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, rotation=rot, zorder=z,
                     fontweight="bold" if bold else "normal")

    def kit_text(self, x: float, y: float, s: str, size: float = FS_S, ha: str = "left",
                 va: str = "center", color: str = INK, bold: bool = False, rot: float = 0.0,
                 bg: bool = False) -> None:
        """Text callback for draft_kit (baseline or centre anchored)."""
        kw: dict[str, object] = {}
        if bg:
            kw["bbox"] = dict(fc=WHITE, ec="none", pad=0.6)
        self.ax.text(x, y, s, ha=ha, va="baseline" if va == "baseline" else "center_baseline",
                     fontsize=size, color=color, rotation=rot, rotation_mode="anchor", zorder=9.0,
                     fontweight="bold" if bold else "normal", **kw)

    def arrow(self, p0: Pt, p1: Pt, style: str = "-|>", color: str = INK) -> None:
        """Line with filled arrowhead(s) of the common size; ``<|-|>`` heads both ends."""
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        d = math.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        a = (p0[0] + (ux * dk.ARROW_LEN_IN if style.startswith("<") else 0.0),
             p0[1] + (uy * dk.ARROW_LEN_IN if style.startswith("<") else 0.0))
        b = (p1[0] - ux * dk.ARROW_LEN_IN, p1[1] - uy * dk.ARROW_LEN_IN)
        dk.line(self.ax, [a, b], lw=LW_M, color=color, z=6)
        dk.arrowhead(self.ax, p1, (ux, uy), color)
        if style.startswith("<"):
            dk.arrowhead(self.ax, p0, (-ux, -uy), color)

    def rect(self, x: float, y: float, w: float, h: float, *, fc: str = "none",
             ec: str = INK, lw: float = LW, z: float = 3.0, ls: object = "-") -> None:
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))

    def poly(self, pts: Sequence[Pt], *, fc: str = "none", ec: str = INK, lw: float = LW,
             z: float = 3.0, ls: object = "-") -> None:
        self.ax.add_patch(Polygon(list(pts), closed=True, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))

    def dim_h(self, x0: float, x1: float, y: float, ext_from: float, text: str, *,
              fs: float = FS_S, color: str = INK) -> None:
        """Horizontal dimension: extension lines with gap and overshoot, filled arrowheads, text
        above the line."""
        dk.dim_h(self.ax, self.kit_text, x0, x1, y, ext_from, text, size=fs, color=color)

    def dim_v(self, y0: float, y1: float, x: float, ext_from: float, text: str, *,
              fs: float = FS_S) -> None:
        """Vertical dimension, text beside the line reading from the right."""
        dk.dim_v(self.ax, self.kit_text, y0, y1, x, ext_from, text, size=fs)

    def balloon(self, n: int, at: Pt, centre: Pt, end: str = "dot") -> None:
        """Item balloon (one radius everywhere): leader to a dot inside an outline or an
        arrowhead on an edge."""
        dk.balloon(self.ax, centre, at, n, BALLOON_R, FS_S, end=end)

    def scale_bar(self, x: float, y: float, mm: float, s_in_per_mm: float, label: str, *,
                  ticks: int = 2, zero: bool = True) -> None:
        """Alternating-segment scale bar, ``mm`` long, left end at (x, y)."""
        seg_w = mm * s_in_per_mm / ticks
        for i in range(ticks):
            self.rect(x + i * seg_w, y, seg_w, 0.04, fc=INK if i % 2 == 0 else WHITE, lw=LW_M,
                      z=4)
        if zero:
            self.txt(x, y - 0.045, "0", ha="center", va="top", fs=FS_S)
            self.txt(x + mm * s_in_per_mm, y - 0.045, label, ha="center", va="top", fs=FS_S)
        else:
            self.txt(x + mm * s_in_per_mm / 2.0, y - 0.045, label, ha="center", va="top", fs=FS_S)


def measure(fig: plt.Figure, s: str, fs: float, bold: bool = False) -> float:
    """Rendered width of a string, inches."""
    t = fig.text(0, 0, s, fontsize=fs, fontweight="bold" if bold else "normal")
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return float(w)


# ---- Kelvin cell geometry ------------------------------------------------------------
def kelvin_vertices(a: float) -> np.ndarray:
    """The 24 vertices: all permutations of (0, +-a/4, +-a/2)."""
    pts: set[tuple[float, float, float]] = set()
    for perm in set(itertools.permutations((0.0, 1.0, 2.0))):
        for sx, sy, sz in itertools.product((-1.0, 1.0), repeat=3):
            v = (perm[0] * sx, perm[1] * sy, perm[2] * sz)
            pts.add((round(v[0] * a / 4.0, 9) + 0.0, round(v[1] * a / 4.0, 9) + 0.0,
                     round(v[2] * a / 4.0, 9) + 0.0))
    return np.array(sorted(pts))


def face_normals() -> list[np.ndarray]:
    """The 14 face normals, same order as neuroswarm.hardware.kelvin_latch.face_normals."""
    out: list[np.ndarray] = []
    for axis in range(3):
        for s in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = s
            out.append(n)
    for sx, sy, sz in itertools.product((-1.0, 1.0), repeat=3):
        out.append(np.array([sx, sy, sz]) / math.sqrt(3.0))
    return out


def is_north(n: np.ndarray) -> bool:
    """True when the face-centre magnet shows N outward (docs/alignment.md polarity rule)."""
    return tuple(n) > (0.0, 0.0, 0.0)


def face_polygon(verts: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Vertices of one face, ordered around its normal."""
    d = float(np.max(verts @ n))
    on = verts[np.abs(verts @ n - d) < 1e-6]
    c = on.mean(axis=0)
    ref = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    ref /= np.linalg.norm(ref)
    ref2 = np.cross(n, ref)
    ang = np.arctan2((on - c) @ ref2, (on - c) @ ref)
    return on[np.argsort(ang)]


def clip_halfplane(poly: list[Pt], nx: float, nz: float, d: float) -> list[Pt]:
    """Keep the part of a convex polygon with nx*x + nz*z <= d (Sutherland-Hodgman)."""
    out: list[Pt] = []
    for i, cur in enumerate(poly):
        nxt = poly[(i + 1) % len(poly)]
        fc = nx * cur[0] + nz * cur[1] - d
        fn = nx * nxt[0] + nz * nxt[1] - d
        if fc <= 0.0:
            out.append(cur)
        if (fc < 0.0 < fn) or (fn < 0.0 < fc):
            t = fc / (fc - fn)
            out.append((cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1])))
    return out


def section_polygon(k: float, y0: float, a: float = LATTICE, cx: float = 0.0) -> list[Pt]:
    """Section of the Kelvin cell scaled by k about its centre, plane y = y0, centre at (cx, 0).

    The cell is |x|,|y|,|z| <= a/2 and |x|+|y|+|z| <= 3a/4. Returned in (x, z), mm.
    """
    big = 3.0 * a
    poly: list[Pt] = [(-big, -big), (big, -big), (big, big), (-big, big)]
    h = a / 2.0 * k
    for nx, nz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        poly = clip_halfplane(poly, nx, nz, h)
    for sx, sy, sz in itertools.product((-1.0, 1.0), repeat=3):
        poly = clip_halfplane(poly, sx, sz, 3.0 * a / 4.0 * k - sy * y0)
    return [(x + cx, z) for x, z in poly]


@dataclass(frozen=True, slots=True)
class BodyNumbers:
    """Body dimensions computed from the Kelvin cell and the 0.4 mm wall."""

    volume_mm3: float
    cavity_volume_mm3: float
    wall_square_mm: float
    wall_hex_mm: float
    cavity_across_square_mm: float
    cavity_across_hex_mm: float
    face_edge_mm: float
    cell_longest_over_cavity: float


def body_numbers() -> BodyNumbers:
    """Volumes and wall thicknesses, derived, then checked against docs/module_feasibility.md."""
    vol = LATTICE**3 / 2.0                       # two cells per BCC lattice cube
    if abs(vol - 32.0) > 1e-9:
        raise RuntimeError(f"cell volume {vol} disagrees with module_feasibility.md (32 mm^3)")
    return BodyNumbers(
        volume_mm3=vol, cavity_volume_mm3=vol * SCALE_IN**3,
        wall_square_mm=LATTICE / 2.0 * (1.0 - SCALE_IN), wall_hex_mm=HEX_DIST * (1.0 - SCALE_IN),
        cavity_across_square_mm=LATTICE * SCALE_IN,
        cavity_across_hex_mm=2.0 * HEX_DIST * SCALE_IN,
        face_edge_mm=LATTICE / (2.0 * math.sqrt(2.0)),
        cell_longest_over_cavity=CELL_DIM[0] / (2.0 * HEX_DIST * SCALE_IN))


# ---- computed numbers --------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PowerNumbers:
    """Outputs of the repo's power model at 8 mm, plus the pieces that make up the draw."""

    mass_g: float
    stored_j: float
    runtime_s: float
    draw_mw: float
    motion_mw: float
    radio_mw: float
    mcu_mw: float
    sleep_mw: float
    cell_j: float
    cell_equiv: float
    storage_mm3: float
    sortie_m: float


SPEED_M_S: Final = 0.01     # docs/sprint.md: 1 cm/s, an assumption of the sprint study


def load_power(edge_mm: float = UNIT_EDGE) -> PowerNumbers:
    """Run neuroswarm.power.budget at one edge length (read only import), and decompose the draw."""
    from neuroswarm.power.budget import (  # noqa: PLC0415
        NRF52840, ActuationSpec, Architecture, StorageSpec, UnitSpec, evaluate, power_draw_w,
        select_cell, unit_mass_kg, usable_cell_volume_m3)

    unit = UnitSpec(edge_m=edge_mm * 1e-3)
    verdict = evaluate(Architecture.ONBOARD, unit, mission_s=3600.0)
    cell, extrapolated = select_cell(unit, StorageSpec())
    if cell is None or extrapolated:
        raise RuntimeError(f"no shipping cell at {edge_mm} mm")
    if verdict.rf_link:
        raise RuntimeError("model says an antenna fits; the figure says it does not")
    if not verdict.needs_buffer:
        raise RuntimeError("model says no hold-up buffer is needed; the figure says one is")
    act, elec = ActuationSpec(), NRF52840
    d = elec.listen_duty
    motion = act.duty * act.specific_power_w_per_kg * unit_mass_kg(unit)
    radio = d * elec.radio_listen_w
    mcu = d * elec.mcu_active_w
    sleep = (1.0 - d) * elec.sleep_w
    draw = power_draw_w(unit, elec, act)
    if abs(draw - (motion + radio + mcu + sleep)) > 1e-12:
        raise RuntimeError("draw decomposition does not add up")
    cell_j = CELL_MWH_UAH * 1e-6 * CELL_V * 3600.0
    return PowerNumbers(
        mass_g=unit_mass_kg(unit) * 1e3, stored_j=verdict.stored_j, runtime_s=verdict.runtime_s,
        draw_mw=draw * 1e3, motion_mw=motion * 1e3, radio_mw=radio * 1e3, mcu_mw=mcu * 1e3,
        sleep_mw=sleep * 1e3, cell_j=cell_j, cell_equiv=verdict.stored_j / cell_j,
        storage_mm3=usable_cell_volume_m3(unit) * 1e9,
        sortie_m=verdict.runtime_s * SPEED_M_S)


@dataclass(frozen=True, slots=True)
class HandPower:
    """Bus-fed power of the 4 mm hand, from the repo's run records."""

    watts: float
    modules: int
    worst_drop_v: float
    hop_ohm: float


def load_hand_power(n_modules: int) -> HandPower:
    """H-G1 bus-data power and H-G7 worst voltage drop, read from the run records."""
    g1 = json.loads(REC_GOAL_HAND.read_text())["H-G1"]["bus_data"]["power_w"]
    g7 = json.loads(REC_G7.read_text())
    if min(g7["bus_single_feed_powered"]) != n_modules:
        raise RuntimeError("a single feed no longer powers every module in the record")
    return HandPower(watts=float(g1), modules=n_modules,
                     worst_drop_v=float(max(g7["bus_single_feed_drop_v"])),
                     hop_ohm=float(g7["hop_ohm"]))


@dataclass(frozen=True, slots=True)
class ForceCurves:
    """Computed pull force against gap for the three magnet sizes in the repo."""

    gaps_mm: np.ndarray
    cube05_n: np.ndarray
    cube10_n: np.ndarray
    d42_n: np.ndarray
    d42_at_0p8: float
    cube05_at_0p025: float
    needed_n: float
    cube10_at_0p05: float
    cube10_at_0p2: float


CUBE_BR_T: Final = 1.30             # docs/alignment.md, rigid_blocks.md H-R5
D42_SURFACE_T: Final = 0.5233       # K&J D42-N52 surface field, docs/magnet_gap.md line 19-21
NEEDED_PER_FACE_N: Final = 0.31     # docs/rigid_blocks.md H-R5, worst face


def cube_pull_n(side_mm: float, gap_mm: float, mesh: int = 1000) -> float:
    """Pull between two coaxial cubes, as sims/face_magnet_4mm.py."""
    import magpylib as magpy  # noqa: PLC0415

    s, g = side_mm * 1e-3, gap_mm * 1e-3
    lower = magpy.magnet.Cuboid(polarization=(0, 0, CUBE_BR_T), dimension=(s,) * 3,
                                position=(0, 0, -s / 2))
    upper = magpy.magnet.Cuboid(polarization=(0, 0, CUBE_BR_T), dimension=(s,) * 3,
                                position=(0, 0, g + s / 2))
    upper.meshing = mesh
    f, _ = magpy.getFT(lower, upper)
    return float(-np.asarray(f).ravel()[2])


def compute_forces() -> ForceCurves:
    """Recompute the pull curves and gate them against the repo's records.

    Raises:
        RuntimeError: When a recomputed value leaves 1 percent of the repo's own record.
    """
    from neuroswarm.missions.magnets import (  # noqa: PLC0415
        D42_N52, br_from_surface_field, magnet_pull_n)

    gaps = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2])
    c05 = np.array([cube_pull_n(0.5, g) for g in gaps])
    c10 = np.array([cube_pull_n(1.0, g) for g in gaps])
    br = br_from_surface_field(D42_SURFACE_T, D42_N52)
    d42 = np.array([magnet_pull_n(D42_N52, g * 1e-3, br) for g in gaps])

    r5 = json.loads(REC_R5.read_text())
    a1 = json.loads(REC_A1.read_text())
    gap_rec = json.loads(REC_GAP.read_text())
    ref05 = r5["gap_mm_for_0.5mm_n"]["0.025"]
    got05 = cube_pull_n(0.5, 0.025)
    got10_05 = cube_pull_n(1.0, 0.05)
    got10_20 = cube_pull_n(1.0, 0.2)
    got_d42 = magnet_pull_n(D42_N52, 0.8e-3, br)
    checks = {
        "0.5 mm cube at 0.025 mm vs magnet_h_r5.json": (got05, ref05),
        "1 mm cube at 0.05 mm vs gate 0.418 N in magnet_h_r5.json": (
            got10_05, r5["gate_1mm_0.05mm_n"]),
        "D42 pair at 0.8 mm vs 8.9 N in magnet_gap.md table": (got_d42, 8.9),
    }
    for name, (got, ref) in checks.items():
        if abs(got / ref - 1.0) > 0.01:
            raise RuntimeError(f"{name}: {got:.4f} against {ref:.4f}")
        log.info("check ok: %s  %.4f vs %.4f", name, got, ref)
    log.info("1 mm cube at 0.2 mm: %.4f N (docs/alignment.md: 0.248)", got10_20)
    if abs(got10_20 / 0.248 - 1.0) > 0.02:
        raise RuntimeError("1 mm cube at 0.2 mm no longer matches docs/alignment.md")
    del a1, gap_rec
    return ForceCurves(gaps, c05, c10, d42, got_d42, got05, NEEDED_PER_FACE_N, got10_05,
                       got10_20)




# ---- panel a: the module -----------------------------------------------------------------
FRAME: Final = (0.06, 0.40, 5.22, 4.18)     # x, y, w, h of the drawing sheet frame
SEC_S: Final = 0.45                         # inches per mm, section view
SEC_C: Final = (3.02, 3.24)                 # canvas position of the module centre, section
OUT_C: Final = (0.92, 3.80)                 # outline view centre
OUT_S: Final = 0.24                         # inches per mm, outline view
FACE_C: Final = (0.92, 2.46)                # face view centre
FACE_S: Final = 0.40                        # inches per mm, face view


def ring_patch(sh: Sheet, outer: list[Pt], inner: list[Pt], *, hatch: tuple[float, float],
               color: str = INK, z: float = 2.0) -> None:
    """Hatched ring between two polygons (canvas inches): thin lines at the part's angle."""
    dk.hatch_region(sh.ax, outer, [inner], angle_deg=hatch[0], spacing_in=hatch[1], color=color,
                    lw=LW_HATCH, z=z)


def circle_pts(c: Pt, r: float, n: int = 48) -> list[Pt]:
    """Polygon approximating a circle."""
    return [(c[0] + r * math.cos(2 * math.pi * k / n), c[1] + r * math.sin(2 * math.pi * k / n))
            for k in range(n)]


def zigzag(p0: Pt, p1: Pt, amp: float, turns: int) -> list[Pt]:
    """A coil drawn as a sine between two points (canvas inches)."""
    n = 16 * turns
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    nx, ny = -dy / length, dx / length
    out: list[Pt] = []
    for i in range(n + 1):
        w = amp * math.sin(2.0 * math.pi * turns * i / n)
        out.append((p0[0] + dx * i / n + nx * w, p0[1] + dy * i / n + ny * w))
    return out


def draw_outline_view(sh: Sheet) -> None:
    """Isometric key view of the 14-face body, with the cutting plane A-A at y = SECTION_Y.

    Faces are shaded by the polarity of their magnet (meaning, not material). The plane trace runs
    along x through the middle of the body, thin chain with heavy ends and arrows pointing the way
    the section is looked at (+y, keeping the material with y above the plane).
    """
    verts = kelvin_vertices(LATTICE)
    az, el = math.radians(38.0), math.radians(24.0)
    cam = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.cross([0.0, 0.0, 1.0], cam)
    right /= np.linalg.norm(right)
    up = np.cross(cam, right)

    def proj(p: np.ndarray) -> Pt:
        return (OUT_C[0] + float(p @ right) * OUT_S, OUT_C[1] + float(p @ up) * OUT_S)

    for n in face_normals():
        if float(n @ cam) <= 1e-9:
            continue
        sh.poly([proj(v) for v in face_polygon(verts, n)], fc=LIGHT if is_north(n) else WHITE,
                ec=INK, lw=LW, z=3.0)
    ext = 2.9
    p0 = proj(np.array([-ext, SECTION_Y, 0.0]))
    p1 = proj(np.array([ext, SECTION_Y, 0.0]))
    vy = (float(right[1]), float(up[1]))
    nrm = math.hypot(*vy)
    dk.cutting_plane(sh.ax, sh.kit_text, p0, p1, (vy[0] / nrm, vy[1] / nrm), "A", size=FS_S,
                     end_len=0.12, arrow_len=0.20)


def draw_face_detail(sh: Sheet, nums: BodyNumbers) -> None:
    """Looking at one square face, true scale. Axes are y (right) and z (up) of the cell."""
    cx, cy = FACE_C
    s = FACE_S
    sh.poly([(cx + dy * s, cy + dz * s) for dy, dz in ((-1, 0), (0, 1), (1, 0), (0, -1))],
            fc=WHITE, ec=INK, lw=LW, z=3.0)
    pin = (cx - PIN_OFF * s, cy)         # kelvin_latch.pin_and_hole for the +x face
    hole = (cx + PIN_OFF * s, cy)
    dk.hatch_region(sh.ax, circle_pts(pin, PIN_D / 2 * s), angle_deg=HATCH_STEEL[0],
                    spacing_in=HATCH_STEEL[1], lw=LW_HATCH, z=4.0)
    sh.ax.add_patch(Circle(pin, PIN_D / 2 * s, fc="none", ec=INK, lw=LW_M, zorder=4.2))
    sh.ax.add_patch(Circle(hole, PIN_D / 2 * s, fc=WHITE, ec=INK, lw=LW_AX, zorder=4, ls=DASH))
    m = MAGNET_SIDE * s
    sh.rect(cx - m / 2, cy - m / 2, m, m, fc=LIGHT, ec=INK, lw=LW_M, z=3.8)
    # centre lines: the face axes, and the pin and hole axes
    sh.seg([(cx - 1.05 * s, cy), (cx + 1.05 * s, cy)], ls=CHAIN, z=5.0)
    sh.seg([(cx, cy - 1.05 * s), (cx, cy + 1.05 * s)], ls=CHAIN, z=5.0)
    for px in (pin[0], hole[0]):
        sh.seg([(px, cy - 0.26 * s), (px, cy + 0.26 * s)], ls=CHAIN, z=5.0)
    sh.dim_h(pin[0], hole[0], cy - 1.0 * s - 0.20, cy - 0.20 * s, f"{2 * PIN_OFF:.2f}")
    sh.txt(cx + 0.5 * s + 0.08, cy + 0.5 * s + 0.06, f"edge {nums.face_edge_mm:.2f}", fs=FS_S)
    sh.seg([(cx - 1.0 * s - 0.20, cy), (pin[0] - PIN_D / 2 * s, cy)], lw=LW_H, z=4)
    sh.txt(cx - 1.0 * s - 0.22, cy, "pin", ha="right", fs=FS_S)
    sh.seg([(hole[0] + PIN_D / 2 * s, cy), (cx + 1.0 * s + 0.20, cy)], lw=LW_H, z=4)
    sh.txt(cx + 1.0 * s + 0.22, cy, "hole", fs=FS_S)
    sh.kit_text(cx, cy + 0.50 * s + 0.07, "magnet", size=FS_S, ha="center", va="center", bg=True)
    sh.scale_bar(cx + 0.46, cy - 0.85 * s - 0.04, 0.5, s, "0.5 mm", ticks=1, zero=False)


def clip_to_x(poly: list[Pt], xmax: float) -> list[Pt]:
    """Cut a polygon (x, z in mm) at x <= xmax."""
    return clip_halfplane(poly, 1.0, 0.0, xmax)


def _ccw(a: Pt, b: Pt, c: Pt) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(a: tuple[Pt, Pt], b: tuple[Pt, Pt]) -> bool:
    """True when two segments properly intersect."""
    d1, d2 = _ccw(*a, b[0]), _ccw(*a, b[1])
    d3, d4 = _ccw(*b, a[0]), _ccw(*b, a[1])
    return d1 * d2 < 0.0 and d3 * d4 < 0.0


def point_seg_dist(p: Pt, a: Pt, b: Pt) -> float:
    """Distance from p to the segment ab."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def assign_slots(targets: dict[int, Pt], slots: list[Pt], fixed: dict[int, Pt]
                 ) -> dict[int, Pt]:
    """Pick the balloon-to-slot assignment with no crossing leaders.

    Every permutation is scored: leader crossings and leaders running through another balloon's
    circle are hard failures; a leader grazing another leader's target costs a little; then total
    leader length breaks ties.

    Raises:
        RuntimeError: When every assignment has a crossing or a leader through a balloon.
    """
    ids = [n for n in sorted(targets) if n not in fixed]
    best: tuple[float, dict[int, Pt]] | None = None
    for perm in itertools.permutations(range(len(slots)), len(ids)):
        place = {n: slots[k] for n, k in zip(ids, perm)}
        place.update(fixed)
        legs = {n: (place[n], targets[n]) for n in place}
        keys = sorted(legs)
        hard, soft = 0, 0.0
        for i, ni in enumerate(keys):
            soft += math.dist(*legs[ni])
            for nj in keys[i + 1:]:
                if segments_cross(legs[ni], legs[nj]):
                    hard += 1
            for nj in keys:
                if nj == ni:
                    continue
                if point_seg_dist(place[nj], *legs[ni]) < BALLOON_R + 0.03:
                    hard += 1
                if point_seg_dist(targets[nj], *legs[ni]) < 0.035:
                    soft += 5.0
        score = hard * 1000.0 + soft
        if best is None or score < best[0]:
            best = (score, place)
    if best is None or best[0] >= 1000.0:
        raise RuntimeError("no crossing-free balloon layout")
    return best[1]


def draw_section(sh: Sheet, nums: BodyNumbers) -> dict[str, Pt]:
    """Section A-A (plane y = SECTION_Y) through the pin axes of the +x face and the -z face.

    Hatching: PETG wall 45 degrees, steel pin 135 degrees, neighbour wall the PETG hatch in grey.
    The face magnets sit at y = 0, behind the cut plane, so they are drawn as hidden lines and are
    not hatched. Air (cavity, receiving holes) is left white.

    Returns anchor points (canvas inches) used by the balloons.
    """
    ox, oz = SEC_C
    s = SEC_S

    def cv(x: float, z: float) -> Pt:
        return (ox + x * s, oz + z * s)

    outer = [cv(*p) for p in section_polygon(1.0, SECTION_Y)]
    inner = [cv(*p) for p in section_polygon(SCALE_IN, SECTION_Y)]
    ring_patch(sh, outer, inner, hatch=HATCH_PETG)
    sh.poly(outer, lw=LW, z=2.6)
    sh.poly(inner, lw=LW, z=2.6)

    cut = 2.85          # the neighbour is broken off here, only its wall matters
    n_outer = [cv(*p) for p in clip_to_x(section_polygon(1.0, SECTION_Y, cx=LATTICE), cut)]
    n_inner = [cv(*p) for p in clip_to_x(section_polygon(SCALE_IN, SECTION_Y, cx=LATTICE), cut)]
    ring_patch(sh, n_outer, n_inner, hatch=HATCH_PETG, color=GREY)
    sh.seg(n_outer + [n_outer[0]], color=GREY, lw=LW, z=2.6)

    e, r = ENGAGE, PIN_D / 2.0

    def steel(x: float, z: float, w: float, h: float) -> None:
        """Cut pin: steel hatch inside a visible outline (x, z, size in mm)."""
        x0, y0 = cv(x, z)
        dk.hatch_region(sh.ax, dk.rect_pts(x0, y0, w * s, h * s), angle_deg=HATCH_STEEL[0],
                        spacing_in=HATCH_STEEL[1], lw=LW_HATCH, z=3.9)
        sh.rect(x0, y0, w * s, h * s, ec=INK, lw=LW_M, z=4.1)

    sh.rect(*cv(2.0, -r), e * s, PIN_D * s, fc=WHITE, ec=GREY, lw=LW_M, z=2.7)   # neighbour hole
    # +x face, locked: pin spans depth -e..e, coil e..3e (stretched by the spring), anchor
    steel(2.0 - e, -r, 2 * e, PIN_D)
    cx0, cx1 = 2.0 - 3.0 * e, 2.0 - e
    sh.seg(zigzag(cv(cx1, 0.0), cv(cx0, 0.0), COIL_OD / 2 * s, 7), lw=LW_M, z=4)
    sh.rect(*cv(cx0 - ANCHOR, -SPRING_ENV_R), ANCHOR * s, 2 * SPRING_ENV_R * s, fc=INK, ec=INK,
            lw=LW_H, z=4)
    sh.rect(*cv(cx0, -SPRING_ENV_R), (cx1 - cx0) * s, 2 * SPRING_ENV_R * s, ec=DARK, lw=LW_AX,
            z=3.5, ls=DASH)
    # -z face, released: pin spans depth 0..2e, coil 2e..3e (contracted by current)
    zf = -2.0
    steel(-r, zf, PIN_D, 2 * e)
    z1, z0 = zf + 2.0 * e, zf + 3.0 * e
    sh.seg(zigzag(cv(0.0, z1), cv(0.0, z0), COIL_OD / 2 * s, 3), lw=LW_M, z=4)
    sh.rect(*cv(-SPRING_ENV_R, z0), 2 * SPRING_ENV_R * s, ANCHOR * s, fc=INK, ec=INK, lw=LW_H,
            z=4)
    sh.rect(*cv(-SPRING_ENV_R, z1), 2 * SPRING_ENV_R * s, (z0 - z1) * s, ec=DARK, lw=LW_AX,
            z=3.5, ls=DASH)
    # receiving holes of the -x face and the +z face (depth e): air, white
    sh.rect(*cv(-2.0, -r), e * s, PIN_D * s, fc=WHITE, ec=INK, lw=LW_M, z=4)
    sh.rect(*cv(-r, 2.0 - e), PIN_D * s, e * s, fc=WHITE, ec=INK, lw=LW_M, z=4)
    # face magnets sit at y = 0, behind the cut plane: hidden lines, not hatched
    mg = MAGNET_SIDE
    for mx, mz in ((2.0 - mg, -mg / 2), (-2.0, -mg / 2), (-mg / 2, 2.0 - mg), (-mg / 2, -2.0)):
        sh.rect(*cv(mx, mz), mg * s, mg * s, ec=DARK, lw=LW_AX, z=3.6, ls=DASH)
    # controller package and the free sphere between the actuators (packaging.md, H-P2)
    sh.ax.add_patch(Circle(cv(0.0, 0.0), FREE_SPHERE_R * s, fc="none", ec=ACCENT, lw=LW_M,
                           zorder=3.6))
    sh.rect(*cv(-MCU_DIM[0] / 2, -MCU_DIM[1] / 2), MCU_DIM[0] * s, MCU_DIM[1] * s, ec=INK,
            lw=LW_AX, z=3.7, ls=DASH)
    # centre lines: pin axes of the +x / -x faces (z = 0) and the -z / +z faces (x = 0)
    sh.seg([cv(-2.35, 0.0), cv(2.75, 0.0)], ls=CHAIN, z=5.0)
    sh.seg([cv(0.0, -2.15), cv(0.0, 2.15)], ls=CHAIN, z=5.0)
    sh.kit_text(*cv(-0.75, 0.62), "cavity", size=FS_S, ha="center", va="center", color=DARK)

    half = nums.cavity_across_square_mm / 2.0
    top, bot = oz + 2.0 * s, oz - 2.0 * s
    sh.dim_h(ox - 2.0 * s, ox + 2.0 * s, top + 0.16, top, f"{LATTICE:.2f}")
    sh.dim_h(ox - half * s, ox + half * s, bot - 0.17, bot, f"{nums.cavity_across_square_mm:.2f}")
    sh.scale_bar(ox - 2.0 * s, bot - 0.44, 1.0, s, "1 mm", ticks=2)
    return {
        "wall": cv(-1.77, 0.30), "pin": cv(1.78, 0.0), "coil": cv(1.0, -0.12),
        "spring": cv(1.0, SPRING_ENV_R), "magnet": cv(mg / 2, 2.0 - mg / 2 + 0.1),
        "mcu": cv(MCU_DIM[0] / 2, -MCU_DIM[1] / 2), "nbr": cv(2.20, 0.50),
        "sphere": cv(FREE_SPHERE_R * 0.7071, -FREE_SPHERE_R * 0.7071),
        "pin_locked": cv(2.45, -0.15), "pin_released": cv(0.15, -1.6),
    }


LEGEND: Final = (
    (1, "Outer wall PETG · hex 0.40 / square 0.46", "petg"),
    (2, "Steel pin dia 0.30 x 0.8 · 1 pin+hole/face", "steel"),
    (3, "SMA coil BMX050 · 0.029 N · 40 mA", "coil"),
    (4, "Return spring 0.015 N (estimated)", "env"),
    (5, "Face magnet 0.5 mm cube · 1/face · hidden", "env"),
    (6, "Controller 1.37 x 0.86 x 0.35 · not fitted", "env"),
    (7, "Neighbour wall and receiving hole (depth 0.4)", "nbr"),
    (8, "Free-space sphere · radius 0.54 (diagnostic)", "sphere"),
)


def legend_swatch(sh: Sheet, kind: str, x: float, y: float) -> None:
    """Small key symbol for one parts-list row, drawn as in the views."""
    w, h = 0.22, 0.09
    box = dk.rect_pts(x, y - h / 2, w, h)
    if kind == "petg":
        dk.hatch_region(sh.ax, box, angle_deg=HATCH_PETG[0], spacing_in=HATCH_PETG[1], lw=LW_HATCH,
                        z=4.0)
        sh.rect(x, y - h / 2, w, h, ec=INK, lw=LW_M, z=4.2)
    elif kind == "nbr":
        dk.hatch_region(sh.ax, box, angle_deg=HATCH_PETG[0], spacing_in=HATCH_PETG[1], color=GREY,
                        lw=LW_HATCH, z=4.0)
        sh.rect(x, y - h / 2, w, h, ec=GREY, lw=LW_M, z=4.2)
    elif kind == "steel":
        dk.hatch_region(sh.ax, box, angle_deg=HATCH_STEEL[0], spacing_in=HATCH_STEEL[1],
                        lw=LW_HATCH, z=4.0)
        sh.rect(x, y - h / 2, w, h, ec=INK, lw=LW_M, z=4.2)
    elif kind == "env":
        sh.rect(x, y - h / 2, w, h, ec=DARK, lw=LW_AX, z=4.2, ls=DASH)
    elif kind == "coil":
        sh.seg(zigzag((x, y), (x + w, y), 0.035, 4), lw=LW_M, z=4.2)
    else:
        sh.ax.add_patch(Circle((x + w / 2, y), h / 2 + 0.01, fc="none", ec=ACCENT, lw=LW_M,
                               zorder=4.2))


def panel_module(fig: plt.Figure, sh: Sheet, nums: BodyNumbers) -> None:
    """Panel a: one module, to scale."""
    fx, fy, fw, fh = FRAME
    top = fy + fh
    head(sh, fx, 4.78, "a", "One module: structure · Kelvin cell 4 mm")
    sh.rect(fx, fy, fw, fh, lw=LW, z=1.0)
    sh.txt(fx + 0.10, top - 0.12, "Truncated octahedron · 14 faces · lattice 4.0 mm",
           fs=FS, bold=True)

    draw_outline_view(sh)
    # outline legend and scale bar
    sh.rect(0.20, 3.13, 0.12, 0.09, fc=LIGHT, lw=LW_M)
    sh.txt(0.37, 3.175, "N-pole faces 7", fs=FS_S)
    sh.rect(0.20, 2.98, 0.12, 0.09, fc=WHITE, lw=LW_M)
    sh.txt(0.37, 3.025, "S-pole faces 7", fs=FS_S)
    sh.scale_bar(1.20, 3.14, 1.0, OUT_S, "1 mm", ticks=1)
    draw_face_detail(sh, nums)

    pts = draw_section(sh, nums)
    ox, oz = SEC_C
    # section title, scale beside it
    sh.txt(ox + 0.85, top - 0.12, "Section A-A", fs=FS, bold=True)
    sh.txt(ox + 0.85 + measure(sh.ax.figure, "Section A-A", FS, True) + 0.12, top - 0.12,
           f"{SEC_S:g} in/mm", fs=FS_S)
    # balloons: wall on the left; the others on a column to the right, ordered so that no leader
    # crosses another
    col_x = ox + 2.85 * SEC_S + 0.34
    sh.balloon(1, pts["wall"], (ox - 2.0 * SEC_S - 0.34, oz + 0.55), "dot")
    keys = {2: ("pin", "dot"), 3: ("coil", "arrow"), 4: ("spring", "arrow"), 6: ("mcu", "arrow"),
            7: ("nbr", "dot"), 8: ("sphere", "arrow")}
    slots = [(col_x, 4.02 - 0.26 * k) for k in range(6)]
    fixed = {5: (ox + 1.20, top - 0.34)}
    all_t = {n: pts[k] for n, (k, _) in keys.items()}
    all_t[5] = pts["magnet"]
    place = assign_slots(all_t, slots, fixed)
    for n, (k, end) in keys.items():
        sh.balloon(n, pts[k], place[n], end)
    sh.balloon(5, pts["magnet"], place[5], "dot")
    sh.txt(ox + 1.15 * SEC_S, oz + 0.50 * SEC_S, "lock", ha="center", fs=FS_S, bold=True)
    sh.txt(ox - 0.30 * SEC_S, oz - 1.0 * SEC_S, "release", ha="right", fs=FS_S, bold=True)

    # parts list (balloon numbers in Menlo) with a key symbol for each part
    ly = 1.72
    colw = (fw - 0.2) / 2.0
    sh.seg([(fx, ly + 0.05), (fx + fw, ly + 0.05)], lw=LW_H, z=3)
    for i, (n, text, kind) in enumerate(LEGEND):
        c, row = divmod(i, 4)
        x = fx + 0.14 + c * colw
        y = ly - 0.07 - row * 0.155
        sh.ax.text(x + 0.04, y, str(n), fontsize=FS_S, family="Menlo", ha="center",
                   va="center_baseline", color=INK, zorder=8)
        legend_swatch(sh, kind, x + 0.14, y)
        sh.txt(x + 0.42, y, text, fs=FS)

    # title block, bottom right of the panel: title, scale, unit note, status, projection symbol
    tb_top = 1.04
    rh = 0.15
    x0, wtot = fx + 0.10, fw - 0.20
    rows = (("Title", "NeuroSwarm module, one unit", "A-A: y = -0.4 · dimensions in mm"),
            ("Scale", f"outline {OUT_S:g} · face {FACE_S:g} · section A-A {SEC_S:g} in/mm", ""),
            ("Undefined", "locomotion · contact position · hook structure · controller position · buffer capacitor", ""))
    w1 = max(measure(fig, r[0], FS) for r in rows) + 0.14
    for i in range(1, 4):
        sh.seg([(x0, tb_top - i * rh), (x0 + wtot, tb_top - i * rh)], lw=LW_M, z=5)
    sh.seg([(x0 + w1, tb_top), (x0 + w1, tb_top - 3 * rh)], lw=LW_M, z=5)
    sh.rect(x0, tb_top - 4 * rh, wtot, 4 * rh, lw=dk.W070, z=6)
    for i, (k, v, extra) in enumerate(rows):
        sh.txt(x0 + 0.06, tb_top - (i + 0.5) * rh, k, fs=FS, bold=True)
        sh.txt(x0 + w1 + 0.06, tb_top - (i + 0.5) * rh, v, fs=FS)
        if extra:
            sh.txt(x0 + wtot - 0.06, tb_top - (i + 0.5) * rh, extra, ha="right", fs=FS)
    sh.txt(x0 + 0.06, tb_top - 3.5 * rh,
           "Design drawing · dimensions from the repo and datasheets", fs=FS, bold=True)
    sym_h = 0.10
    sx = x0 + wtot - 0.06 - (sym_h + 0.07 + 1.5 * sym_h)
    sh.txt(sx - 0.08, tb_top - 3.5 * rh, "third-angle", ha="right", fs=FS_S)
    dk.third_angle_symbol(sh.ax, sx, tb_top - 3.5 * rh, sym_h)


def head(sh: Sheet, x: float, y: float, letter: str, title: str) -> None:
    """Bold panel letter and title."""
    sh.txt(x, y, letter, fs=FS_LETTER, bold=True, va="center")
    sh.txt(x + 0.30, y, title, fs=FS_TITLE, bold=True, va="center")


# ---- panel b: assembly simulation -----------------------------------------------------------
B_X, B_W = 5.52, 2.25
Z_LIM, X_LIM = (-70.0, 192.0), (-52.0, 92.0)
HAND_BOTTOM: Final = 2.84


def panel_sim(fig: plt.Figure, sh: Sheet, pts: np.ndarray, order: list[int], placed: int,
              total: int) -> None:
    """The hand on its side: horizontal = z (wrist to fingertips), vertical = x."""
    head(sh, B_X, 4.78, "b", "Assembly simulation")
    cmap = LinearSegmentedColormap.from_list("ns", [ACCENT_TINT, ACCENT])
    order_arr = np.asarray(order, dtype=int)
    step = np.full(total, -1, dtype=int)
    step[order_arr] = np.arange(order_arr.size) + 1
    stuck = step < 0
    frac = placed / total

    h_in = B_W * (X_LIM[1] - X_LIM[0]) / (Z_LIM[1] - Z_LIM[0])
    ax = fig.add_axes([B_X / W_IN, HAND_BOTTOM / H_IN, B_W / W_IN, h_in / H_IN])
    ax.scatter(pts[~stuck, 2], pts[~stuck, 0], c=step[~stuck], cmap=cmap, vmin=1, vmax=placed,
               s=2.6, linewidths=0, rasterized=True, zorder=2)
    ax.scatter(pts[stuck, 2], pts[stuck, 0], c=INK, s=2.8, linewidths=0, rasterized=True,
               zorder=3)
    ax.set_xlim(*Z_LIM)
    ax.set_ylim(*X_LIM)
    ax.set_aspect("equal")
    ax.axis("off")
    mm_in = B_W / (Z_LIM[1] - Z_LIM[0])

    sh.txt(B_X, 4.50, f"{total:,} modules · 4.0 mm lattice · assumed placed from outside", color=DARK)
    sh.txt(B_X, 4.34, f"Face interlock alone: {placed:,} / {total:,} seated ({frac * 100:.1f}%)",
           color=ACCENT, bold=True)
    sh.txt(B_X, 4.18, f"{total - placed:,} failed · palm and wrist as one block")

    wrist = pts[stuck][pts[stuck][:, 2] < 0]
    wz, wx = float(np.median(wrist[:, 2])), float(np.median(wrist[:, 0]))
    tx = B_X + (wz - Z_LIM[0]) * mm_in
    ty = HAND_BOTTOM + (wx - X_LIM[0]) * mm_in
    sh.seg([(B_X + 0.12, 4.11), (tx, ty + 0.02)], lw=LW_H, z=6)
    sh.ax.plot([tx], [ty + 0.02], marker="o", ms=2.0, color=INK, mew=0, zorder=7)

    cax = fig.add_axes([B_X / W_IN, 2.62 / H_IN, 1.35 / W_IN, 0.06 / H_IN])
    cb = fig.colorbar(ScalarMappable(Normalize(1, placed), cmap), cax=cax,
                      orientation="horizontal", ticks=[1, placed])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    cb.ax.tick_params(labelsize=FS_S, length=2.5, width=LW_AX, colors=INK, pad=1.5)
    cb.outline.set_linewidth(LW_AX)
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Assembly order (nth)", fontsize=FS_S, color=INK, labelpad=2)

    bar = 50.0
    x1 = B_X + B_W
    x0 = x1 - bar * mm_in
    sh.scale_bar(x0, 2.65, bar, mm_in, "50 mm", ticks=2)


# ---- panel c: face magnet pull ----------------------------------------------------------------
C_X: Final = 8.62
C_W: Final = 2.32


def panel_force(fig: plt.Figure, sh: Sheet, fc: ForceCurves) -> None:
    """Pull force against gap for the magnets in the repo, computed."""
    head(sh, C_X, 4.78, "c", "Face-magnet pull and latch")
    sh.txt(C_X, 4.46, "1 magnet per face · N/S pairs · attract", color=DARK)
    sh.txt(C_X, 4.30, "Lock: spring pushes pin into neighbour hole", color=DARK)
    sh.txt(C_X, 4.14, "Release at zero load: 40 mA · 1 s · 2.4 mJ", color=DARK)
    ax = fig.add_axes([(C_X + 0.42) / W_IN, 2.86 / H_IN, 1.84 / W_IN, 1.10 / H_IN])
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=FS_S, length=2.5, width=LW_AX, pad=1.5)
    ax.set_yscale("log")
    g = fc.gaps_mm
    ax.plot(g, fc.d42_n, color=GREY, lw=LW_M, ls=DASH)
    ax.plot(g, fc.cube10_n, color=GREY, lw=LW)
    ax.plot(g, fc.cube05_n, color=ACCENT, lw=dk.W070)
    ax.axhline(fc.needed_n, color=INK, lw=LW_H, ls=DASH)
    ax.plot([0.025], [fc.cube05_at_0p025], marker="o", ms=3.2, color=ACCENT, mew=0)
    ax.plot([0.8], [fc.d42_at_0p8], marker="o", ms=3.0, color=GREY, mew=0)
    ax.set_xlim(0.0, 1.2)
    ax.set_ylim(0.004, 40.0)
    ax.set_xticks([0.0, 0.4, 0.8, 1.2])
    ax.set_xticklabels(["0", "0.4", "0.8", "1.2"])
    ax.set_yticks([0.01, 0.1, 1.0, 10.0])
    ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xlabel("Gap (mm)", fontsize=FS_S, color=INK, labelpad=1.5)
    ax.set_ylabel("Pull force (N, log)", fontsize=FS_S, color=INK, labelpad=1.5)
    ax.text(1.19, 4.5, "50 mm face · cylinder 6.35 mm", fontsize=FS_S, color=GREY, ha="right",
            va="top")
    ax.text(0.80, fc.d42_at_0p8 * 1.25, f"{fc.d42_at_0p8:.1f}", fontsize=FS_S, color=GREY,
            ha="center", va="bottom")
    ax.text(1.19, 0.088, "1 mm cube (15 mm)", fontsize=FS_S, color=GREY, ha="right",
            va="bottom")
    ax.text(1.19, 0.0085, "0.5 mm cube (4 mm)", fontsize=FS_S, color=ACCENT, ha="right",
            va="bottom", fontweight="bold")
    ax.text(1.19, fc.needed_n * 1.2, f"needed per face {fc.needed_n:.2f}", fontsize=FS_S, color=INK,
            ha="right", va="bottom")
    ax.annotate(f"{fc.cube05_at_0p025:.3f}", xy=(0.025, fc.cube05_at_0p025), xytext=(0.17, 0.085),
                fontsize=FS_S, color=ACCENT, fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=LW_H))
    sh.txt(C_X, 2.40, "Calculated (Magpylib 5.2.3 · charge model)", fs=FS_S, color=GREY)
    sh.txt(C_X, 2.27, "At 4 mm: 1/3 of needed force (alignment only)", fs=FS_S, color=DARK)


# ---- panel d: antenna fit and energy ------------------------------------------------------------
D_X: Final = 5.52
PLAN_S: Final = 0.125            # inches per mm, plan view of the 8 mm unit
PLAN_LL: Final = (5.70, 0.74)    # lower-left of the 8 mm outline


def box(sh: Sheet, x: float, y: float, w: float, h: float, lines: Sequence[tuple[str, str, bool]]
        ) -> None:
    """Hairline box with centred text lines (text, colour, bold)."""
    sh.rect(x, y, w, h, lw=LW_M, z=3)
    n = len(lines)
    for i, (t, col, b) in enumerate(lines):
        sh.txt(x + w / 2, y + h / 2 + (n / 2 - i - 0.5) * 0.115, t, ha="center", fs=FS_S,
               color=col, bold=b)


def panel_energy(fig: plt.Figure, sh: Sheet, pw: PowerNumbers, hp: HandPower,
                 nums: BodyNumbers) -> None:
    """Antenna fit test and the energy path."""
    head(sh, D_X, 2.20, "d", "Communication and energy path")
    s = PLAN_S
    x0, y0 = PLAN_LL
    edge = UNIT_EDGE * s
    wall = WALL_HEX * s
    outer = [(x0, y0), (x0 + edge, y0), (x0 + edge, y0 + edge), (x0, y0 + edge)]
    inner = [(x0 + wall, y0 + wall), (x0 + edge - wall, y0 + wall),
             (x0 + edge - wall, y0 + edge - wall), (x0 + wall, y0 + edge - wall)]
    ring_patch(sh, outer, inner, hatch=HATCH_PETG)
    sh.poly(outer, lw=LW, z=2.6)
    sh.poly(inner, lw=LW, z=2.6)
    cxm, cym = x0 + edge / 2, y0 + edge / 2
    cw, ch = CELL_DIM[0] * s, CELL_DIM[1] * s
    sh.rect(cxm - cw / 2, cym - ch / 2 - 0.22, cw, ch, fc=WHITE, ec=INK, lw=LW_M, z=3)
    aw, ah = ANTENNA[0] * s, ANTENNA[1] * s
    sh.rect(cxm - aw / 2, cym - ah / 2 + 0.20, aw, ah, ec=INK, lw=LW_AX, z=4, ls=DASH)
    sh.seg([(cxm - aw / 2, cym + 0.20 - ah / 2), (cxm + aw / 2, cym + 0.20 + ah / 2)], lw=LW_H,
           z=4)
    sh.seg([(cxm - aw / 2, cym + 0.20 + ah / 2), (cxm + aw / 2, cym + 0.20 - ah / 2)], lw=LW_H,
           z=4)
    sh.dim_h(x0 + wall, x0 + edge - wall, y0 + edge + 0.12, y0 + edge, f"inner {UNIT_EDGE - 2 * WALL_HEX:.1f}")
    # centre lines of the square unit (symmetric feature)
    sh.seg([(cxm - edge / 2 - 0.05, cym), (cxm + edge / 2 + 0.05, cym)], ls=CHAIN, z=5.0)
    sh.seg([(cxm, cym - edge / 2 - 0.05), (cxm, cym + edge / 2 + 0.05)], ls=CHAIN, z=5.0)
    sh.dim_h(x0, x0 + edge, y0 - 0.22, y0, f"{ANTENNA[0]:.1f}")
    lx = x0 + edge + 0.10
    for i, (t, b) in enumerate((("Antenna", False), ("8.0 x 2.0 x 2.0", False),
                                ("longer than the interior", True), ("not fitted", True),
                                ("Chip cell", False), ("4.4 x 3.0 x 1.1", False),
                                ("cube = model envelope", False), ("body shape undefined", True))):
        sh.txt(lx, cym + 0.30 - i * 0.115 - (0.05 if i >= 4 else 0.0) - (0.05 if i >= 6 else 0.0),
               t, fs=FS_S, bold=b)
    sh.scale_bar(x0, y0 - 0.42, 2.0, s, "2 mm", ticks=2)

    # energy path, 8 mm unit
    ex, ew = 7.95, 10.94 - 7.95
    sh.txt(ex, 1.98, "8 mm body · power model (battery option)", fs=FS_S, bold=True)
    gap = 0.14
    bw = (ew - 2 * gap) / 3.0
    bxs = [ex + i * (bw + gap) for i in range(3)]
    ya, ha_ = 1.55, 0.30
    box(sh, bxs[0], ya, bw, ha_, [("Source · coin cell", INK, False), ("contact undefined", INK, False)])
    box(sh, bxs[1], ya, bw, ha_, [("Storage · chip cell", INK, False),
                                  (f"{pw.stored_j:.2f} J ({pw.cell_equiv:.0f} cells)", ACCENT, True)])
    box(sh, bxs[2], ya, bw, ha_, [("Load · motion, MCU", INK, False),
                                  (f"{pw.draw_mw:.2f} mW", ACCENT, True)])
    for i in range(2):
        sh.arrow((bxs[i] + bw, ya + ha_ / 2), (bxs[i + 1], ya + ha_ / 2))
    # load bar, true proportions of the 8.73 mW
    yb, hb = 1.36, 0.075
    xcur = ex
    parts = (("motion", pw.motion_mw, ACCENT, None), ("Rx", pw.radio_mw, WHITE, "////"),
             ("MCU", pw.mcu_mw, MID, None))
    for name, mw, col, hatch in parts:
        w = ew * mw / pw.draw_mw
        sh.ax.add_patch(Rectangle((xcur, yb), w, hb, fc=col, ec=INK, lw=LW_H, zorder=4,
                                  hatch=hatch))
        lx_ = min(xcur + w / 2, ex + ew - 0.22)
        sh.txt(lx_, yb - 0.04, f"{name} {mw:.2f}", ha="center", va="top", fs=FS_S)
        xcur += w
    sh.txt(ex, 1.09, f"{pw.stored_j:.2f} J ÷ {pw.draw_mw:.2f} mW = {pw.runtime_s:.0f} s · "
           f"at an assumed 1 cm/s: {pw.sortie_m:.1f} m", fs=FS, color=ACCENT, bold=True)
    sh.txt(ex, 0.97, "Receive kept in model though no antenna · motion 20 W/kg est.",
           fs=FS_S, color=GREY)

    # the 4 mm module
    sh.txt(ex, 0.80, f"4 mm module (hand) · no battery: chip 4.4 > free space {nums.cavity_across_square_mm:.2f}",
           fs=FS_S, bold=True)
    yb2, hb2 = 0.46, 0.27
    box(sh, bxs[0], yb2, bw, hb2, [("Single wrist feed", INK, False), ("5 V", INK, False)])
    box(sh, bxs[1], yb2, bw, hb2, [(f"contact {hp.hop_ohm:.2f} ohm", INK, False),
                                   ("(assumed)", INK, False)])
    box(sh, bxs[2], yb2, bw, hb2, [(f"hand {hp.watts:.2f} W", ACCENT, True),
                                   (f"drop {hp.worst_drop_v:.3f} V", ACCENT, True)])
    for i in range(2):
        sh.arrow((bxs[i] + bw, yb2 + hb2 / 2), (bxs[i + 1], yb2 + hb2 / 2))


# ---- main --------------------------------------------------------------------------------------------
def main() -> None:
    """Build the figure, verify glyphs, write the PNG."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--assembly", type=Path, required=True,
                    help="record written by scripts/run_assembly.py --rule wide, run outside "
                         "the repo")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    setup_fonts()
    nums = body_numbers()
    log.info("body: %s", nums)
    pw = load_power()
    log.info("power model at %.1f mm: %s", UNIT_EDGE, pw)
    fc = compute_forces()
    cells = json.loads(CELLS.read_text())
    if cells["lattice"] != "BCC, constant 4.0 mm":
        raise RuntimeError(f"lattice changed: {cells['lattice']!r}")
    pts = np.array([c[:3] for c in cells["cells"]], float)
    rec = json.loads(args.assembly.read_text())["render"]
    if len(pts) != rec["n"]:
        raise RuntimeError(f"{len(pts)} cells against {rec['n']} in the record")
    hp = load_hand_power(len(pts))
    log.info("assembly: %d / %d placed (%.4f); hand power %s", rec["placed"], rec["n"],
             rec["fraction"], hp)

    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=WHITE)
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, W_IN)
    canvas.set_ylim(0, H_IN)
    canvas.axis("off")
    sh = Sheet(canvas)
    panel_module(fig, sh, nums)
    panel_sim(fig, sh, pts, rec["order"], rec["placed"], rec["n"])
    panel_force(fig, sh, fc)
    panel_energy(fig, sh, pw, hp, nums)
    sh.txt(0.06, 0.30, "b · c · d: model calculation", fs=FS_S, color=GREY)
    sh.txt(0.06, 0.14, "Source · neuroswarm docs: packaging · rigid_blocks · interlock · alignment · "
           "magnet_gap · magnet_sim · power_budget · sprint · goal_hand_2 · module_feasibility",
           fs=FS_S, color=GREY)

    log.info("every one of %d drawn characters is in both OTFs", verify_glyphs(fig))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
