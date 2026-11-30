"""AirTouch (ATSI) slide figure v4: hardware drawing + computed acoustics.

Drafting pass over make_at_sim3.py. Every number, label and computed field is unchanged.

Panels
  a  array: plan view with cutting plane A-A, and the section view (mount_24.scad parameters)
  b  MA40S4S part drawing (datasheet values the repo cites) and the drive chain
  c  pressure field section through the focus (computed)
  d  focal profiles through the focus, continuous phase vs firmware 32-step phase (computed)

Everything acoustic is recomputed from ~/AirTouch/src (atsi.haptic.*, read only). Nothing is
measured and the hardware is not built. Output is deterministic (no RNG anywhere).

Scale: the slide shows this figure about 24 cm wide, so the stated scales (1:5, 1:1) hold
at that print width. They are given per view, as drafting practice.

Sources (file:line in ~/AirTouch): see make_at_sim3.py; unchanged.
  hardware/v1.lite/BLUEPRINT.md 4.2, 6.1  12 V supply -> 5 A fuse -> driver PCB (TC4427 x12);
                                          Teensy 4.1 is a separate controller, 24 PWM lines
"""
from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # ~/AirTouch is read only: no __pycache__ there

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle

import draft_style as ds
from draft_style import (ACCENT, BG, CHAIN, CHAIN_FINE, FAINT, GREY, HIDDEN, INK, MONO, SANS,
                         W013, W018, W025, W035, W050, W070, W100, arrowhead, dot, route)

log = logging.getLogger("make_at_sim4")
ds.setup_fonts()

REPO_SRC = Path("/Users/chloekang/AirTouch/src")
if not REPO_SRC.is_dir():
    raise SystemExit(f"ATSI source tree not found: {REPO_SRC}")
sys.path.insert(0, str(REPO_SRC))

from atsi.haptic.array_geometry import (  # noqa: E402
    MA40S4S_CASE_DIAMETER_MM,
    MA40S4S_CASE_HEIGHT_MM,
    spherical_cap_array,
)
from atsi.haptic.driver import N_CHANNELS, PHASE_STEPS  # noqa: E402
from atsi.haptic.field import (  # noqa: E402
    C_AIR_MS,
    DRIVE_VOLTAGE_REF,
    FREQ_HZ,
    P_PER_TRANSDUCER_30CM_PA_AT_10V,
    PISTON_RADIUS_M,
    calibration_phases,
    pressure_at,
    pressure_to_spl,
)

W_IN, H_IN = 12.0, 4.4
FONT_K = W_IN / 11.0          # keeps type the same size on the slide as at the old 11 in width
FS, FS_SMALL, FS_PANEL = 8.5 * FONT_K, 7.5 * FONT_K, 10.0 * FONT_K
FS_BIG, FS_BIG_LAB = 9.0 * FONT_K, 9.5 * FONT_K
SHELL_HATCH_PT = 1.7                  # hatch pitch, pt (thin continuous 45 degree lines)
EXT_GAP_PT, EXT_OVER_PT, DIM_TEXT_PT = 2.0, 3.0, 2.0   # extension gap / overshoot, text lift


def _lstar_grey(n: int = 256, l_hi: float = 100.0, l_lo: float = 4.0) -> LinearSegmentedColormap:
    """Greyscale ramp that is linear in CIE L* (perceptually even), white to near-black."""
    out: list[str] = []
    for t in np.linspace(0.0, 1.0, n):
        lum = l_hi + (l_lo - l_hi) * t
        y = ((lum + 16.0) / 116.0) ** 3 if lum > 8.0 else lum / 903.3
        v = 12.92 * y if y <= 0.0031308 else 1.055 * y ** (1 / 2.4) - 0.055
        c = int(round(min(max(v, 0.0), 1.0) * 255))
        out.append(f"#{c:02X}{c:02X}{c:02X}")
    return LinearSegmentedColormap.from_list("atsi_field_lstar", out, N=n)


FIELD_CMAP = _lstar_grey()

OUT = Path("/Users/chloekang/dayeon603-pixel.github.io/img/fig_at_sim.png")
DPI = 300
SLIDE_W_CM = 24.0                                   # width the figure is shown at on the slide
PRINT_RATIO = SLIDE_W_CM / (W_IN * 2.54)


def inch_per_mm(den: int) -> float:
    """Inches of figure per model millimetre so the slide print reads 1:`den`."""
    return 1.0 / (25.4 * PRINT_RATIO * den)


DEN_ARRAY, DEN_PART = 6, 1
S_ARR, S_PART = inch_per_mm(DEN_ARRAY), inch_per_mm(DEN_PART)

# ---- repo parameters (unchanged) ------------------------------------------------------------
N_TRANSDUCERS = N_CHANNELS
FOCAL_M = 0.150
CAP_M = 0.080
WALL_MM, RIM_MM = 4.0, 8.0
POCKET_D_MM, POCKET_H_MM = 16.4, 13.0
CASE_D_MM, CASE_H_MM = MA40S4S_CASE_DIAMETER_MM, MA40S4S_CASE_HEIGHT_MM
DRIVE_V = 12.0
MAX_VRMS = 20.0
CAP_PF = 2550.0
PHASE_TOL_DEG = 5.0
PHASE_STEP_DEG = 360.0 / PHASE_STEPS
ISR_MHZ = FREQ_HZ * PHASE_STEPS / 1e6

X_MM = (-32.0, 32.0)
Z_MM = (-65.0, 40.0)
NX, NZ = 401, 526
PROFILE_SPAN_MM, PROFILE_N, CUT_HALF_MM = 90.0, 3601, 40.0


# ---- simulation (unchanged) -----------------------------------------------------------------
def fwhm_about_peak(coord_mm: np.ndarray, mag: np.ndarray) -> tuple[float, float, float]:
    """Full width at half maximum of the lobe containing the global peak.

    Args:
        coord_mm: increasing coordinate, mm, shape (n,).
        mag: non-negative magnitude, shape (n,).

    Returns:
        (width_mm, left_edge_mm, right_edge_mm).

    Raises:
        ValueError: on shape mismatch or when the lobe is not bounded in the window.
    """
    if coord_mm.shape != mag.shape or coord_mm.ndim != 1:
        raise ValueError("coord_mm and mag must be 1D arrays of equal shape")
    peak_i = int(np.argmax(mag))
    half = float(mag[peak_i]) / 2.0
    left = peak_i
    while left > 0 and mag[left] >= half:
        left -= 1
    right = peak_i
    while right < mag.size - 1 and mag[right] >= half:
        right += 1
    if mag[left] >= half or mag[right] >= half:
        raise ValueError("peak lobe is wider than the sampled window")

    def cross(i_in: int, i_out: int) -> float:
        y_in, y_out = float(mag[i_in]), float(mag[i_out])
        t = (half - y_out) / (y_in - y_out)
        return float(coord_mm[i_out] + t * (coord_mm[i_in] - coord_mm[i_out]))

    lo, hi = cross(left + 1, left), cross(right - 1, right)
    return hi - lo, lo, hi


def field_plane(geom, phases: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pressure magnitude (kPa) on the y = 0 plane through the focus."""
    x = np.linspace(X_MM[0], X_MM[1], NX) * 1e-3
    z = np.linspace(Z_MM[0], Z_MM[1], NZ) * 1e-3
    out = np.empty((z.size, x.size))
    for row, zr in enumerate(z):
        pts = np.column_stack([x, np.zeros(x.size), np.full(x.size, zr)])
        out[row] = np.abs(pressure_at(geom, phases, pts, drive_voltage_v=DRIVE_V))
    return x * 1e3, z * 1e3, out / 1e3


def line_cut(geom, phases: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """1D pressure magnitude (kPa) through the focus along x (0) or z (2)."""
    s = np.linspace(-PROFILE_SPAN_MM, PROFILE_SPAN_MM, PROFILE_N) * 1e-3
    pts = np.zeros((PROFILE_N, 3))
    pts[:, axis] = s
    return s * 1e3, np.abs(pressure_at(geom, phases, pts, drive_voltage_v=DRIVE_V)) / 1e3


geom = spherical_cap_array(N_TRANSDUCERS, FOCAL_M, CAP_M)
ph_cont = calibration_phases(geom, np.zeros(3))
pos_mm = geom.positions * 1e3
tilt = np.arccos(-geom.positions[:, 2] / FOCAL_M)
theta_max_deg = float(np.degrees(np.arcsin(CAP_M / FOCAL_M)))
sag_mm = FOCAL_M * 1e3 * (1.0 - float(np.cos(np.arcsin(CAP_M / FOCAL_M))))
r_xy = np.hypot(pos_mm[:, 0], pos_mm[:, 1])
d_nn = np.linalg.norm(pos_mm[:, None] - pos_mm[None], axis=-1)
np.fill_diagonal(d_nn, np.inf)
nn_mm = d_nn.min(axis=1)

xg, zg, p_kpa = field_plane(geom, ph_cont)
x_cut, p_lat = line_cut(geom, ph_cont, 0)
z_cut, p_axi = line_cut(geom, ph_cont, 2)
fwhm_lat, lat_lo, lat_hi = fwhm_about_peak(x_cut, p_lat)
fwhm_axi, axi_lo, axi_hi = fwhm_about_peak(z_cut, p_axi)
p_focus = float(abs(pressure_at(geom, ph_cont, np.zeros(3), drive_voltage_v=DRIVE_V))) / 1e3
spl_focus = float(pressure_to_spl(p_focus * 1e3))
spl_ref = float(pressure_to_spl(P_PER_TRANSDUCER_30CM_PA_AT_10V))
wavelength_mm = C_AIR_MS / FREQ_HZ * 1e3
p_peak = float(p_kpa.max())


# ---- drafting helpers -----------------------------------------------------------------------
def mm_axes(fig, left_in: float, bottom_in: float, xr: tuple[float, float],
            yr: tuple[float, float], scale: float):
    """Axes whose data unit is 1 mm drawn at `scale` inch per mm (no frame)."""
    w, h = (xr[1] - xr[0]) * scale, (yr[1] - yr[0]) * scale
    ax = fig.add_axes((left_in / W_IN, bottom_in / H_IN, w / W_IN, h / H_IN))
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.axis("off")
    return ax


def dim_line(ax, orient: str, a: float, b: float, feat_a: float, feat_b: float, at: float,
             label: str, ppu: float, fs: float = FS_SMALL) -> None:
    """Dimension with extension lines (small gap, slight overshoot), filled arrowheads,
    and text above and centred on an unbroken dimension line.

    Args:
        ax: axes in model mm.
        orient: "h" (dimension line horizontal) or "v" (vertical).
        a, b: measured positions along the dimension line direction.
        feat_a, feat_b: coordinate of the feature on the other axis for each end.
        at: coordinate of the dimension line on the other axis.
        label: dimension text.
        ppu: points per model mm in this axes.
        fs: font size.
    """
    gap, over, lift = EXT_GAP_PT / ppu, EXT_OVER_PT / ppu, DIM_TEXT_PT / ppu
    for pos, feat in ((a, feat_a), (b, feat_b)):
        sgn = 1.0 if at > feat else -1.0
        p0, p1 = feat + sgn * gap, at + sgn * over
        xy = ([pos, pos], [p0, p1]) if orient == "h" else ([p0, p1], [pos, pos])
        ax.plot(*xy, color=INK, lw=W018, solid_capstyle="butt", zorder=5)
    lo, hi = (a, b) if a < b else (b, a)
    if orient == "h":
        ax.plot([lo, hi], [at, at], color=INK, lw=W018, solid_capstyle="butt", zorder=5)
        arrowhead(ax, (lo, at), (-1, 0), ppu, INK)
        arrowhead(ax, (hi, at), (1, 0), ppu, INK)
        ax.text((lo + hi) / 2, at + lift, label, fontsize=fs, color=INK, ha="center", va="bottom",
                zorder=8)
    else:
        ax.plot([at, at], [lo, hi], color=INK, lw=W018, solid_capstyle="butt", zorder=5)
        arrowhead(ax, (at, lo), (0, -1), ppu, INK)
        arrowhead(ax, (at, hi), (0, 1), ppu, INK)
        ax.text(at - lift, (lo + hi) / 2, label, fontsize=fs, color=INK, ha="center", va="bottom",
                rotation=90, rotation_mode="anchor", zorder=8)


def hatch45(ax, clip_patch, bbox: tuple[float, float, float, float], ppu: float) -> None:
    """Thin continuous 45 degree hatch lines clipped to `clip_patch`."""
    x0, x1, z0, z1 = bbox
    step = SHELL_HATCH_PT / ppu * math.sqrt(2.0)
    cs = np.arange(x0 - z1, x1 - z0 + step, step)
    segs = [[(c + z0, z0), (c + z1, z1)] for c in cs]
    lc = LineCollection(segs, colors=INK, linewidths=W013, zorder=3.5, capstyle="butt")
    ax.add_collection(lc)
    lc.set_clip_path(clip_patch)


# ---- figure ---------------------------------------------------------------------------------
def build() -> plt.Figure:
    """Compose the four-panel figure."""
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=BG)
    ov = fig.add_axes((0, 0, 1, 1), facecolor="none")        # overlay: 1 data unit = 1 pt
    ov.set_xlim(0, W_IN * 72)
    ov.set_ylim(0, H_IN * 72)
    ov.axis("off")

    def txt(x_in: float, y_in: float, s: str, fs: float = FS, color: str = INK, bold: bool = False,
            ha: str = "left", va: str = "baseline", mono: bool = False) -> None:
        ov.text(x_in * 72, y_in * 72, s, fontsize=fs, color=color, ha=ha, va=va,
                fontweight="bold" if bold else "normal", family=MONO if mono else SANS, zorder=8)

    TOP = H_IN - 0.22
    outer_r = CAP_M * 1e3 + RIM_MM
    ppu_a = S_ARR * 72.0                               # points per model mm, array views
    pu = 1.0 / ppu_a                                   # model mm per point

    # ================= a : array =================
    txt(0.12, TOP, "a", FS_PANEL, bold=True)
    txt(0.42, TOP, "Array drawing", FS_PANEL, bold=True)
    a_left = 0.28
    txt(a_left, 3.98, f"{N_TRANSDUCERS} transducers · nearest-neighbour spacing {nn_mm.min():.0f} ~ {nn_mm.max():.0f} mm",
        FS_SMALL, color=GREY)
    txt(a_left, 3.86, f"dashed = aperture radius {CAP_M * 1e3:.0f} mm", FS_SMALL, color=GREY)
    txt(a_left, 3.74, "dimensions in mm (a and b)", FS_SMALL, color=INK)

    ax_t = mm_axes(fig, a_left, 1.50, (-112, 112), (-130, 96), S_ARR)
    ax_t.add_patch(Circle((0, 0), outer_r, fc=BG, ec=INK, lw=W050, zorder=2))
    ax_t.add_patch(Circle((0, 0), CAP_M * 1e3, fc="none", ec=GREY, lw=W018, ls=HIDDEN, zorder=2))
    for i in range(geom.n_transducers):
        xi, yi = pos_mm[i, 0], pos_mm[i, 1]
        ang = float(np.degrees(np.arctan2(yi, xi)))
        ax_t.add_patch(Ellipse((xi, yi), POCKET_D_MM * np.cos(tilt[i]), POCKET_D_MM, angle=ang,
                               fc=BG, ec=INK, lw=W025, zorder=3))
    for xs_, ys_ in (([-6, 6], [0, 0]), ([0, 0], [-6, 6])):
        ax_t.plot(xs_, ys_, color=GREY, lw=W018, zorder=4)
    # cutting plane A-A: thin chain through the part, thick ends, arrows toward the viewed side
    e0, e1, stem = outer_r + 3 * pu, outer_r + 10 * pu, 9 * pu
    ax_t.plot([-e0, e0], [0, 0], color=INK, lw=W018, ls=CHAIN_FINE, zorder=6)
    for sg in (-1, 1):
        ax_t.plot([sg * e0, sg * e1], [0, 0], color=INK, lw=W050, solid_capstyle="butt", zorder=6)
        route(ax_t, [(sg * e1, 0), (sg * e1, stem)], W050, arrow=True, ppu=ppu_a, z=6)
        ax_t.text(sg * e1, stem + 2 * pu, "A", fontsize=FS_SMALL + 0.5, fontweight="bold",
                  ha="center", va="bottom", zorder=8)
    dim_line(ax_t, "h", -outer_r, outer_r, 0.0, 0.0, -outer_r - 15 * pu, "dia 176 (outer radius 88)",
             ppu_a, fs=FS_SMALL - 0.2)
    txt(a_left + 112 * S_ARR, 1.40, f"Plan view · scale 1:{DEN_ARRAY}", FS_SMALL, bold=True, ha="center")

    # section A-A: bowl concentric with the focus (centre of curvature = focus)
    zc = -FOCAL_M * 1e3
    ax_s = mm_axes(fig, a_left, 0.66, (-112, 112), (-176, -108), S_ARR)
    xin = np.linspace(-outer_r, outer_r, 200)
    z_in = -np.sqrt((FOCAL_M * 1e3) ** 2 - xin**2)
    z_out = -np.sqrt((FOCAL_M * 1e3 + WALL_MM) ** 2 - xin**2)
    poly = np.vstack([np.column_stack([xin, z_in]), np.column_stack([xin[::-1], z_out[::-1]])])
    shell = Polygon(poly, closed=True, fc=BG, ec=INK, lw=W050, zorder=3, joinstyle="miter")
    ax_s.add_patch(shell)
    hatch45(ax_s, shell, (-outer_r, outer_r, float(z_out.min()), float(z_in.max())), ppu_a)
    for i in np.flatnonzero(np.abs(pos_mm[:, 1]) < POCKET_D_MM / 2):       # pockets cut by y = 0
        n = geom.normals[i]
        nrm = np.hypot(n[0], n[2])
        ux, uz = n[0] / nrm, n[2] / nrm
        px, pz = -uz, ux
        face = pos_mm[i, [0, 2]]
        back = face - POCKET_H_MM * np.array([ux, uz])
        h = float(np.sqrt((POCKET_D_MM / 2.0) ** 2 - pos_mm[i, 1] ** 2))
        cs = np.array([face + h * np.array([px, pz]), face - h * np.array([px, pz]),
                       back - h * np.array([px, pz]), back + h * np.array([px, pz])])
        ax_s.add_patch(Polygon(cs, closed=True, fc=BG, ec="none", zorder=5))          # air: no hatch
        edge = cs[[0, 3, 2, 1]]                                                       # open at the face
        ax_s.plot(edge[:, 0], edge[:, 1], color=GREY, lw=W018, ls=HIDDEN, zorder=6)    # bore envelope
        cut = ax_s.plot(edge[:, 0], edge[:, 1], color=INK, lw=W035, zorder=7)[0]       # cut edges in wall
        cut.set_clip_path(shell)
    ax_s.plot([0, 0], [-176, -117], color=GREY, lw=W018, ls=CHAIN_FINE, zorder=1)
    zrim = -np.sqrt((FOCAL_M * 1e3) ** 2 - outer_r**2)
    x_dim = -outer_r - 12 * pu
    ax_s.plot([-pu * 2, x_dim - EXT_OVER_PT * pu], [zc, zc], color=INK, lw=W018, zorder=2)  # ext. line, hidden by shell
    dim_line(ax_s, "v", zrim, zc, -outer_r, -outer_r, x_dim, f"{FOCAL_M * 1e3 - abs(zrim):.1f}", ppu_a)
    ax_s.text(98, -112, f"R {FOCAL_M * 1e3:.0f}, centre = focal point", fontsize=FS_SMALL, color=INK,
              ha="right", va="center", zorder=5)
    txt(a_left + 112 * S_ARR, 0.50, f"Section A-A · scale 1:{DEN_ARRAY}", FS_SMALL, bold=True, ha="center")
    txt(a_left + 112 * S_ARR, 0.37,
        f"y = 0 · wall {WALL_MM:.0f} · pocket dia {POCKET_D_MM:.1f} · depth {POCKET_H_MM:.0f}",
        FS_SMALL, color=GREY, ha="center")

    # ================= b : part drawing + drive chain =================
    nb_l = 2.50
    txt(nb_l - 0.12, TOP, "b", FS_PANEL, bold=True)
    txt(nb_l + 0.18, TOP, "Transducer and drive circuit (specification)", FS_PANEL, bold=True)
    ppu_p = S_PART * 72.0
    pq = 1.0 / ppu_p
    ax_p = mm_axes(fig, nb_l - 0.05, 2.30, (-22, 38), (-7, 26), S_PART)
    cx = 0.0
    ax_p.add_patch(Rectangle((cx - POCKET_D_MM / 2, -1.0), POCKET_D_MM, POCKET_H_MM + 1.0,
                             fc="none", ec=GREY, lw=W018, ls=HIDDEN))
    ax_p.add_patch(Rectangle((cx - CASE_D_MM / 2, 0.0), CASE_D_MM, CASE_H_MM, fc=BG, ec=INK,
                             lw=W050, joinstyle="miter", zorder=2))
    ax_p.plot([cx - 5, cx + 5], [CASE_H_MM - 0.9] * 2, color=INK, lw=W025, zorder=3)
    ax_p.plot([cx - 5, cx + 5], [CASE_H_MM - 0.9 - 1.1] * 2, color=GREY, lw=W018, zorder=3)
    for px_ in (-2.6, 2.6):
        ax_p.plot([cx + px_] * 2, [0.0, -3.0], color=INK, lw=W035, solid_capstyle="butt", zorder=2)
    ax_p.text(-POCKET_D_MM / 2 - 1.5, 5.5, f"pocket\n{POCKET_D_MM:.1f}\n(dashed)", fontsize=FS_SMALL - 0.5,
              color=GREY, ha="right", va="center")
    dim_line(ax_p, "h", -CASE_D_MM / 2, CASE_D_MM / 2, CASE_H_MM, CASE_H_MM, CASE_H_MM + 3.6,
             f"{CASE_D_MM:.0f}", ppu_p)
    dim_line(ax_p, "v", CASE_H_MM, 0.0, CASE_D_MM / 2, CASE_D_MM / 2, CASE_D_MM / 2 + 4.2,
             f"{CASE_H_MM:.0f}", ppu_p)
    ax_p.text(cx, -3.8, "pin (schematic)", fontsize=FS_SMALL - 0.5, color=GREY, ha="center", va="top")
    tx0, ty0 = 27.0, CASE_H_MM / 2.0
    ax_p.add_patch(Circle((tx0, ty0), CASE_D_MM / 2, fc=BG, ec=INK, lw=W050, zorder=2))
    ax_p.add_patch(Circle((tx0, ty0), PISTON_RADIUS_M * 1e3, fc="none", ec=GREY, lw=W018,
                          ls=HIDDEN, zorder=3))
    ax_p.plot([tx0 - 3, tx0 + 3], [ty0, ty0], color=GREY, lw=W018, zorder=3)
    ax_p.plot([tx0, tx0], [ty0 - 3, ty0 + 3], color=GREY, lw=W018, zorder=3)
    r_p = PISTON_RADIUS_M * 1e3
    dim_line(ax_p, "h", tx0 - r_p, tx0 + r_p, ty0, ty0, ty0 - CASE_D_MM / 2 - 3.6,
             f"eff. {2 * r_p:.0f}", ppu_p, fs=FS_SMALL - 0.5)
    ax_p.text(cx, CASE_H_MM + 7.0, f"Side view · scale {DEN_PART}:1", fontsize=FS_SMALL, color=INK,
              fontweight="bold", ha="center", va="bottom")
    ax_p.text(tx0, ty0 + CASE_D_MM / 2 + 2.0, f"Top view · scale {DEN_PART}:1", fontsize=FS_SMALL,
              color=INK, fontweight="bold", ha="center", va="bottom")

    # datasheet lines
    y_ds = 2.20
    txt(nb_l, y_ds, "MA40S4S", FS, mono=True)
    txt(nb_l + 0.88, y_ds, "Murata, open type", FS_SMALL, color=GREY)
    spec = [
        f"Centre frequency {FREQ_HZ / 1e3:.0f} kHz (tolerance 1 kHz)",
        f"Pressure {spl_ref:.0f} dB (30 cm, 10 Vrms) = {P_PER_TRANSDUCER_30CM_PA_AT_10V:.0f} Pa",
        f"Drive {DRIVE_V:.0f} V square wave · max input {MAX_VRMS:.0f} Vrms",
        f"Capacitance {CAP_PF:.0f} pF · phase deviation {PHASE_TOL_DEG:.0f} deg",
    ]
    for k, s in enumerate(spec):
        txt(nb_l, y_ds - 0.15 - k * 0.15, s, FS_SMALL)

    # ---- drive chain, drawn in points on the overlay -----------------------------------
    x0 = nb_l * 72.0
    FSN, FSP, FSS, FSL = (v * FONT_K for v in (7.4, 6.6, 6.8, 6.6))
    t_w, g, pad, ic_w, a_w = 64.0, 27.0, 5.0, 64.0, 50.0
    b_lo, b_hi = 22.0, 108.0                      # board outline
    c_lo, c_hi = 44.0, 102.0                      # block / IC outline
    xt = x0                                       # Teensy
    xb = xt + t_w + g                             # board left
    xi = xb + pad                                 # IC left
    xbr = xi + ic_w + pad                         # board right
    xa = xbr + g                                  # array left
    y_b, y_a, y_bus = 62.0, 75.0, 68.5            # B channel, A channel, input line

    def box_pt(x: float, lo: float, hi: float, w: float, lw: float) -> None:
        ov.add_patch(Rectangle((x, lo), w, hi - lo, fc=BG, ec=INK, lw=lw, joinstyle="miter", zorder=2))

    def lab(x: float, y: float, s: str, **kw) -> None:
        ov.text(x, y, s, zorder=8, **kw)

    # board boundary (chain) and tag
    ov.add_patch(Rectangle((xb, b_lo), xbr - xb, b_hi - b_lo, fc="none", ec=GREY, lw=W035,
                           ls=CHAIN, joinstyle="miter", zorder=1))
    lab(xbr - 3, b_lo + 3.0, "PCB", fontsize=FSL, fontweight="bold", color=GREY, ha="right",
        va="bottom", family=SANS)
    # Teensy: controller module outside the board
    box_pt(xt, c_lo, c_hi, t_w, W035)
    lab(xt + 5, c_hi - 9, "Control board", fontsize=FSN, fontweight="bold", family=SANS, va="baseline")
    lab(xt + 5, c_hi - 17, "Teensy 4.1", fontsize=FSP, family=MONO, va="baseline")
    for k, s in enumerate(["600 MHz", f"{PHASE_STEPS} phase steps", f"{PHASE_STEP_DEG:.2f} deg steps",
                           f"update {ISR_MHZ:.2f} MHz"]):
        lab(xt + 5, 75 - 9 * k, s, fontsize=FSS, color=GREY, family=SANS, va="baseline")
    # driver IC: one package, two output stages
    box_pt(xi, c_lo, c_hi, ic_w, W050)
    lab(xi + 5, c_hi - 9, "Driver IC", fontsize=FSN, fontweight="bold", family=SANS, va="baseline")
    lab(xi + 5, c_hi - 17, "TC4427CPA", fontsize=FSP, family=MONO, va="baseline")
    sx, sw = xi + 14.0, 40.0
    for yy, name in ((y_a, "Channel A"), (y_b, "Channel B")):
        ov.add_patch(Rectangle((sx, yy - 5.0), sw, 10.0, fc=BG, ec=INK, lw=W025, joinstyle="miter",
                               zorder=2))
        lab(sx + sw / 2, yy, name, fontsize=6.4 * FONT_K, ha="center", va="center", family=SANS)
    lab(xi + 5, c_lo + 5, "12 (2 ch/chip)", fontsize=FSS, color=GREY, family=SANS, va="baseline")
    # transducer array: outside the board
    box_pt(xa, c_lo, c_hi, a_w, W035)
    lab(xa + 4, c_hi - 9, "Array", fontsize=FSN, fontweight="bold", family=SANS, va="baseline")
    lab(xa + 4, c_hi - 17, "MA40S4S", fontsize=FSP, family=MONO, va="baseline")
    lab(xa + 4, c_hi - 25.5, "24", fontsize=FSS, color=GREY, family=SANS, va="baseline")
    # 12 V supply with fuse, outside the board
    s_lo, s_hi, y_rail = 19.0, 40.0, 29.5
    box_pt(xt, s_lo, s_hi, t_w, W035)
    lab(xt + 5, s_hi - 8.5, "12 V supply", fontsize=FSS, fontweight="bold", family=SANS, va="baseline")
    lab(xt + 5, s_lo + 3.5, "5 A fuse", fontsize=FSS - 0.4, color=GREY, family=SANS, va="baseline")

    # signal (thin) : PWM bus into both channels, one output per channel to the array
    xbus = xi + 6.0
    route(ov, [(xt + t_w, y_bus), (xbus, y_bus)], W035, arrow=False)
    route(ov, [(xbus, y_bus), (xbus, y_a), (sx, y_a)], W035)
    route(ov, [(xbus, y_bus), (xbus, y_b), (sx, y_b)], W035)
    dot(ov, xbus, y_bus)
    route(ov, [(sx + sw, y_a), (xa, y_a)], W035)
    route(ov, [(sx + sw, y_b), (xa, y_b)], W035)
    gx = (xt + t_w + xb) / 2
    lab(gx, y_bus + 2.0, "PWM", fontsize=FSL, ha="center", va="bottom", family=SANS)
    lab(gx, y_bus - 7.5, "24 lines", fontsize=FSL, ha="center", va="bottom", family=SANS)
    ox = (xbr + xa) / 2
    lab(ox, y_a + 2.0, "12 V", fontsize=FSL, ha="center", va="bottom", family=SANS)
    lab(ox, y_a + 9.5, "square", fontsize=FSL, ha="center", va="bottom", family=SANS)
    # power (thick): supply -> fuse -> driver IC from underneath, never crossing the signal
    xic_c = xi + ic_w / 2
    route(ov, [(xt + t_w, y_rail), (xic_c, y_rail), (xic_c, c_lo)], W070)
    lab(gx, y_rail + 2.0, "12 V", fontsize=FSL, ha="center", va="bottom", family=SANS)
    # legend (free space right of the datasheet lines)
    lx, ly = 4.75 * 72.0, 2.05 * 72.0
    for k, (name, st) in enumerate([("signal", dict(lw=W035, ls="-", color=INK)),
                                    ("power rail", dict(lw=W070, ls="-", color=INK)),
                                    ("board boundary", dict(lw=W035, ls=CHAIN, color=GREY))]):
        yy = ly - 10.0 * k
        ov.plot([lx, lx + 18], [yy, yy], solid_capstyle="butt", dash_capstyle="butt", zorder=3, **st)
        lab(lx + 23, yy - 2.4, name, fontsize=FSL, color=INK, family=SANS, va="baseline")

    # ================= c : pressure field =================
    c_l = 6.62
    fh, fb = 3.30, 0.68
    txt(c_l - 0.62, TOP, "c", FS_PANEL, bold=True)
    txt(c_l - 0.32, TOP, "Acoustic pressure map, focal section", FS_PANEL, bold=True)
    fw = fh * (X_MM[1] - X_MM[0]) / (Z_MM[1] - Z_MM[0])
    ax_f = fig.add_axes((c_l / W_IN, fb / H_IN, fw / W_IN, fh / H_IN))
    mesh = ax_f.pcolormesh(xg, zg, p_kpa, cmap=FIELD_CMAP, shading="nearest", vmin=0.0,
                           vmax=p_peak, rasterized=True)
    halo = [pe.withStroke(linewidth=4.6, foreground="white")]
    cs = ax_f.contour(xg, zg, p_kpa, levels=[p_peak / 2.0], colors=[ACCENT], linewidths=W100)
    try:
        cs.set_path_effects(halo)
    except AttributeError:
        for coll in getattr(cs, "collections", []):
            coll.set_path_effects(halo)
    ax_f.plot([0], [0], marker="+", ms=22, color=ACCENT, mew=W100, path_effects=halo)
    ax_f.set_xlim(*X_MM)
    ax_f.set_ylim(*Z_MM)
    ax_f.set_aspect("equal")
    ax_f.set_xticks([-30, -15, 0, 15, 30])
    ax_f.set_yticks([40, 20, 0, -20, -40, -60])
    ax_f.set_xlabel("Lateral (mm)", fontsize=FS_BIG_LAB, labelpad=2)
    ax_f.set_ylabel("Axial (mm, array at bottom)", fontsize=FS_BIG_LAB, labelpad=2)
    ax_f.text(8.5, 2.0, "focus", color=ACCENT, fontsize=FS_BIG_LAB + 1.5, ha="left", va="bottom",
              fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.0))
    cax = fig.add_axes(((c_l + fw + 0.08) / W_IN, fb / H_IN, 0.14 / W_IN, fh / H_IN))
    cb = fig.colorbar(mesh, cax=cax)
    cb.outline.set_linewidth(W025)
    cb.ax.tick_params(direction="out", length=2.5, width=W025, labelsize=FS_BIG, colors=INK, pad=2)
    cb.ax.set_title("kPa", fontsize=FS_BIG_LAB, pad=4, loc="left")
    for sp in ax_f.spines.values():
        sp.set_linewidth(W025)
    ax_f.tick_params(direction="out", length=3, width=W025, labelsize=FS_BIG, pad=2)

    # ================= d : profiles =================
    d_l = 9.90
    txt(d_l - 0.62, TOP, "d", FS_PANEL, bold=True)
    txt(d_l - 0.32, TOP, "Profiles through the focal point", FS_PANEL, bold=True)
    ax_c = fig.add_axes((d_l / W_IN, fb / H_IN, (W_IN - d_l - 0.22) / W_IN, fh / H_IN))
    ml = np.abs(x_cut) <= CUT_HALF_MM
    ma = np.abs(z_cut) <= CUT_HALF_MM
    half = p_peak / 2.0
    ax_c.axhline(half, color=FAINT, lw=W018, ls=HIDDEN, zorder=0)
    ax_c.plot(z_cut[ma], p_axi[ma], color=INK, lw=W070)
    ax_c.plot(x_cut[ml], p_lat[ml], color=ACCENT, lw=W070)
    br = p_peak * 0.07
    bar_halo = [pe.withStroke(linewidth=5.2, foreground="white")]
    for lo, hi, col, dy in ((axi_lo, axi_hi, INK, br), (lat_lo, lat_hi, ACCENT, -br)):
        ax_c.annotate("", xy=(lo, half + dy), xytext=(hi, half + dy), zorder=4,
                      arrowprops=dict(arrowstyle="|-|,widthA=0.8,widthB=0.8", color=col,
                                      lw=W100, shrinkA=0, shrinkB=0, path_effects=bar_halo))
    ax_c.set_xlim(-CUT_HALF_MM, CUT_HALF_MM)
    ax_c.set_ylim(0, p_peak * 1.78)
    ax_c.text(-CUT_HALF_MM + 2.0, p_peak * 1.65, f"axial FWHM {fwhm_axi:.0f} mm", fontsize=FS_BIG,
              color=INK, ha="left", va="center", fontweight="bold")
    ax_c.text(-CUT_HALF_MM + 2.0, p_peak * 1.49, f"lateral FWHM {fwhm_lat:.1f} mm", fontsize=FS_BIG,
              color=ACCENT, ha="left", va="center", fontweight="bold")
    for name in ("top", "right"):
        ax_c.spines[name].set_visible(False)
    for sp in ax_c.spines.values():
        sp.set_linewidth(W025)
    ax_c.set_yticks([0.0, 0.4, 0.8, 1.2])
    ax_c.tick_params(direction="out", length=3, width=W025, labelsize=FS_BIG, pad=2)
    ax_c.set_xlabel("Distance from focal point (mm)", fontsize=FS_BIG_LAB, labelpad=2)
    ax_c.set_ylabel("Acoustic pressure amplitude (kPa)", fontsize=FS_BIG_LAB, labelpad=2)

    txt(0.12, 0.14,
        f"Design values · {FREQ_HZ / 1e3:.0f} kHz · drive {DRIVE_V:.0f} V · "
        f"wavelength {wavelength_mm:.2f} mm · focal acoustic pressure {p_focus:.2f} kPa ({spl_focus:.0f} dB, calculated)",
        FS_SMALL, color=GREY)
    return fig


def main() -> None:
    """Build, check glyphs, save."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fig = build()
    log.info("glyphs ok: %d distinct", ds.verify_glyphs(fig))
    log.info("scales 1:%d / %d:1  S_arr=%.5f S_part=%.5f in/mm", DEN_ARRAY, DEN_PART, S_ARR, S_PART)
    log.info("peak=%.4f kPa fwhm lat=%.2f axi=%.2f spl=%.2f spl_ref=%.2f",
             p_peak, fwhm_lat, fwhm_axi, spl_focus, spl_ref)
    log.info("focus %.4f kPa  lambda %.3f mm  isr %.2f MHz  step %.2f deg",
             p_focus, wavelength_mm, ISR_MHZ, PHASE_STEP_DEG)
    fig.savefig(OUT, dpi=DPI, facecolor=BG, metadata={"Software": None})
    log.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
