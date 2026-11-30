"""HarvestGuard pod thermal result, deck style: (a) 36 crates by mean temperature,
(b) vertical slice through the pod centre, (c) all 36 crate temperatures at each candidate
setpoint against the 10 degC chilling-injury floor.

Sources (all under ~/Documents/HarvestGuard/sim, the repo's own model and outputs)
  (a), (b): out/pod_thermal_field_steady.npy, out/pod_thermal_produce_mask.npy,
            out/pod_thermal_3d.json (crate means, grid), geometry from pod_thermal_3d.py.
  (c):      re-run of pod_thermal_3d.simulate() for setpoints 13, 12, 11, 10 degC with the
            same arguments as pod_thermal_3d.main() (36 h, Ho February ambient 28.8 degC).
            The per-setpoint counts and coldest crates are asserted against
            out/pod_thermal_3d.json, so a drift in the model fails loudly.
Provenance label on the figure: model calculation (one footer label).
Deterministic: no randomness (sparse LU solve, fixed jitter-free layout).
"""
from __future__ import annotations

import json
import logging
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
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

REPO_SIM: Final = Path("/Users/chloekang/Documents/HarvestGuard/sim")
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_SIM))
import pod_thermal_3d as P  # noqa: E402

log = logging.getLogger("make_hg_thermal")

FONT_PATHS: Final = tuple(
    f"/Users/chloekang/Library/Fonts/IBMPlexSansKR-{w}.otf" for w in ("Regular", "Bold")
)
OUT: Final = Path("/Users/chloekang/dayeon603-pixel.github.io/img/fig_hg_thermal3d.png")
OUT_DIR: Final = REPO_SIM / "out"

# ---- style (matches fig_aegis.png) ----
INK, GREY, MID, LIGHT = "#222222", "#8A8784", "#BDBBB8", "#E4E2DF"
ACCENT = "#5F5C8F"
LW: Final = 0.8
FS: Final = 8.0
FS_TITLE: Final = 9.0
FS_LETTER: Final = 12.0
FIG_W_IN, FIG_H_IN, DPI = 9.8, 3.85, 300

# ---- scenario constants taken from pod_thermal_3d.main() and its JSON ----
SETPOINTS_C: Final = (13.0, 12.0, 11.0, 10.0)
AMBIENT_C: Final = 28.8
RUN_HOURS: Final = 36.0
FLOOR_C: Final = P.CHILLING_FLOOR_C
T_LO, T_HI = 10.5, 13.6                       # colour range of the original figure
CMAP: Final = LinearSegmentedColormap.from_list("hg_seq", ["#F4F3F8", "#B9B7D3", ACCENT])
CMAP_R: Final = CMAP.reversed()               # cold = dark, so low temperature maps to ACCENT
NORM: Final = Normalize(T_LO, T_HI)
LEVELS: Final = P.CRATE_NZ


def setup_fonts() -> None:
    """Register IBM Plex Sans KR and set matplotlib defaults."""
    for p in FONT_PATHS:
        font_manager.fontManager.addfont(p)
    plt.rcParams.update({
        "font.family": "IBM Plex Sans KR",
        "axes.unicode_minus": False,
        "axes.linewidth": LW,
        "xtick.major.width": LW, "ytick.major.width": LW,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "font.size": FS,
    })


def verify_glyphs(fig: plt.Figure) -> int:
    """Every character drawn must exist in both OTFs, or the output pulls a fallback font.

    Args:
        fig: Finished figure.

    Returns:
        Number of distinct characters drawn.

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


def crate_level(n_crates: int) -> np.ndarray:
    """Stack level (0 = floor, 3 = under the coil) of each crate id.

    The model numbers crates as ix * NY * NZ + iy * NZ + iz.

    Args:
        n_crates: Number of crates.

    Returns:
        Integer level per crate.
    """
    return np.arange(n_crates) % P.CRATE_NZ


def run_setpoints() -> dict[float, np.ndarray]:
    """Re-run the repo's 3-D model at each setpoint, as pod_thermal_3d.main() does.

    Returns:
        Setpoint (degC) to the 36 crate-mean temperatures.

    Raises:
        AssertionError: If a coldest-crate temperature or injured count differs from the
            repo's committed JSON output.
    """
    grid = P.build_grid()
    ref = {r["setpoint_c"]: r for r in json.loads((OUT_DIR / "pod_thermal_3d.json").read_text())[
        "setpoint_floor"]}
    out: dict[float, np.ndarray] = {}
    for sp in SETPOINTS_C:
        run = P.simulate(grid, setpoint_c=sp, ambient_c=AMBIENT_C, hours=RUN_HOURS,
                         t_initial_produce_c=sp, t_initial_air_c=sp, label=f"sp{sp}",
                         record_every_min=180.0)
        cm = run.crate_mean.copy()
        injured = int((cm < FLOOR_C).sum())
        assert injured == ref[sp]["crates_injured"], (sp, injured, ref[sp])
        assert abs(round(float(cm.min()), 2) - ref[sp]["coldest_c"]) < 0.011, (sp, cm.min())
        log.info("setpoint %.0f: coldest %.2f, spread %.2f K, injured %d/%d",
                 sp, cm.min(), cm.max() - cm.min(), injured, cm.size)
        out[sp] = cm
    return out


def style_axes(ax: plt.Axes) -> None:
    """Journal axes: no top/right spines, outward ticks, thin ink spines."""
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
    ax.tick_params(colors=INK, labelsize=FS, length=3.0, width=LW)
    ax.set_facecolor("white")


def draw_stack(ax: plt.Axes, grid: P.Grid, crate_mean: np.ndarray) -> None:
    """Panel (a): the 36 crates as boxes, filled by steady-state mean temperature."""
    for c in range(crate_mean.size):
        cells = np.argwhere(grid.crate_id == c)
        lo = cells.min(axis=0) * [grid.dx, grid.dy, grid.dz]
        hi = (cells.max(axis=0) + 1) * [grid.dx, grid.dy, grid.dz]
        dx, dy, dz = hi - lo
        ax.bar3d(lo[0], lo[1], lo[2], dx, dy, dz, color=CMAP_R(NORM(crate_mean[c])),
                 edgecolor=INK, linewidth=0.35, shade=True)
    ax.set_xlim(0, P.LX)
    ax.set_ylim(0, P.LY)
    ax.set_zlim(0, P.LZ)
    ax.set_box_aspect((P.LX, P.LY, P.LZ))
    ax.view_init(elev=17, azim=-58)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white")
        a.pane.set_edgecolor(MID)
        a.pane.set_alpha(1.0)
        a._axinfo["grid"]["color"] = LIGHT
        a._axinfo["grid"]["linewidth"] = 0.5
    ax.tick_params(colors=INK, labelsize=FS, pad=-2)
    ax.set_xticks([0, 0.6, 1.2])
    ax.set_yticks([0, 0.4, 0.8])
    ax.set_zticks([0, 0.5, 1.0])
    ax.set_xlabel("Width (m)", fontsize=FS, color=INK, labelpad=-6)
    ax.set_ylabel("Depth (m)", fontsize=FS, color=INK, labelpad=-5)
    ax.set_zlabel("Height (m)", fontsize=FS, color=INK, labelpad=-3)


def draw_slice(ax: plt.Axes, field: np.ndarray, mask: np.ndarray) -> plt.cm.ScalarMappable:
    """Panel (b): vertical slice (width x height) through the middle of the depth axis.

    Returns:
        The image, for the colour bar.
    """
    j = field.shape[1] // 2
    slab = field[:, j, :].T
    im = ax.imshow(slab, origin="lower", cmap=CMAP_R, norm=NORM, aspect="auto",
                   extent=[0, P.LX, 0, P.LZ], interpolation="bilinear")
    prod = mask[:, j, :].T.astype(float)
    ax.contour(np.linspace(0, P.LX, prod.shape[1]), np.linspace(0, P.LZ, prod.shape[0]),
               prod, levels=[0.5], colors=INK, linewidths=LW)
    style_axes(ax)
    ax.set_xticks([0, 0.4, 0.8, 1.2])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Width (m)", fontsize=FS, color=INK)
    ax.set_ylabel("Height (m)", fontsize=FS, color=INK)
    return im


def draw_floor(ax: plt.Axes, temps: dict[float, np.ndarray]) -> None:
    """Panel (c): every crate's mean temperature at each setpoint, one dot per crate.

    One row per setpoint (13 at the top, lowered going down). Inside a row the four stack
    levels sit on four sub-lines, coil level at the top, so the stratification is visible.
    Dots under the 10 degC floor are filled in the accent; the rest are open.
    """
    style_axes(ax)
    n = next(iter(temps.values())).size
    level = crate_level(n)
    n_rows = len(SETPOINTS_C)
    sub = np.array([-0.27, -0.09, 0.09, 0.27])          # floor level ... coil level
    ax.axvline(FLOOR_C, color=INK, lw=LW, ls=(0, (4, 2)), zorder=1)
    ax.text(FLOOR_C - 0.08, -0.55, f"Floor {FLOOR_C:g} °C", ha="right", va="center",
            fontsize=FS, color=INK, fontweight="bold")
    for g, sp in enumerate(SETPOINTS_C):
        y0 = n_rows - 1 - g
        cm = temps[sp]
        ax.plot([sp, sp], [y0 - 0.38, y0 + 0.38], color=GREY, lw=LW, ls=(0, (1, 1.5)), zorder=1)
        ys = y0 + sub[level]
        hurt = cm < FLOOR_C
        ax.scatter(cm[~hurt], ys[~hurt], s=14, facecolor="white", edgecolor=GREY,
                   linewidth=LW, zorder=3)
        ax.scatter(cm[hurt], ys[hurt], s=14, facecolor=ACCENT, edgecolor=ACCENT,
                   linewidth=LW, zorder=4)
        n_hurt = int(hurt.sum())
        ax.text(1.06, y0, f"{n_hurt}", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=FS_LETTER, color=ACCENT if n_hurt else INK,
                fontweight="bold", clip_on=False)
        ax.text(1.08, y0, "/ 36", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=FS, color=INK, clip_on=False)
    ax.text(1.06, n_rows - 0.38, "Injured", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=FS, color=INK, fontweight="bold", clip_on=False)
    # the finding at 13 degC: coldest crate and its margin over the floor
    cold = float(temps[13.0].min())
    y_top = n_rows - 1 + sub[-1]
    ax.annotate("", (cold, y_top + 0.17), (FLOOR_C, y_top + 0.17), arrowprops=dict(
        arrowstyle="<->", color=ACCENT, lw=LW, shrinkA=0, shrinkB=0))
    ax.plot([cold] * 2, [y_top + 0.04, y_top + 0.2], color=ACCENT, lw=LW)
    ax.text(FLOOR_C + 0.02, y_top + 0.62,
            f"Coldest {cold:.2f} °C\n{cold - FLOOR_C:.2f} K above floor",
            ha="left", va="center", fontsize=FS, color=ACCENT, fontweight="bold")
    warm = float(temps[13.0].max())
    spread = warm - cold
    y_sp = n_rows - 1 - 0.5
    ax.annotate("", (cold, y_sp), (warm, y_sp), arrowprops=dict(
        arrowstyle="<->", color=ACCENT, lw=LW, shrinkA=0, shrinkB=0))
    ax.text((cold + warm) / 2, y_sp, f"Spread {spread:.2f} K", ha="center", va="center",
            fontsize=FS, color=ACCENT, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.0))
    ax.set_xlim(7.5, 13.8)
    ax.set_ylim(-0.8, n_rows + 0.1)
    ax.set_yticks([n_rows - 1 - g for g in range(n_rows)],
                  [f"{s:g} °C" for s in SETPOINTS_C])
    ax.spines["left"].set_bounds(-0.5, n_rows - 0.5)
    ax.set_xticks([8, 9, 10, 11, 12, 13])
    ax.set_xlabel("Crate mean temperature (°C)", fontsize=FS, color=INK)
    ax.set_ylabel("Setpoint (lowered going down)", fontsize=FS, color=INK)


def main() -> None:
    """Build the figure, verify glyphs, write the PNG."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    setup_fonts()
    data = json.loads((OUT_DIR / "pod_thermal_3d.json").read_text())
    field = np.load(OUT_DIR / "pod_thermal_field_steady.npy")
    mask = np.load(OUT_DIR / "pod_thermal_produce_mask.npy")
    grid = P.build_grid()
    crate_mean = np.array(data["steady_state"]["crate_mean_c"])
    ss = data["steady_state"]
    assert data["grid"]["cells"] == P.NX * P.NY * P.NZ == 8925
    assert crate_mean.size == 36 and abs(ss["coldest_crate_c"] - 10.85) < 1e-9
    assert abs(ss["spread_k"] - 2.47) < 1e-9 and abs(ss["chilling_margin_k"] - 0.85) < 1e-9
    temps = run_setpoints()

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    W, H = FIG_W_IN, FIG_H_IN

    def rect(l: float, b: float, w: float, h: float) -> tuple[float, float, float, float]:
        return (l / W, b / H, w / W, h / H)

    ax_a = fig.add_axes(rect(-0.2, 1.0, 3.0, 2.5), projection="3d")
    draw_stack(ax_a, grid, crate_mean)

    ax_b = fig.add_axes(rect(3.95, 1.25, 1.8, 2.0))
    im = draw_slice(ax_b, field, mask)
    cax = fig.add_axes(rect(5.86, 1.25, 0.11, 2.0))
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5])
    cb.ax.tick_params(labelsize=FS, colors=INK, width=LW, length=2.5)
    cb.outline.set_linewidth(LW)
    cb.set_label("Temperature (°C)", fontsize=FS, color=INK)

    ax_c = fig.add_axes(rect(7.3, 1.25, 1.75, 2.0))
    draw_floor(ax_c, temps)

    top = 3.62
    for left, letter, title in (
        (0.05, "a", "Mean temperature of 36 crates"),
        (3.3, "b", "Vertical slice through pod centre"),
        (6.55, "c", "36 crate temperatures by setpoint"),
    ):
        fig.text(left / W, top / H, letter, fontsize=FS_LETTER, fontweight="bold", color=INK,
                 ha="left", va="center")
        fig.text((left + 0.27) / W, top / H, title, fontsize=FS_TITLE, color=INK,
                 fontweight="bold", ha="left", va="center")

    def note(x: float, y: float, txt: str) -> None:
        fig.text(x / W, y / H, txt, fontsize=FS, color=GREY, ha="left", va="center")

    note(0.05, 0.60, "Colour = temperature bar in b\nEvaporator above the load, cold air pools in the top level")
    note(3.3, 0.60, "Black outline = crate · gap between = air path\n(width 55 mm, depth 45 mm)")
    note(6.55, 0.60, "1 dot = 1 crate · upper in row = evaporator level\n"
                     "filled dot = below the floor (injured) · dotted line = setpoint")
    note(0.05, 0.28,
         "Model calculation · "
         f"finite-volume transient conduction · {data['grid']['cells']:,} cells (50 mm) · backward Euler · "
         f"Ho February ambient {AMBIENT_C:g} °C")
    note(0.05, 0.10,
         f"a, b: setpoint 13 °C, steady state. c: {RUN_HOURS:g} h run per setpoint, "
         f"mean below {FLOOR_C:g} °C = chilling injury.")

    log.info("every one of %d drawn characters is in both OTFs", verify_glyphs(fig))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI, facecolor="white")
    plt.close(fig)
    log.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
