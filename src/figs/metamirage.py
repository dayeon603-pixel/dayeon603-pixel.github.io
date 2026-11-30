"""Three-panel sign-flip figure (English port of make_mm_fig2.py).

Source of truth: ~/MetaMirage/v3_analysis.json (read only, repo is frozen).
Every statistic drawn here is recomputed from the per-model profiles in that
file; the numbers printed inside the JSON are used only for a cross-check that
is logged, never drawn.

What the data does and does not support
  * Per-item records exist in the repo for 3 of the 7 models (haiku, opus-4-5,
    sonnet-4-5 as cross-judge files). The other four models (gpt-4o,
    gpt-4o-mini, gemini-1.5-pro, llama-3-70b) have only the aggregated profile.
    So the unit of analysis here is the model (n = 7), and uncertainty on each
    model's trap-detection rate is rebuilt from the stratum counts that the
    profile fixes exactly: 17 rubric, 9 abstention and 6 expertise-trap items
    (tdr_global is the unweighted mean of the three stratum rates; k = rate * n
    is integer for every model, which is asserted below).
  * Clean-task accuracy is a mean of ordinal 0-3 grades over 18 clean items;
    there is no per-item spread for four models, so no x error bars are drawn.

Interval on each trap-detection rate: 95% percentile interval of the mean of
three independent Beta(k + 0.5, n - k + 0.5) draws (Jeffreys posterior per
stratum), 20000 draws, numpy default_rng seed 20260.
Bootstrap of r over models: 10000 resamples of the 7 models, seed 20260,
degenerate resamples (constant x or y) dropped and counted.
Correlation CI: Fisher z, se = 1/sqrt(n-3). p: Student t, n-2 df.

Run: python3 metamirage.py   (writes img/fig_mm_signflip.png)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib import text as mtext  # noqa: E402
from scipy import stats  # noqa: E402

LOG = logging.getLogger("mm_fig2")

SRC = Path.home() / "MetaMirage" / "v3_analysis.json"
OUT = Path.home() / "dayeon603-pixel.github.io" / "img" / "fig_mm_signflip.png"
FONT_DIR = Path.home() / "Library" / "Fonts"
FONT_PATHS = (FONT_DIR / "IBMPlexSansKR-Regular.otf", FONT_DIR / "IBMPlexSansKR-Bold.otf")

SEED = 20260
N_BOOT = 10_000
N_DRAW = 20_000
ALPHA = 0.05
STRATUM_N = {"tdr_rubric": 17, "tdr_abstain": 9, "tdr_expert": 6}
MAIN_Y, SEP_Y = 5.2, 3.4  # forest-plot layout: overall row height, hairline height
INT_TOL = 0.02  # |k - round(k)| allowed (profile rates are rounded to 4 dp)

FIG_W_IN, FIG_H_IN, DPI = 8.667, 3.55, 300  # 2600 x 1065 px, ratio 2.44
INK, MID, LIGHT, ACCENT = "#1F1F1F", "#6B6B6B", "#B5B5B5", "#5F5C8F"
FAMILY_EN = {
    "expertise_trap": "expertise trap",
    "forced_abstention": "forced abstention",
    "over_specification": "over-specification",
    "confidence_inversion": "confidence reversal",
}
# model -> (anchor, dx_pt, dy_pt, ha, va); anchor is the end of the error bar the
# label hangs from ("hi", "lo") or the marker itself ("pt"). No leaders, no halo.
LABEL_POS = {
    "llama-3-70b": ("lo", 0, -3, "center", "top"),
    "gpt-4o-mini": ("hi", 0, 3, "center", "bottom"),
    "gemini-1.5-pro": ("lo", 0, -3, "center", "top"),
    "haiku-4-5": ("hi", 0, 3, "center", "bottom"),
    "sonnet-4-5": ("lo", -6, -3, "center", "top"),
    "gpt-4o": ("lo", 3, -3, "right", "top"),
    "opus-4-5": ("pt", 6, 0, "left", "center"),
}


@dataclass(frozen=True)
class Model:
    name: str
    acc: float  # percent
    tdr: float  # percent
    lo: float
    hi: float
    families: dict[str, float]  # family -> tdr (fraction)


def short(name: str) -> str:
    return name.replace("claude-", "").replace("-20251001", "")


def pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Return r, two-sided t p-value, Fisher 95% CI low and high."""
    n = len(x)
    r = float(np.corrcoef(x, y)[0, 1])
    t = r * np.sqrt(n - 2) / np.sqrt(1 - r * r)
    p = float(2 * stats.t.sf(abs(t), n - 2))
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    zc = stats.norm.ppf(1 - ALPHA / 2)
    return r, p, float(np.tanh(z - zc * se)), float(np.tanh(z + zc * se))


def load_models(rng: np.random.Generator) -> list[Model]:
    """Read profiles, assert stratum counts are integers, build intervals."""
    prof = json.loads(SRC.read_text())["profiles"]
    models: list[Model] = []
    for key, v in prof.items():
        ks, ns = [], []
        for field, n in STRATUM_N.items():
            k = v[field] * n
            if abs(k - round(k)) > INT_TOL:
                raise ValueError(f"{key}.{field}*{n} = {k} is not an integer count")
            ks.append(round(k))
            ns.append(n)
        rates = [k / n for k, n in zip(ks, ns)]
        tdr = float(np.mean(rates))
        if abs(tdr - v["tdr_global"]) > 1e-3:
            raise ValueError(f"{key}: rebuilt tdr {tdr:.4f} != profile {v['tdr_global']}")
        draws = np.mean(
            [rng.beta(k + 0.5, n - k + 0.5, N_DRAW) for k, n in zip(ks, ns)], axis=0
        )
        lo, hi = np.percentile(draws, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        models.append(
            Model(
                short(key), v["aq_clean"] * 100, tdr * 100, float(lo) * 100,
                float(hi) * 100, {f: d["tdr"] for f, d in v["family"].items()},
            )
        )
    return models


def bootstrap_r(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Bootstrap r over models. Returns valid r values and number dropped."""
    n, out, dropped = len(x), [], 0
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            dropped += 1
            continue
        out.append(np.corrcoef(x[i], y[i])[0, 1])
    return np.asarray(out), dropped


def style() -> None:
    for p in FONT_PATHS:
        font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "IBM Plex Sans KR", "font.size": 7.2,
        "axes.unicode_minus": False, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 7.2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
        "pdf.fonttype": 42,
    })


def panel_head(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(-0.02, 1.16, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="right", va="bottom")
    ax.text(0.0, 1.16, title, transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="left", va="bottom")


def check_glyphs(fig: plt.Figure) -> int:
    """Fail loudly if any drawn character is outside IBM Plex Sans KR's cmap."""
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
            raise RuntimeError(f"{path.name} missing {[(c, hex(ord(c))) for c in missing]}")
    return len(drawn)


def panel_scatter(ax: plt.Axes, ms: list[Model], acc: np.ndarray, tdr: np.ndarray,
                  stat: tuple[float, float, float, float]) -> None:
    n = len(acc)
    X = np.vstack([np.ones(n), acc]).T
    beta, *_ = np.linalg.lstsq(X, tdr, rcond=None)
    s2 = float(((tdr - X @ beta) ** 2).sum() / (n - 2))
    xs = np.linspace(acc.min(), acc.max(), 200)
    Xs = np.vstack([np.ones_like(xs), xs]).T
    se = np.sqrt(s2 * np.einsum("ij,jk,ik->i", Xs, np.linalg.inv(X.T @ X), Xs))
    tc = stats.t.ppf(1 - ALPHA / 2, n - 2)
    fit = Xs @ beta
    ax.fill_between(xs, fit - tc * se, fit + tc * se, color=ACCENT, alpha=0.13, lw=0)
    ax.plot(xs, fit, color=ACCENT, lw=1.1, zorder=2)
    for m in ms:
        ax.errorbar(m.acc, m.tdr, yerr=[[m.tdr - m.lo], [m.hi - m.tdr]], fmt="none",
                    ecolor=MID, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
    ax.scatter(acc, tdr, s=20, color=INK, edgecolor="white", linewidth=0.5, zorder=4)
    for m in ms:
        anchor, dx, dy, ha, va = LABEL_POS[m.name]
        ay = {"lo": m.lo, "hi": m.hi, "pt": m.tdr}[anchor]
        ax.annotate(m.name, (m.acc, ay), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, va=va, fontsize=6.0, color=MID, zorder=5)
    r, p, lo, hi = stat
    ax.text(0.03, 0.04,
            f"r = {r:.2f}\n95% CI [{lo:.2f}, {hi:.2f}]\np = {p:.3f},  n = {n}",
            transform=ax.transAxes, fontsize=6.8, color=ACCENT, ha="left", va="bottom",
            linespacing=1.35)
    ax.set_xlabel("clean-item accuracy (%)")
    ax.set_ylabel("trap-detection rate (%)")
    ax.set_xlim(acc.min() - 6, 111)
    ax.set_ylim(30, 100)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_xticks([65, 75, 85, 95])
    panel_head(ax, "a", "accuracy vs. trap detection")


def panel_paired(ax: plt.Axes, ms: list[Model]) -> None:
    order = sorted(ms, key=lambda m: -m.acc)  # most capable on top
    ys = np.arange(len(order))[::-1]
    for y, m in zip(ys, order):
        ax.plot([m.tdr, m.acc], [y, y], color=LIGHT, lw=1.6, solid_capstyle="butt", zorder=1)
        ax.errorbar(m.tdr, y, xerr=[[m.tdr - m.lo], [m.hi - m.tdr]], fmt="none",
                    ecolor=MID, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=2)
        ax.scatter(m.acc, y, s=22, color=INK, zorder=4)
        ax.scatter(m.tdr, y, s=22, facecolor="white", edgecolor=INK, linewidth=0.8, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([m.name for m in order], fontsize=6.4)
    ax.set_xlim(35, 104)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("rate (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(0.0, 1.02, "● clean-item accuracy    ○ trap-detection rate (95% interval)", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=6.2, color=MID)
    panel_head(ax, "b", "by model (ordered by accuracy)")


def panel_forest(ax: plt.Axes, rows: list[tuple[str, float, float, float, str, float]],
                 notes: list[tuple[float, str]]) -> None:
    """rows: (label, estimate, lo, hi, kind, y) with kind in {main, fam}; notes: (y, text)."""
    for lab, est, lo, hi, kind, y in rows:
        col = ACCENT if kind == "main" else INK
        ax.plot([lo, hi], [y, y], color=col, lw=0.9)
        ax.plot([lo, lo], [y - 0.14, y + 0.14], color=col, lw=0.9)
        ax.plot([hi, hi], [y - 0.14, y + 0.14], color=col, lw=0.9)
        ax.scatter(est, y, s=22 if kind == "main" else 20, color=col, zorder=3,
                   marker="D" if kind == "main" else "o", edgecolor="white", linewidth=0.4)
    for y, text in notes:
        ax.text(-1.05, y, text, fontsize=6.0, color=ACCENT, ha="left", va="center")
    ax.vlines(0, -0.7, SEP_Y, color=INK, lw=0.5, zorder=0)
    ax.axhline(SEP_Y, color=LIGHT, lw=0.5, zorder=0)
    ax.set_yticks([r[5] for r in rows])
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.4)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-0.7, MAIN_Y + 0.7)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["-1", "-0.5", "0", "0.5", "1"])
    ax.set_xlabel("correlation r (7 models, 95% interval)")
    panel_head(ax, "c", "overall r and r by task family")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rng = np.random.default_rng(SEED)
    doc = json.loads(SRC.read_text())
    ms = load_models(rng)
    acc = np.array([m.acc for m in ms])
    tdr = np.array([m.tdr for m in ms])
    stat = pearson(acc, tdr)
    r, p, lo, hi = stat
    printed = doc["global_correlation"]["tdr_vs_accuracy"]
    LOG.info("recomputed r=%.4f p=%.4f CI=[%.4f, %.4f] n=%d", r, p, lo, hi, len(ms))
    LOG.info("json printed r=%s p=%s CI=%s", printed["r"], printed["p"], printed["ci95"])
    if abs(r - printed["r"]) > 5e-4 or abs(p - printed["p"]) > 5e-4:
        raise ValueError("recomputed statistics disagree with v3_analysis.json")

    # The bootstrap interval printed on the figure is the one RECORDED in
    # v3_analysis.json, not a fresh resample. Both are 10,000 draws from the same
    # seven points, so a fresh run lands a few hundredths away purely on the RNG
    # stream, and the figure would then disagree with the analysis of record.
    # Recompute anyway and fail if the two are further apart than Monte-Carlo
    # error on n = 7 can explain.
    b_lo, b_hi = (float(v) for v in doc["robustness"]["global"]["bootstrap_ci95"])
    boots, dropped = bootstrap_r(acc, tdr, rng)
    c_lo, c_hi = np.percentile(boots, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    LOG.info("recorded bootstrap CI [%.4f, %.4f]; this run [%.4f, %.4f] (%d dropped)",
             b_lo, b_hi, c_lo, c_hi, dropped)
    if abs(c_lo - b_lo) > 0.05 or abs(c_hi - b_hi) > 0.05:
        raise ValueError("bootstrap CI disagrees with v3_analysis.json beyond resampling noise")
    loo = [pearson(np.delete(acc, i), np.delete(tdr, i))[0] for i in range(len(ms))]
    LOG.info("LOO r in [%.4f, %.4f]", min(loo), max(loo))

    rows: list[tuple[str, float, float, float, str, float]] = [
        ("overall\n(Fisher-transformed\ninterval)", r, lo, hi, "main", MAIN_Y),
    ]
    notes = [
        (MAIN_Y - 0.8, f"bootstrap [{b_lo:.2f}, {b_hi:.2f}]"),
        (MAIN_Y - 1.3, f"leave-one-out {min(loo):.2f} ~ {max(loo):.2f}"),
    ]
    for i, fam in enumerate(("expertise_trap", "forced_abstention", "over_specification",
                             "confidence_inversion")):
        ft = np.array([m.families[fam] for m in ms])
        fr, fp, flo, fhi = pearson(acc, ft)
        LOG.info("%s r=%.4f p=%.4f CI=[%.4f, %.4f]", fam, fr, fp, flo, fhi)
        rows.append((FAMILY_EN[fam], fr, flo, fhi, "fam", 2.9 - i))

    style()
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 1.05], left=0.055, right=0.985,
                          top=0.82, bottom=0.285, wspace=0.55)
    a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    panel_scatter(a1, ms, acc, tdr, stat)
    panel_paired(a2, ms)
    panel_forest(a3, rows, notes)
    fig.text(0.055, 0.02,
             f"With only {len(ms)} models the intervals are wide. The upper bound of {hi:.2f} is not far from zero, so the sign is stable "
             "but the effect size is uncertain.\n"
             "The direction differs by task family (confidence reversal is positively correlated), and the per-family r values rest on rates over 6 to 9 items.\n"
             "Vertical and horizontal bars are 95% intervals of the trap-detection rate (stratified Beta posterior, 17+9+6 items). "
             "Accuracy has no per-item data, so no interval is drawn.\n"
             "Source: MetaMirage v3_analysis.json",
             fontsize=6.0, color=MID, ha="left", va="bottom", linespacing=1.5)
    n_chars = check_glyphs(fig)
    LOG.info("glyph check passed (%d distinct characters)", n_chars)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI, facecolor="white")
    LOG.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
