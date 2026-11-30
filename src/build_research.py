#!/usr/bin/env python3
"""Generate ../research/index.html: the research-only portfolio.

A separate page from index.html, for research reviewers who were told not to follow a general
personal site. No awards, no leadership, no civic bios. Manuscripts first, then six flagship
builds in three tracks, then the null results, then everything else in one table.

Every figure on this page comes from meta.py and panels.html, the same sources the main page
uses, so .local/check_numbers.py covers both. Do not hand-edit ../research/index.html.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import build as B
import cv
import meta

OUT = B.SRC.parent / "research" / "index.html"
B.BASE = "../"  # this page is served from /research/, so img/ sits one level up

# Panel labels, rewritten for a reviewer reading for method rather than for outcome.
RELABEL = {"Built": "System and verification", "Result": "Key finding",
           "Basis": "Known limits", "Next": "Next step"}

TRACKS = [
    ("Calibration and machine metacognition",
     "Does a model know when it is about to be wrong, and where does the standard fix for "
     "overconfidence stop working?",
     [("temperature",), ("metamirage",)]),
    ("Physical and thermal modelling",
     "Closed-form theory checked against independent numerics, and simulations run hard enough "
     "to catch a failure before anything is built.",
     [("aegis",), ("harvestguard", "felt")]),
    ("Verifiable and clinical systems",
     "Systems whose decisions have to survive an audit: deterministic rules, signed records, "
     "leakage checks and fairness gates.",
     [("korean-pim", "olyak"), ("caravan", "ganeumja")]),
    ("Interfaces and embodied systems",
     "Hardware designed to the part number and simulated to the point where it fails, so the "
     "failure is on paper before it is in metal.",
     [("neuroswarm",), ("atsi",)]),
]

NULLS = [
    ("A registered test I failed, and published",
     "SYNAPTIC set a pass mark of under 8% average error in GDP per person over 2018 to 2023, "
     "registered before the model ran. The result was 19.2%. The test ran once, as registered, "
     "and none of the 51 pieces written that term carries a projection from the model."),
    ("A leak I found in my own numbers",
     "Caravan's accuracy figures are the ones measured after a leakage audit that found and "
     "removed 20% train and test contamination. The pre-audit numbers were higher and they were "
     "not real."),
    ("Negative results kept in the paper",
     "The ICASSP 2027 submission reports five negative results, two of them registered in "
     "advance, rather than only the groupings where the method worked."),
]


def by_id() -> dict[str, dict]:
    return {p["id"]: p for p in meta.P}


def rows_relabelled(body: str) -> str:
    pairs = re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", body, flags=re.S)
    out = []
    for i, (dt, dd) in enumerate(pairs, 1):
        label = RELABEL.get(dt.strip(), dt.strip())
        out.append(f'<div class="row"><span class="i">{i}</span><div>'
                   f'<p class="t">{label}</p><p class="d">{dd.strip()}</p></div></div>')
    return f'<div class="rows">{"".join(out)}</div>'


def card(ids: tuple[str, ...], bodies: dict[str, str], n: int, P: dict[str, dict]) -> str:
    lead = P[ids[0]]
    title = html.escape(lead["title"])
    if len(ids) > 1:
        title += ' <span class="with">with ' + html.escape(P[ids[1]]["title"]) + "</span>"

    # A drawing wider than 2:1 is unreadable in the side column, so it runs the
    # full width of the card instead. Narrow figures stay beside the text.
    figs, wide = [], []
    if lead.get("chart"):
        figs.append(B.CHARTS[lead["chart"]]())
    for f in lead.get("figs", [])[:2]:
        img = B.figure(f'<img src="{B.BASE}img/{f[0]}" width="{f[1]}" height="{f[2]}" '
                       f'loading="lazy" alt="{html.escape(f[3])}">', f[4])
        (wide if f[1] / f[2] >= 2.0 else figs).append(img)

    links, stats, blocks = [], [], []
    for j, i in enumerate(ids):
        p = P[i]
        links += p.get("links", [])
        stats += p.get("stats", [])
        sub = ""
        if j:
            sub = f'<p class="group">{html.escape(p["title"])}</p>'
        blocks.append(sub + rows_relabelled(bodies[i]))

    linkrow = "".join(f'<a href="{u}" target="_blank" rel="noopener">{t} &rarr;</a>' for t, u in links)
    left = "".join(blocks)
    right = f'<div class="figs">{"".join(figs)}</div>' if figs else ""
    inner = (B.head(f"{n:02d}", title, lead["tagline"])
             + f'<p class="tag">{html.escape(lead["tag"][0])}</p>'
             + (f'<div class="linkrow">{linkrow}</div>' if linkrow else "")
             + f'<div class="grid{"" if right else " one"}">{left}{right}</div>'
             + (f'<div class="drawing">{"".join(wide)}</div>' if wide else "")
             + B.strip(stats[:4]))
    return B.sheet("f-" + ids[0], lead["title"], inner)


def workbench(used: set[str], P: dict[str, dict]) -> str:
    rest = [p for p in meta.P if p["id"] not in used]
    rows = []
    for p in rest:
        s = p.get("stats", [])
        num = f'{html.escape(s[0][0])} <span>{html.escape(s[0][1])}</span>' if s else ""
        word, cls = B.STATUS.get(p["tag"][1], ("", "s-plan"))
        rows.append(f'<tr><th scope="row"><a href="../index.html#{p["id"]}">'
                    f'{html.escape(p["title"])}</a></th>'
                    f'<td>{html.escape(p["short"])}</td>'
                    f'<td class="wnum">{num}</td>'
                    f'<td><span class="fpill {cls}">{word}</span></td></tr>')
    table = ('<div class="wbench"><table><caption class="vh">Exploratory and early-stage work</caption>'
             '<thead><tr><th scope="col">Project</th><th scope="col">Question</th>'
             '<th scope="col">Measure</th><th scope="col">Stage</th></tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>')
    return B.sheet("workbench", "Workbench",
                   B.head("", "Workbench",
                          f"The other {len(rest)} projects, listed so the breadth is on the record "
                          "without a reviewer having to scroll through it. Each links to its full "
                          "write-up on the general portfolio.")
                   + table)


def main() -> None:
    bodies = B.panels()
    P = by_id()

    header = B.sheet("top-head", "Research",
                     '<div class="head"><h2>Dayeon Kang<br><span class="focus">Machine '
                     'metacognition &middot; thermal modelling &middot; verifiable systems</span></h2></div>'
                     '<p class="lede big">Does a system know when it is about to be wrong?</p>'
                     '<p class="lede">One question, carried through calibration theory, a closed-form '
                     'power law, and systems whose decisions have to survive an audit. Every entry '
                     'states what was measured, what was only simulated and what is still a plan.</p>'
                     '<div class="linkrow">'
                     '<a href="https://github.com/dayeon603-pixel" target="_blank" rel="noopener">GitHub &rarr;</a>'
                     '<a href="https://orcid.org/0009-0006-4481-0277" target="_blank" rel="noopener">ORCID 0009-0006-4481-0277 &rarr;</a>'
                     '<a href="https://dayeon603-pixel.github.io/MetaMirage/dashboard.html" target="_blank" rel="noopener">Live dashboard &rarr;</a>'
                     '<a href="mailto:dayeon603@gmail.com">dayeon603@gmail.com &rarr;</a>'
                     '</div>')

    papers = B.sheet("manuscripts", "Manuscripts",
                     B.head("", "Manuscripts and submissions",
                            f"{len(cv.PAPERS)} manuscripts with their real status. Nothing here is "
                            "described as published.")
                     + B.rows_plain(list(cv.PAPERS)))

    used: set[str] = set()
    track_blocks, n = [], 1
    for t, (label, lede, cards) in enumerate(TRACKS, 1):
        # No ghost watermark on a track divider: the long titles collide with the kicker.
        heads = B.sheet(f"track{t}", "",
                        B.head("", label, lede, f"Track {t:02d} &middot; {len(cards)} builds"), "div")
        block = [heads]
        for ids in cards:
            used.update(ids)
            block.append(card(ids, bodies, n, P))
            n += 1
        track_blocks.append("\n".join(block))

    nulls = B.sheet("integrity", "Integrity",
                    B.head("", "Null results and corrections",
                           "The pass marks I missed and the mistakes I found in my own work. "
                           "They are on this page for the same reason the results are.")
                    + B.rows_plain([(a, b) for a, b in NULLS]))

    nav = "".join(f'<a href="#{i}">{l}</a>' for i, l in
                  [("manuscripts", "Manuscripts"), ("track1", "Calibration"),
                   ("track2", "Physical"), ("track3", "Verifiable"),
                   ("track4", "Interfaces"), ("integrity", "Null results"),
                   ("workbench", "Workbench")])
    nav += '<a href="../index.html">Full portfolio &rarr;</a>'

    page = (B.SRC / "app_shell.html").read_text(encoding="utf-8")
    page = page.replace("{{TITLE}}", "Dayeon Kang &mdash; Research")
    page = page.replace("{{DESC}}", "Research portfolio: calibration and machine metacognition, "
                        "thermal and physical modelling, verifiable systems and embodied interfaces. "
                        "Manuscripts, eight flagship builds with their verification, and the null results.")
    page = page.replace("{{OGDESC}}", "Calibration, thermal modelling and verifiable systems.")
    page = page.replace("{{OGURL}}", "https://dayeon603-pixel.github.io/research/")
    page = page.replace("{{MARK}}", "RESEARCH 2026")
    page = page.replace("{{NAV}}", nav)
    page = page.replace("{{MAIN}}", "\n".join([header, papers] + track_blocks + [nulls, workbench(used, P)]))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes), {n - 1} flagship cards, "
          f"{len(meta.P) - len(used)} in the workbench")


if __name__ == "__main__":
    main()
