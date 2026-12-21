"""GateBench charts: false merges and false blocks per gate rule, as static SVG (no plotting dependency).

    python scripts/gatebench_charts.py                      # runs GateBench (reps 120) and writes docs/img/
    python scripts/gatebench_charts.py --json gatebench.json --track b

One chart per measure (never two scales on one axis), one horizontal bar per gate, CalibraGate 0.4 in the accent
colour and the other rules in grey, values labelled at the bar ends. The figure says "simulated" in its subtitle.
"""

from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACCENT, OTHER = "#257de0", "#b4b4b4"         # categorical slot 1; neutral grey
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
SHORT = {"any_drop": "any drop blocks", "fixed_threshold": "fixed threshold", "better_worse": "better vs worse counts",
         "paired_fixed_n": "paired t-test, fixed n", "raw_wilson": "Wilson CI, raw grader",
         "evalstats_fixed_n": "grader-corrected, fixed n", "calibragate_0_2": "CalibraGate 0.2",
         "calibragate_0_4": "CalibraGate 0.4", "calibragate_0_4_sealed": "CalibraGate 0.4 + sealed holdout"}


def bar_chart(rows: list[tuple[str, float, bool]], title: str, subtitle: str) -> str:
    label_w, bar_w, row_h, top, w = 250, 420, 30, 70, 760
    h = top + row_h * len(rows) + 40
    vmax = max(0.05, max(v for _, v, _ in rows))
    vmax = min(1.0, (int(vmax * 10) + 1) / 10)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
           f'font-family="{FONT}" role="img" aria-label="{escape(title)}">',
           f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>',
           f'<text x="16" y="28" font-size="17" font-weight="600" fill="{TEXT}">{escape(title)}</text>',
           f'<text x="16" y="50" font-size="13" fill="{TEXT2}">{escape(subtitle)}</text>']
    for i in range(int(vmax * 10) + 1):  # recessive vertical grid every 10 points
        x = label_w + bar_w * (i / 10) / vmax
        out.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{h - 34}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{h - 16}" font-size="11" fill="{TEXT2}" text-anchor="middle">{i * 10}%</text>')
    for j, (name, v, hi) in enumerate(rows):
        y = top + j * row_h
        bw = max(2.0, bar_w * v / vmax)
        weight = "600" if hi else "400"
        out.append(f'<text x="{label_w - 10}" y="{y + 15}" font-size="13" font-weight="{weight}" fill="{TEXT}" '
                   f'text-anchor="end">{escape(name)}</text>')
        out.append(f'<path d="M{label_w},{y + 4} h{bw - 4:.1f} a4,4 0 0 1 4,4 v8 a4,4 0 0 1 -4,4 h-{bw - 4:.1f} z" '
                   f'fill="{ACCENT if hi else OTHER}"><title>{escape(name)}: {100 * v:.1f}%</title></path>')
        out.append(f'<text x="{label_w + bw + 6:.1f}" y="{y + 15}" font-size="12" fill="{TEXT}">{100 * v:.1f}%</text>')
    out.append("</svg>")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(ROOT))
    from calibragate import gatebench

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="a `cg x gatebench --json` file (default: run GateBench now)")
    ap.add_argument("--reps", type=int, default=120, help="PRs per track when running GateBench")
    ap.add_argument("--track", default="a", choices=sorted(gatebench.TRACKS), help="which track to chart")
    ap.add_argument("--out", default=str(ROOT / "docs" / "img"), help="output folder")
    args = ap.parse_args(argv)
    if args.json:
        raw = json.loads(Path(args.json).read_text(encoding="utf-8"))["scores"]
        scores = {tuple(k.split("|")): v for k, v in raw.items()}
    else:
        scores = gatebench.run(reps=args.reps)["scores"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    track = gatebench.TRACKS[args.track]
    for key, title in (("false_merge", "Real regressions let through"), ("false_block", "Harmless changes blocked")):
        rows = [(SHORT.get(g, gatebench.GATE_NAMES[g]), float(scores[(args.track, g)][key]), g == "calibragate_0_4")
                for g in gatebench.GATES if (args.track, g) in scores]
        svg = bar_chart(rows, title, f"GateBench track {args.track} ({track}), simulated agents and graders; lower is better")
        path = out / f"gatebench-{args.track}-{key.replace('_', '-')}.svg"
        path.write_text(svg, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
