"""Inject Open Graph and Twitter Card metadata into the published demo report."""

from __future__ import annotations

import sys
from pathlib import Path

TITLE = "CalibraGate — Live Demo Report"
DESCRIPTION = (
    "CalibraGate report: calibrated regression verdict, judge health, "
    "contract checks and counterfactual blame for an AI agent change."
)
URL = "https://micky659.github.io/calibragate/"
IMAGE = "https://micky659.github.io/calibragate/report.png"

META_TAGS = f"""<meta property="og:type" content="website">
<meta property="og:url" content="{URL}">
<meta property="og:title" content="{TITLE}">
<meta property="og:description" content="{DESCRIPTION}">
<meta property="og:image" content="{IMAGE}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{TITLE}">
<meta name="twitter:description" content="{DESCRIPTION}">
<meta name="twitter:image" content="{IMAGE}">"""


def inject_social_meta(html_text: str) -> str:
    """Insert fixed social preview tags immediately before </head>."""
    if "</head>" not in html_text:
        raise ValueError("HTML document has no closing </head> tag")
    return html_text.replace("</head>", f"{META_TAGS}\n</head>", 1)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else Path("site/index.html")
    path.write_text(inject_social_meta(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
