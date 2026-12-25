"""Inject Open Graph and Twitter Card metadata into the published demo report HTML.

    python scripts/add_social_meta.py site/index.html \
        --url https://micky659.github.io/calibragate/ \
        --image https://micky659.github.io/calibragate/report.png \
        --image-file docs/report.png

This runs only in the GitHub Pages publishing job so locally generated reports
stay self-contained and never carry CalibraGate's demo metadata or image.
"""

from __future__ import annotations

import argparse
import html
import mimetypes
import re
import struct
from pathlib import Path
from urllib.parse import urlparse

_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_DESC_RE = re.compile(
    r"""<meta\s+name=["']description["']\s+content=["']([^"']*)["']\s*/?>""",
    re.IGNORECASE,
)
_HEAD_CLOSE_RE = re.compile(r"</head>", re.IGNORECASE)
_EXISTING_SOCIAL_RE = re.compile(
    r"""<meta\s+(?:property=["']og:[^"']*["']|name=["']twitter:[^"']*["'])\s+content=["'][^"']*["']\s*/?>\r?\n?""",
    re.IGNORECASE,
)
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _is_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _png_dimensions(path: Path) -> tuple[int, int] | None:
    try:
        data = path.read_bytes()[:24]
    except OSError:
        return None
    if len(data) < 24 or data[:8] != _PNG_SIG or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return (width, height) if width > 0 and height > 0 else None


def _extract_title(doc: str) -> str | None:
    match = _TITLE_RE.search(doc)
    if not match:
        return None
    text = html.unescape(match.group(1)).strip()
    return text or None


def _extract_description(doc: str) -> str | None:
    match = _DESC_RE.search(doc)
    if not match:
        return None
    text = html.unescape(match.group(1)).strip()
    return text or None


def _meta(attr: str, key: str, value: str) -> str:
    return f'<meta {attr}="{key}" content="{html.escape(value, quote=True)}">'


def build_social_meta_tags(
    *,
    url: str,
    title: str | None = None,
    description: str | None = None,
    image_url: str | None = None,
    image_type: str | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    image_alt: str | None = None,
) -> list[str]:
    """Build Open Graph and Twitter Card <meta> tags with proper HTML escaping."""
    clean_url = url.strip()
    if not _is_http_url(clean_url):
        raise ValueError(f"Page URL must be an absolute http(s) URL, got: {url!r}")

    clean_title = title.strip() if title else None
    clean_desc = description.strip() if description else None
    clean_image = image_url.strip() if image_url else None
    if clean_image and not _is_http_url(clean_image):
        raise ValueError(f"Image URL must be an absolute http(s) URL, got: {image_url!r}")

    tags = [
        _meta("property", "og:type", "website"),
        _meta("property", "og:url", clean_url),
    ]
    if clean_title:
        tags.append(_meta("property", "og:title", clean_title))
    if clean_desc:
        tags.append(_meta("property", "og:description", clean_desc))
    if clean_image:
        tags.append(_meta("property", "og:image", clean_image))
        guessed = image_type or mimetypes.guess_type(urlparse(clean_image).path)[0]
        if guessed and guessed.startswith("image/"):
            tags.append(_meta("property", "og:image:type", guessed))
        if image_width and image_height:
            tags.append(_meta("property", "og:image:width", str(image_width)))
            tags.append(_meta("property", "og:image:height", str(image_height)))
        if image_alt and image_alt.strip():
            tags.append(_meta("property", "og:image:alt", image_alt.strip()))

    tags.append(_meta("name", "twitter:card", "summary_large_image" if clean_image else "summary"))
    if clean_title:
        tags.append(_meta("name", "twitter:title", clean_title))
    if clean_desc:
        tags.append(_meta("name", "twitter:description", clean_desc))
    if clean_image:
        tags.append(_meta("name", "twitter:image", clean_image))
        if image_alt and image_alt.strip():
            tags.append(_meta("name", "twitter:image:alt", image_alt.strip()))
    return tags


def inject_social_meta(
    html_text: str,
    *,
    url: str,
    title: str | None = None,
    description: str | None = None,
    image_url: str | None = None,
    image_file: Path | None = None,
    image_alt: str | None = None,
) -> str:
    """Insert Open Graph and Twitter Card tags before </head>, preserving everything else."""
    if not _HEAD_CLOSE_RE.search(html_text):
        raise ValueError("HTML document has no closing </head> tag")

    resolved_title = title if title is not None else _extract_title(html_text)
    resolved_desc = description if description is not None else _extract_description(html_text)

    resolved_image = image_url
    width: int | None = None
    height: int | None = None
    if image_file is not None:
        if image_file.is_file():
            dims = _png_dimensions(image_file)
            if dims:
                width, height = dims
        else:
            resolved_image = None

    tags = build_social_meta_tags(
        url=url,
        title=resolved_title,
        description=resolved_desc,
        image_url=resolved_image,
        image_width=width,
        image_height=height,
        image_alt=image_alt,
    )
    cleaned = _EXISTING_SOCIAL_RE.sub("", html_text)
    block = "\n".join(tags) + "\n"
    return _HEAD_CLOSE_RE.sub(lambda m: block + m.group(0), cleaned, count=1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("html_path", type=Path, help="HTML file to update in place")
    ap.add_argument("--url", required=True, help="Absolute public URL of the published page")
    ap.add_argument("--title", default=None, help="Override og:title / twitter:title (default: <title>)")
    ap.add_argument(
        "--description",
        default=None,
        help="Override og:description / twitter:description (default: <meta name=description>)",
    )
    ap.add_argument("--image", default=None, help="Absolute public URL of the preview image")
    ap.add_argument(
        "--image-file",
        type=Path,
        default=None,
        help="Local image file; omitted if missing, PNG dimensions read when present",
    )
    ap.add_argument("--image-alt", default=None, help="Alt text for og:image:alt / twitter:image:alt")
    args = ap.parse_args(argv)

    original = args.html_path.read_text(encoding="utf-8")
    updated = inject_social_meta(
        original,
        url=args.url,
        title=args.title,
        description=args.description,
        image_url=args.image,
        image_file=args.image_file,
        image_alt=args.image_alt,
    )
    args.html_path.write_text(updated, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
