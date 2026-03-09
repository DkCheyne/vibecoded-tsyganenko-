#!/usr/bin/env python3
"""
build_docs.py — Convert Markdown documentation to a static HTML site.

Produces self-contained HTML files with:
- MathJax for LaTeX equation rendering
- Syntax-highlighted code blocks
- Navigation sidebar linking all pages
- Clean, readable scientific typography

Usage:
    python tools/build_docs.py              # build to docs/_site/
    python tools/build_docs.py --serve      # build and open local server
    python tools/build_docs.py --out /tmp/site  # custom output dir
"""

from __future__ import annotations

import argparse
import http.server
import os
import shutil
import threading
import webbrowser
from pathlib import Path
from typing import Optional

import markdown
from markdown.extensions.toc import TocExtension

REPO_ROOT = Path(__file__).parent.parent.resolve()
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_OUT = DOCS_DIR / "_site"

SKIP_DIRS = {"_site", "latex", "__pycache__"}
SKIP_FILES = {"_template.md", "README_PLACEHOLDER.md"}

SECTIONS = [
    ("Theory", "theory"),
    ("Implementation", "impl"),
    ("Verification", "verification"),
    ("Architecture", "architecture"),
]

# Minimum lines to include a file (skip near-empty stubs)
MIN_LINES = 8


def collect_pages(docs_dir: Path) -> list[dict]:
    """Walk the docs tree and collect pages with real content."""
    pages = []

    # Top-level files (README, references)
    for md in sorted(docs_dir.glob("*.md")):
        if md.name in SKIP_FILES:
            continue
        if _line_count(md) < MIN_LINES:
            continue
        pages.append({
            "path": md,
            "section": "",
            "title": _extract_title(md),
            "rel": md.name,
        })

    # Section subdirectories
    for section_label, section_dir_name in SECTIONS:
        section_dir = docs_dir / section_dir_name
        if not section_dir.is_dir():
            continue
        for md in sorted(section_dir.rglob("*.md")):
            if md.name in SKIP_FILES:
                continue
            if any(p in SKIP_DIRS for p in md.relative_to(docs_dir).parts):
                continue
            if _line_count(md) < MIN_LINES:
                continue
            pages.append({
                "path": md,
                "section": section_label,
                "title": _extract_title(md),
                "rel": str(md.relative_to(docs_dir)),
            })

    return pages


def _line_count(path: Path) -> int:
    try:
        return len(path.read_text(encoding="utf-8").splitlines())
    except Exception:
        return 0


def _extract_title(path: Path) -> str:
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("# "):
                return line.lstrip("# ").strip()
    except Exception:
        pass
    return path.stem.replace("_", " ").replace("-", " ").title()


def _relpath(from_rel: str, to_rel: str) -> str:
    """Compute a relative URL from one page to another within the site."""
    from_dir = Path(from_rel).parent
    to_path = Path(to_rel)
    try:
        return os.path.relpath(to_path, from_dir).replace(os.sep, "/")
    except ValueError:
        return to_rel


def build_nav(pages: list[dict], current_rel: str) -> str:
    """Build the HTML sidebar navigation with correct relative links."""
    sections: dict[str, list[dict]] = {}
    for p in pages:
        sections.setdefault(p["section"], []).append(p)

    current_html = current_rel.replace(".md", ".html")

    parts = []
    parts.append('<nav class="sidebar">')
    parts.append('<div class="nav-header">')
    home_href = _relpath(current_html, "README.html")
    parts.append(f'<h2><a href="{home_href}">Tsyganenko Docs</a></h2>')
    parts.append('</div>')

    # Top-level pages first
    if "" in sections:
        for p in sections[""]:
            target = p["rel"].replace(".md", ".html")
            href = _relpath(current_html, target)
            active = " active" if p["rel"] == current_rel else ""
            parts.append(f'<a class="nav-link top-level{active}" href="{href}">{p["title"]}</a>')

    # Sections
    for section_label, _ in SECTIONS:
        if section_label not in sections:
            continue
        parts.append(f'<div class="nav-section">{section_label}</div>')
        for p in sections[section_label]:
            target = p["rel"].replace(".md", ".html")
            href = _relpath(current_html, target)
            active = " active" if p["rel"] == current_rel else ""
            parts.append(f'<a class="nav-link{active}" href="{href}">{p["title"]}</a>')

    parts.append('</nav>')
    return "\n".join(parts)


def _rewrite_md_links_to_html(text: str) -> str:
    """Rewrite .md links to .html before conversion."""
    import re
    def _replace(m: re.Match) -> str:
        prefix = m.group(1)
        path = m.group(2)
        if path.startswith("http") or path.startswith("#"):
            return m.group(0)
        path = path.replace(".md", ".html")
        return f"{prefix}{path})"
    return re.sub(r"(\[[^\]]*\]\()([^)]+\.md)", _replace, text)


def convert_md(text: str) -> tuple[str, str]:
    """Convert Markdown to HTML. Returns (html_body, toc_html)."""
    text = _rewrite_md_links_to_html(text)
    md = markdown.Markdown(
        extensions=[
            "tables",
            "fenced_code",
            "codehilite",
            "footnotes",
            "attr_list",
            "def_list",
            TocExtension(permalink=True, toc_depth=3),
        ],
        extension_configs={
            "codehilite": {"css_class": "highlight", "guess_lang": False},
        },
    )
    body = md.convert(text)
    toc = getattr(md, "toc", "")
    return body, toc


def render_page(title: str, body: str, toc: str, nav: str) -> str:
    """Render a full HTML page."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — Tsyganenko Simulation</title>
<script>
MathJax = {{
  tex: {{
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
  }},
  svg: {{ fontCache: 'global' }}
}};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
<style>
:root {{
  --bg: #fafafa;
  --fg: #1a1a2e;
  --accent: #2563eb;
  --accent-light: #dbeafe;
  --sidebar-bg: #f1f5f9;
  --sidebar-w: 260px;
  --border: #e2e8f0;
  --code-bg: #f8fafc;
  --font-sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  --font-mono: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
  --font-serif: 'Georgia', 'Times New Roman', serif;
}}
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
  font-family: var(--font-serif);
  color: var(--fg);
  background: var(--bg);
  line-height: 1.7;
  font-size: 17px;
}}
.layout {{
  display: flex;
  min-height: 100vh;
}}
.sidebar {{
  width: var(--sidebar-w);
  min-width: var(--sidebar-w);
  background: var(--sidebar-bg);
  border-right: 1px solid var(--border);
  padding: 1.5rem 0;
  position: sticky;
  top: 0;
  height: 100vh;
  overflow-y: auto;
}}
.nav-header {{
  padding: 0 1.2rem 1rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0.8rem;
}}
.nav-header h2 {{
  font-family: var(--font-sans);
  font-size: 1rem;
  font-weight: 700;
}}
.nav-header a {{ color: var(--fg); text-decoration: none; }}
.nav-section {{
  font-family: var(--font-sans);
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #64748b;
  padding: 0.8rem 1.2rem 0.3rem;
}}
.nav-link {{
  display: block;
  font-family: var(--font-sans);
  font-size: 0.85rem;
  color: #475569;
  text-decoration: none;
  padding: 0.25rem 1.2rem 0.25rem 1.6rem;
  border-left: 3px solid transparent;
}}
.nav-link:hover {{ background: var(--accent-light); color: var(--accent); }}
.nav-link.active {{ border-left-color: var(--accent); color: var(--accent); font-weight: 600; }}
.nav-link.top-level {{ padding-left: 1.2rem; font-weight: 600; }}
.content {{
  flex: 1;
  max-width: 52rem;
  margin: 0 auto;
  padding: 2.5rem 3rem 4rem;
}}
h1 {{
  font-family: var(--font-sans);
  font-size: 2rem;
  font-weight: 800;
  margin-bottom: 0.5rem;
  line-height: 1.2;
  border-bottom: 2px solid var(--accent);
  padding-bottom: 0.4rem;
}}
h2 {{
  font-family: var(--font-sans);
  font-size: 1.4rem;
  font-weight: 700;
  margin-top: 2.5rem;
  margin-bottom: 0.6rem;
  color: #1e293b;
}}
h3 {{
  font-family: var(--font-sans);
  font-size: 1.1rem;
  font-weight: 600;
  margin-top: 1.8rem;
  margin-bottom: 0.4rem;
}}
p {{ margin-bottom: 1rem; }}
a {{ color: var(--accent); }}
table {{
  border-collapse: collapse;
  width: 100%;
  margin: 1.2rem 0;
  font-size: 0.92rem;
}}
th, td {{
  border: 1px solid var(--border);
  padding: 0.5rem 0.8rem;
  text-align: left;
}}
th {{ background: var(--sidebar-bg); font-family: var(--font-sans); font-weight: 600; }}
code {{
  font-family: var(--font-mono);
  font-size: 0.88em;
  background: var(--code-bg);
  padding: 0.15em 0.35em;
  border-radius: 3px;
  border: 1px solid var(--border);
}}
pre {{
  background: #1e293b;
  color: #e2e8f0;
  padding: 1rem 1.2rem;
  border-radius: 6px;
  overflow-x: auto;
  margin: 1rem 0;
  font-size: 0.88rem;
  line-height: 1.5;
}}
pre code {{
  background: none;
  border: none;
  padding: 0;
  color: inherit;
}}
blockquote {{
  border-left: 4px solid var(--accent);
  padding: 0.5rem 1rem;
  margin: 1rem 0;
  background: var(--accent-light);
  color: #1e40af;
}}
.toc {{
  background: var(--sidebar-bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 1rem 1.2rem;
  margin-bottom: 2rem;
  font-family: var(--font-sans);
  font-size: 0.88rem;
}}
.toc ul {{ list-style: none; padding-left: 1rem; }}
.toc > ul {{ padding-left: 0; }}
.toc li {{ margin: 0.2rem 0; }}
.toc a {{ color: #475569; text-decoration: none; }}
.toc a:hover {{ color: var(--accent); }}
.headerlink {{
  font-size: 0.8em;
  color: #94a3b8;
  text-decoration: none;
  margin-left: 0.3rem;
  opacity: 0;
  transition: opacity 0.15s;
}}
h2:hover .headerlink, h3:hover .headerlink {{ opacity: 1; }}
@media (max-width: 900px) {{
  .sidebar {{ display: none; }}
  .content {{ padding: 1.5rem; }}
}}
</style>
</head>
<body>
<div class="layout">
{nav}
<main class="content">
{f'<div class="toc"><strong>Contents</strong>{toc}</div>' if toc.strip() else ''}
{body}
</main>
</div>
</body>
</html>"""


def build_site(docs_dir: Path, out_dir: Path) -> list[Path]:
    """Build the full HTML site. Returns list of generated files."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    pages = collect_pages(docs_dir)
    print(f"Found {len(pages)} pages with content")

    generated = []
    for page in pages:
        md_text = page["path"].read_text(encoding="utf-8")
        body, toc = convert_md(md_text)
        nav = build_nav(pages, page["rel"])
        html = render_page(page["title"], body, toc, nav)

        out_path = out_dir / page["rel"].replace(".md", ".html")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")
        generated.append(out_path)
        print(f"  {page['rel']} → {out_path.relative_to(out_dir)}")

    # Copy index
    index = out_dir / "index.html"
    readme = out_dir / "README.html"
    if readme.exists() and not index.exists():
        shutil.copy2(readme, index)
        generated.append(index)

    print(f"\nBuilt {len(generated)} HTML pages in {out_dir}")
    return generated


def serve(directory: Path, port: int = 8080) -> None:
    """Start a simple HTTP server."""
    os.chdir(directory)
    handler = http.server.SimpleHTTPRequestHandler
    server = http.server.HTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}"
    print(f"\nServing at {url}")
    print("Press Ctrl+C to stop\n")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description="Build HTML documentation site")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
    ap.add_argument("--serve", action="store_true", help="Build and serve locally")
    ap.add_argument("--port", type=int, default=8080, help="Server port (default 8080)")
    args = ap.parse_args()

    build_site(DOCS_DIR, args.out)

    if args.serve:
        serve(args.out, args.port)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
