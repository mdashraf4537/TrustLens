"""Export TrustLens Submission Markdown to a clean, styled PDF.

Uses pure Python Markdown -> styled HTML conversion + headless Chrome/Edge
(--print-to-pdf) for crisp typography, clean tables, and clickable links.
"""

from __future__ import annotations

import argparse
import html
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "docs" / "milestone_01" / "MILESTONE_01_SUBMISSION.md"
PDF_PATH = ROOT / "docs" / "milestone_01" / "TrustLens_Milestone_01_Submission.pdf"

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
@page {
  size: A4;
  margin: 13mm 14mm 13mm 14mm;
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  font-size: 9.1pt;
  line-height: 1.42;
  color: #1a202c;
  margin: 0;
  padding: 0;
}
.header-banner {
  background: #0f2942;
  color: #ffffff;
  padding: 16px 20px;
  border-radius: 6px;
  margin-bottom: 14px;
}
.header-banner .eyebrow {
  font-size: 7.8pt;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #7dd3fc;
  font-weight: 600;
  margin-bottom: 4px;
}
.header-banner h1 {
  font-size: 17pt;
  margin: 0 0 4px 0;
  color: #ffffff;
  border: none;
  padding: 0;
}
.header-banner .subtitle {
  font-size: 9.2pt;
  color: #cbd5e1;
  margin: 0;
}
h2 {
  font-size: 12pt;
  color: #0f2942;
  border-bottom: 1.5px solid #0d9488;
  padding-bottom: 3px;
  margin-top: 16px;
  margin-bottom: 8px;
  page-break-after: avoid;
}
h3 {
  font-size: 10.2pt;
  color: #1e3a5f;
  margin-top: 11px;
  margin-bottom: 5px;
  page-break-after: avoid;
}
p { margin: 5px 0 7px 0; }
ul, ol { margin: 4px 0 8px 0; padding-left: 18px; }
li { margin-bottom: 3.5px; }
a { color: #0369a1; text-decoration: none; }
code {
  font-family: "Cascadia Code", Consolas, "Courier New", monospace;
  font-size: 8.1pt;
  background: #f1f5f9;
  color: #0f172a;
  padding: 1px 4px;
  border-radius: 3px;
  overflow-wrap: break-word;
}
pre {
  font-family: "Cascadia Code", Consolas, "Courier New", monospace;
  font-size: 7.9pt;
  background: #0f172a;
  color: #e2e8f0;
  padding: 8px 10px;
  border-radius: 5px;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 6px 0 9px 0;
}
th code {
  background: rgba(255, 255, 255, 0.16);
  color: #ffffff;
}
blockquote {
  margin: 8px 0;
  padding: 8px 12px;
  background: #f8fafc;
  border-left: 3.5px solid #0d9488;
  color: #334155;
  font-size: 9pt;
  border-radius: 0 4px 4px 0;
  page-break-inside: avoid;
}
hr {
  border: none;
  border-top: 1px solid #e2e8f0;
  margin: 12px 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8px 0 10px 0;
  font-size: 8.4pt;
  page-break-inside: avoid;
}
th {
  background: #0f2942;
  color: #ffffff;
  font-weight: 600;
  text-align: left;
  padding: 6px 7px;
  border: 1px solid #0f2942;
}
td {
  padding: 5.5px 7px;
  border: 1px solid #cbd5e1;
  vertical-align: top;
}
tr:nth-child(even) td {
  background: #f8fafc;
}
.meta-box {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 5px;
  padding: 9px 12px;
  margin-bottom: 10px;
  font-size: 8.9pt;
}
.meta-box p { margin: 2px 0; }
.footer-note {
  margin-top: 16px;
  padding-top: 8px;
  border-top: 1px solid #cbd5e1;
  font-size: 8pt;
  color: #64748b;
  text-align: center;
}
"""


def render_inline(text: str) -> str:
    """Convert inline markdown (code, links, bold, italic, escaped $) to HTML."""
    # Unescape markdown dollar signs for clean PDF rendering
    text = text.replace(r"\$", "$")

    # Protect inline code spans first
    code_tokens: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, text)

    # Escape remaining HTML characters
    text = html.escape(text)

    # Markdown links [label](url)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<a href="\2">\1</a>',
        text,
    )
    # Bold **...**
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    # Italic *...* or _..._
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    # Restore code spans
    for idx, snippet in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", snippet)
    return text


def markdown_to_html(
    md_text: str,
    *,
    doc_title: str = "TrustLens — Milestone 01 Submission",
    footer_label: str = "TrustLens V1 · Milestone 01 Progress Submission · Md Ashraf",
) -> str:
    lines = md_text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    in_ul = False
    in_ol = False
    in_meta = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip blank lines
        if not stripped:
            close_lists()
            if in_meta:
                out.append("</div>")
                in_meta = False
            i += 1
            continue

        # Top H1 banner
        if stripped.startswith("# ") and i == 0:
            title = stripped[2:].strip()
            out.append(
                '<div class="header-banner">'
                '<div class="eyebrow">Superbuilt AI Fellowship · Progress Submission</div>'
                f"<h1>{html.escape(title)}</h1>"
                '<p class="subtitle">Offline Regression Evaluation, Calibrated LLM-as-Judge &amp; Blinded Human Evidence</p>'
                "</div>"
            )
            in_meta = True
            out.append('<div class="meta-box">')
            i += 1
            continue

        # Close metadata box when disclaimer/hr/heading arrives
        if in_meta and (stripped.startswith(">") or stripped.startswith("---") or stripped.startswith("##")):
            out.append("</div>")
            in_meta = False

        # Horizontal rule
        if stripped == "---":
            close_lists()
            out.append("<hr/>")
            i += 1
            continue

        # Headings
        if stripped.startswith("## "):
            close_lists()
            out.append(f"<h2>{render_inline(stripped[3:].strip())}</h2>")
            i += 1
            continue
        if stripped.startswith("### "):
            close_lists()
            out.append(f"<h3>{render_inline(stripped[4:].strip())}</h3>")
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            close_lists()
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            out.append(f"<pre>{html.escape(chr(10).join(code_lines))}</pre>")
            continue

        # Blockquote
        if stripped.startswith(">"):
            close_lists()
            bq_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                bq_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote>{render_inline(' '.join(bq_lines))}</blockquote>")
            continue

        # Markdown table
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            close_lists()
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for a in align_cells:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1

            table_html = ["<table><thead><tr>"]
            for idx, cell in enumerate(header_cells):
                al = aligns[idx] if idx < len(aligns) else "left"
                table_html.append(f'<th style="text-align:{al}">{render_inline(cell)}</th>')
            table_html.append("</tr></thead><tbody>")
            for row in rows:
                table_html.append("<tr>")
                for idx, cell in enumerate(row):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    table_html.append(f'<td style="text-align:{al}">{render_inline(cell)}</td>')
                table_html.append("</tr>")
            table_html.append("</tbody></table>")
            out.append("".join(table_html))
            continue

        # Unordered list
        if stripped.startswith("* ") or stripped.startswith("- "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{render_inline(stripped[2:].strip())}</li>")
            i += 1
            continue

        # Ordered list (preserve exact number from markdown when interrupted by sub-bullets)
        ol_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if ol_match:
            num = int(ol_match.group(1))
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append(f'<ol start="{num}">')
                in_ol = True
            out.append(f"<li>{render_inline(ol_match.group(2).strip())}</li>")
            i += 1
            continue

        # Paragraph
        close_lists()
        out.append(f"<p>{render_inline(stripped)}</p>")
        i += 1

    close_lists()
    if in_meta:
        out.append("</div>")

    body = "\n".join(out)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(doc_title)}</title>"
        f"<style>{CSS}</style></head><body>{body}"
        f'<div class="footer-note">{html.escape(footer_label)} · '
        '<a href="https://github.com/mdashraf4537/TrustLens">github.com/mdashraf4537/TrustLens</a></div>'
        "</body></html>"
    )


def find_browser() -> Path:
    for path in BROWSER_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError("Neither Chrome nor Edge was found for headless PDF rendering.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TrustLens submission Markdown to styled PDF.")
    parser.add_argument("--md", type=Path, default=MD_PATH, help="Source Markdown file.")
    parser.add_argument("--pdf", type=Path, default=PDF_PATH, help="Destination PDF file.")
    parser.add_argument("--title", type=str, default="TrustLens — Milestone 01 Submission")
    parser.add_argument(
        "--footer",
        type=str,
        default="TrustLens V1 · Milestone 01 Progress Submission · Md Ashraf",
    )
    args = parser.parse_args()

    md_path = args.md.resolve()
    pdf_path = args.pdf.resolve()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    md_text = md_path.read_text(encoding="utf-8")
    html_doc = markdown_to_html(md_text, doc_title=args.title, footer_label=args.footer)
    browser = find_browser()

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "submission.html"
        html_path.write_text(html_doc, encoding="utf-8")

        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True)

    print(f"Exported PDF -> {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
