"""Deterministic builder for TrustLens frozen corpus (manifest + passages).

Reads raw Markdown files from corpus/raw/, splits them into self-contained
heading-aware passages (~120-250 words), and writes:
  - corpus/passages.json
  - corpus/corpus_manifest.json

Re-running this script on unchanged raw files produces byte-identical outputs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "corpus" / "raw"
PASSAGES_PATH = ROOT / "corpus" / "passages.json"
MANIFEST_PATH = ROOT / "corpus" / "corpus_manifest.json"

CORPUS_VERSION = "corpus_v1"
DOWNLOAD_DATE = "2026-12-04"
TARGET_MAX_WORDS = 240
MIN_CHUNK_WORDS = 45

# Fixed, verified metadata for the 10 frozen GitHub Docs files.
# Pilot topics (basics, forks, branches, pull requests) are kept strictly
# separate from Held-Out topics (issues, projects) to prevent paraphrase leakage.
FILE_METADATA = [
    # --- Bucket A: Pilot (30-case development pilot) ---
    {
        "filename": "what-is-github.md",
        "split": "pilot",
        "topic": "github_basics",
        "title": "What is GitHub?",
        "pathname": "/en/get-started/start-your-journey/what-is-github",
    },
    {
        "filename": "forks.md",
        "split": "pilot",
        "topic": "forks",
        "title": "About forks",
        "pathname": "/en/pull-requests/collaborating-with-pull-requests/working-with-forks/about-forks",
    },
    {
        "filename": "manage-branch.md",
        "split": "pilot",
        "topic": "branches",
        "title": "Managing branches within your repository",
        "pathname": "/en/pull-requests/how-tos/commit-changes/managing-branches-within-your-repository",
    },
    {
        "filename": "pull-request.md",
        "split": "pilot",
        "topic": "pull_requests",
        "title": "About pull requests",
        "pathname": "/en/pull-requests/get-started/about-pull-requests",
    },
    {
        "filename": "quickstart-pr.md",
        "split": "pilot",
        "topic": "pull_requests",
        "title": "Quickstart for pull requests",
        "pathname": "/en/pull-requests/get-started/pull-request-quickstart",
    },
    # --- Bucket B: Held-Out (80-case frozen benchmark; do not use while tuning) ---
    {
        "filename": "create-issue.md",
        "split": "held_out",
        "topic": "issues",
        "title": "Creating an issue",
        "pathname": "/en/issues/tracking-your-work-with-issues/using-issues/creating-an-issue",
    },
    {
        "filename": "issues-sq.md",
        "split": "held_out",
        "topic": "issues",
        "title": "Quickstart for GitHub Issues",
        "pathname": "/en/issues/tracking-your-work-with-issues/learning-about-issues/quickstart",
    },
    {
        "filename": "create-project.md",
        "split": "held_out",
        "topic": "projects",
        "title": "Creating a project",
        "pathname": "/en/issues/planning-and-tracking-with-projects/creating-projects/creating-a-project",
    },
    {
        "filename": "copy-project.md",
        "split": "held_out",
        "topic": "projects",
        "title": "Copying an existing project",
        "pathname": "/en/issues/planning-and-tracking-with-projects/creating-projects/copying-an-existing-project",
    },
    {
        "filename": "projects.md",
        "split": "held_out",
        "topic": "projects",
        "title": "Quickstart for Projects",
        "pathname": "/en/issues/planning-and-tracking-with-projects/learning-about-projects/quickstart-for-projects",
    },
]

HEADING_RE = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
SVG_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL | re.IGNORECASE)
ARIA_LABEL_RE = re.compile(r'aria-label="([^"]+)"', re.IGNORECASE)
TOOL_DIV_OPEN_RE = re.compile(r'<div\s+class="ghd-tool\s+([^"]+)"[^>]*>', re.IGNORECASE)
DIV_CLOSE_RE = re.compile(r"</div\s*>", re.IGNORECASE)
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(/assets/[^)]+\)")


def clean_markdown(text: str) -> str:
    """Remove noisy inline SVG/HTML wrappers while preserving readable text."""
    def _svg_to_label(match: re.Match[str]) -> str:
        aria = ARIA_LABEL_RE.search(match.group(0))
        return f"[{aria.group(1)}]" if aria else ""

    def _tool_div_to_label(match: re.Match[str]) -> str:
        tool = match.group(1).strip().lower()
        labels = {"webui": "GitHub Web UI", "cli": "GitHub CLI"}
        return f"**({labels.get(tool, tool)})**"

    cleaned = SVG_RE.sub(_svg_to_label, text)
    cleaned = TOOL_DIV_OPEN_RE.sub(_tool_div_to_label, cleaned)
    cleaned = DIV_CLOSE_RE.sub("", cleaned)
    cleaned = IMAGE_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def word_count(text: str) -> int:
    return len(text.split())


def split_blocks(text: str) -> list[str]:
    """Split markdown text into atomic blocks without breaking fenced code blocks."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            current.append(line)
            continue
        if not in_fence and stripped == "":
            if current:
                blocks.append("\n".join(current).strip())
                current = []
        else:
            current.append(line)

    if current:
        blocks.append("\n".join(current).strip())

    return [b for b in blocks if b]


def parse_sections(markdown_text: str, default_title: str) -> list[tuple[str, str, str]]:
    """Group markdown lines into (h2_group, section_heading, body_text) tuples."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    doc_title = default_title
    h2 = ""
    h3 = ""
    current_heading = default_title
    current_lines: list[str] = []
    sections: list[tuple[str, str, str]] = []
    in_fence = False

    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        match = None if in_fence else HEADING_RE.match(line)
        if match:
            body = clean_markdown("\n".join(current_lines))
            if body:
                sections.append((h2, current_heading, body))
            current_lines = []

            level = len(match.group(1))
            heading_text = match.group(2).strip()
            if level == 1:
                doc_title = heading_text
                h2 = ""
                h3 = ""
                current_heading = doc_title
            elif level == 2:
                h2 = heading_text
                h3 = ""
                current_heading = f"{doc_title} > {h2}"
            elif level == 3:
                h3 = heading_text
                current_heading = f"{doc_title} > {h2} > {h3}" if h2 else f"{doc_title} > {h3}"
            else:
                parts = [p for p in (doc_title, h2, h3, heading_text) if p]
                current_heading = " > ".join(parts)
        else:
            current_lines.append(line)

    tail = clean_markdown("\n".join(current_lines))
    if tail:
        sections.append((h2, current_heading, tail))

    return sections


def chunk_document(markdown_text: str, doc_title: str) -> list[tuple[str, str]]:
    """Turn parsed sections into balanced (~45-240 word) passages without crossing H2 boundaries."""
    raw_sections = parse_sections(markdown_text, doc_title)

    # Split overly long sections on block boundaries.
    expanded: list[tuple[str, str, str]] = []
    for h2_group, heading, body in raw_sections:
        if word_count(body) <= TARGET_MAX_WORDS:
            expanded.append((h2_group, heading, body))
            continue

        blocks = split_blocks(body)
        buf: list[str] = []
        buf_words = 0
        for block in blocks:
            bw = word_count(block)
            if buf and buf_words + bw > TARGET_MAX_WORDS:
                expanded.append((h2_group, heading, "\n\n".join(buf)))
                buf = [block]
                buf_words = bw
            else:
                buf.append(block)
                buf_words += bw
        if buf:
            expanded.append((h2_group, heading, "\n\n".join(buf)))

    # Merge tiny fragments (< MIN_CHUNK_WORDS) ONLY within the same H2 group
    # (never merging across unrelated top-level sections).
    merged: list[tuple[str, str, str]] = []
    i = 0
    while i < len(expanded):
        h2_group, heading, body = expanded[i]
        if (
            word_count(body) < MIN_CHUNK_WORDS
            and i + 1 < len(expanded)
            and expanded[i + 1][0] == h2_group
            and word_count(body) + word_count(expanded[i + 1][2]) <= TARGET_MAX_WORDS + 40
        ):
            _, next_heading, next_body = expanded[i + 1]
            combined = f"{body}\n\n{next_body}"
            chosen_heading = next_heading if len(next_heading) >= len(heading) else heading
            merged.append((h2_group, chosen_heading, combined))
            i += 2
        elif (
            word_count(body) < MIN_CHUNK_WORDS
            and merged
            and merged[-1][0] == h2_group
            and word_count(merged[-1][2]) + word_count(body) <= TARGET_MAX_WORDS + 60
        ):
            prev_h2, prev_heading, prev_body = merged[-1]
            merged[-1] = (prev_h2, prev_heading, f"{prev_body}\n\n{body}")
            i += 1
        else:
            merged.append((h2_group, heading, body))
            i += 1

    return [(heading, body) for _, heading, body in merged]


def main() -> None:
    passages: list[dict] = []
    file_records: list[dict] = []
    passage_counter = 1

    for meta in FILE_METADATA:
        raw_path = RAW_DIR / meta["filename"]
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing expected raw corpus file: {raw_path}")

        raw_bytes = raw_path.read_bytes()
        raw_text = raw_bytes.decode("utf-8")
        chunks = chunk_document(raw_text, meta["title"])

        file_passage_ids: list[str] = []
        for section_heading, body in chunks:
            pid = f"p{passage_counter:03d}"
            passage_counter += 1
            file_passage_ids.append(pid)

            full_text = f"[{section_heading}]\n{body}"
            passages.append(
                {
                    "id": pid,
                    "source_file": meta["filename"],
                    "doc_title": meta["title"],
                    "section": section_heading,
                    "topic": meta["topic"],
                    "split": meta["split"],
                    "word_count": word_count(full_text),
                    "text": full_text,
                }
            )

        file_records.append(
            {
                "filename": meta["filename"],
                "relative_path": f"corpus/raw/{meta['filename']}",
                "title": meta["title"],
                "split": meta["split"],
                "topic": meta["topic"],
                "source_url": f"https://docs.github.com{meta['pathname']}",
                "api_url": f"https://docs.github.com/api/article/body?pathname={meta['pathname']}",
                "bytes": len(raw_bytes),
                "word_count": word_count(raw_text),
                "sha256": sha256_bytes(raw_bytes),
                "passage_count": len(file_passage_ids),
                "passage_ids": {
                    "first": file_passage_ids[0],
                    "last": file_passage_ids[-1],
                },
            }
        )

    passages_payload = {
        "corpus_version": CORPUS_VERSION,
        "passage_count": len(passages),
        "pilot_passage_count": sum(1 for p in passages if p["split"] == "pilot"),
        "held_out_passage_count": sum(1 for p in passages if p["split"] == "held_out"),
        "passages": passages,
    }
    passages_json = json.dumps(passages_payload, indent=2, ensure_ascii=False) + "\n"
    PASSAGES_PATH.write_text(passages_json, encoding="utf-8", newline="\n")

    manifest_payload = {
        "corpus_version": CORPUS_VERSION,
        "description": "Frozen English GitHub Docs subset for TrustLens V1 offline regression evaluation.",
        "downloaded_on": DOWNLOAD_DATE,
        "source": {
            "name": "GitHub Docs",
            "website": "https://docs.github.com",
            "repository": "https://github.com/github/docs",
            "license": "CC-BY-4.0",
            "license_url": "https://github.com/github/docs/blob/main/LICENSE",
            "attribution": "Content adapted from GitHub Docs (https://docs.github.com), licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).",
            "modifications": "Selected 10 articles via the GitHub Docs Article Body API and chunked into numbered, heading-aware passages for offline evaluation.",
        },
        "split_policy": {
            "method": "Topic-family split to prevent paraphrase leakage between tuning and evaluation.",
            "pilot_topics": ["github_basics", "forks", "branches", "pull_requests"],
            "held_out_topics": ["issues", "projects"],
        },
        "chunking": {
            "script": "scripts/build_corpus.py",
            "strategy": "Markdown heading-aware splitting with paragraph-boundary sub-chunking and tiny-fragment merging.",
            "target_max_words": TARGET_MAX_WORDS,
            "min_chunk_words": MIN_CHUNK_WORDS,
            "passages_file": "corpus/passages.json",
            "passages_sha256": sha256_bytes(passages_json.encode("utf-8")),
            "total_passages": len(passages),
            "pilot_passages": passages_payload["pilot_passage_count"],
            "held_out_passages": passages_payload["held_out_passage_count"],
        },
        "files": file_records,
    }
    manifest_json = json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n"
    MANIFEST_PATH.write_text(manifest_json, encoding="utf-8", newline="\n")

    print(
        f"Built {CORPUS_VERSION}: {len(file_records)} files -> "
        f"{len(passages)} passages "
        f"(pilot={passages_payload['pilot_passage_count']}, "
        f"held_out={passages_payload['held_out_passage_count']})"
    )


if __name__ == "__main__":
    main()
