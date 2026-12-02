#!/usr/bin/env python3
"""Regenerate the design-doc indexes in CLAUDE.md and docs/explanation/index.md.

Scans the repo for `DESIGN.md` files and `docs/explanation/design/*.md` files, reads each
one's YAML frontmatter, and rewrites the generated sections of:
  - CLAUDE.md, between `<!-- design-index:start -->` / `<!-- design-index:end -->`
  - docs/explanation/index.md, between
    `<!-- design-toctree:start -->` / `<!-- design-toctree:end -->`

No third-party dependencies: frontmatter is read with a small purpose-built parser, not a
full YAML parser, so it only needs to understand this project's design-doc schema (flat
scalar keys; list values are not needed for the index). Run after creating, moving, or
retiring any design doc:

    python .claude/skills/co-design/scripts/build_index.py
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "assets" / "design-doc-template.md"
EXPLANATION_DESIGN_DIR = REPO_ROOT / "docs" / "explanation" / "design"
CLAUDE_MD = REPO_ROOT / "CLAUDE.md"
EXPLANATION_INDEX = REPO_ROOT / "docs" / "explanation" / "index.md"

INDEX_START = "<!-- design-index:start -->"
INDEX_END = "<!-- design-index:end -->"
TOCTREE_START = "<!-- design-toctree:start -->"
TOCTREE_END = "<!-- design-toctree:end -->"


def find_design_docs() -> list[Path]:
    docs: set[Path] = set()
    for path in REPO_ROOT.rglob("DESIGN.md"):
        if ".git" in path.parts:
            continue
        if path.resolve() == TEMPLATE_PATH.resolve():
            continue
        docs.add(path.resolve())
    if EXPLANATION_DESIGN_DIR.exists():
        for path in EXPLANATION_DESIGN_DIR.glob("*.md"):
            if path.is_symlink() and not path.exists():
                # Stale symlink left behind by a deleted/moved DESIGN.md — clean it up
                # rather than letting it break the scan.
                path.unlink()
                continue
            docs.add(path.resolve())
    return sorted(docs, key=lambda p: p.relative_to(REPO_ROOT).as_posix())


def parse_frontmatter(path: Path) -> dict[str, str]:
    text = path.read_text()
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    data: dict[str, str] = {}
    for line in text[3:end].splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.split(" #", 1)[0].strip()
        if value in ("", "[]", "null", "~"):
            value = ""
        data[key] = value
    return data


def build_table(docs: list[Path]) -> str:
    if not docs:
        return "_No design docs yet. Run the `co-design` skill to create the first one._"
    rows = ["| Title | Status | Last updated | Path |", "| --- | --- | --- | --- |"]
    for path in docs:
        meta = parse_frontmatter(path)
        rel = path.relative_to(REPO_ROOT).as_posix()
        title = meta.get("title") or path.parent.name
        status = meta.get("status") or "unknown"
        updated = meta.get("last_updated") or meta.get("date") or ""
        rows.append(f"| {title} | {status} | {updated} | [{rel}]({rel}) |")
    return "\n".join(rows)


def build_toctree(docs: list[Path]) -> str:
    if not docs:
        return (
            "```{toctree}\n:maxdepth: 1\n```\n\n"
            "_No design docs yet. New ones appear here automatically once this script "
            "has been run._"
        )
    EXPLANATION_DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    for existing in EXPLANATION_DESIGN_DIR.glob("*.md"):
        if existing.is_symlink():
            existing.unlink()
    entries = []
    for path in docs:
        if EXPLANATION_DESIGN_DIR in path.parents:
            entries.append(path.stem)
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", path.parent.name.lower()).strip("-") or path.stem
        link_path = EXPLANATION_DESIGN_DIR / f"{slug}.md"
        link_path.symlink_to(os.path.relpath(path, EXPLANATION_DESIGN_DIR))
        entries.append(slug)
    return "```{{toctree}}\n:maxdepth: 1\n{}\n```".format("\n".join(entries))


def replace_between(text: str, start_marker: str, end_marker: str, new_body: str) -> str:
    pattern = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(
            f"Markers {start_marker!r}/{end_marker!r} not found — add them to the target "
            "file before running this script."
        )
    return pattern.sub(f"{start_marker}\n{new_body}\n{end_marker}", text)


def main() -> None:
    docs = find_design_docs()

    claude_text = CLAUDE_MD.read_text()
    claude_text = replace_between(claude_text, INDEX_START, INDEX_END, build_table(docs))
    CLAUDE_MD.write_text(claude_text)

    explanation_text = EXPLANATION_INDEX.read_text()
    explanation_text = replace_between(
        explanation_text, TOCTREE_START, TOCTREE_END, build_toctree(docs)
    )
    EXPLANATION_INDEX.write_text(explanation_text)

    print(f"Indexed {len(docs)} design doc(s).")


if __name__ == "__main__":
    main()
