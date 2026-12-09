#!/usr/bin/env python3
"""Keep generated agent-doc content in sync with repo state.

Two independent jobs, run together because both are "regenerate derived content from
whatever's on disk":

1. Design-doc index. Scans the repo for `DESIGN.md` files and
   `docs/explanation/design/*.md` files, reads each one's YAML frontmatter, and rewrites the
   generated sections of:
     - AGENTS.md, between `<!-- design-index:start -->` / `<!-- design-index:end -->`
     - docs/explanation/index.md, between
       `<!-- design-toctree:start -->` / `<!-- design-toctree:end -->`

2. Agent-instruction pointer blocks. For each known tool-specific instructions file that
   exists in the repo (CLAUDE.md, .cursor/rules, etc.), verifies the
   `<!-- agents-pointer:start -->` / `<!-- agents-pointer:end -->` block matches the
   canonical text pointing back to AGENTS.md, and repairs it if it has drifted. A file with
   no markers at all is left alone and reported as an error — see
   docs/explanation/design/agents-md-convention.md for why this isn't auto-inserted.

No third-party dependencies: frontmatter is read with a small purpose-built parser, not a
full YAML parser, so it only needs to understand this project's design-doc schema (flat
scalar keys; list values are not needed for the index). Run after creating, moving, or
retiring any design doc, or after editing an agent-instructions file:

    python tools/co-design/sync_agent_docs.py
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_PATH = Path(__file__).resolve().parent / "design-doc-template.md"
EXPLANATION_DESIGN_DIR = REPO_ROOT / "docs" / "explanation" / "design"
AGENTS_MD = REPO_ROOT / "AGENTS.md"
EXPLANATION_INDEX = REPO_ROOT / "docs" / "explanation" / "index.md"

INDEX_START = "<!-- design-index:start -->"
INDEX_END = "<!-- design-index:end -->"
TOCTREE_START = "<!-- design-toctree:start -->"
TOCTREE_END = "<!-- design-toctree:end -->"

POINTER_START = "<!-- agents-pointer:start -->"
POINTER_END = "<!-- agents-pointer:end -->"
POINTER_BLOCK_TEXT = (
    "This project's operational context lives in [AGENTS.md](AGENTS.md) — read that "
    "first. Anything below is specific to this tool and not duplicated there."
)

# Per-file override for tools with a confirmed native content-transclusion mechanism, where
# that's strictly better than a prose instruction to go read another file. Claude Code's
# `@path` import (code.claude.com/docs/en/memory) inlines the referenced file's content into
# context automatically — the `@AGENTS.md` form below is its own documented example for this
# exact use case. Files not listed here get the generic POINTER_BLOCK_TEXT.
POINTER_BLOCK_TEXT_BY_FILE = {
    "CLAUDE.md": "@AGENTS.md",
}

# Tool-specific instructions files this project knows how to point at AGENTS.md. A path not
# present on disk is skipped — creating it is a human decision (adopting that tool), not
# this script's job. See docs/explanation/design/agents-md-convention.md.
AGENT_POINTER_FILES = [
    "CLAUDE.md",
    ".cursor/rules",
    ".cursorrules",
    ".github/copilot-instructions.md",
    "GEMINI.md",
]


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
        return "_No design docs yet. Follow the co-design workflow to create the first one._"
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


def sync_design_index(docs: list[Path]) -> None:
    agents_text = AGENTS_MD.read_text()
    agents_text = replace_between(agents_text, INDEX_START, INDEX_END, build_table(docs))
    AGENTS_MD.write_text(agents_text)

    explanation_text = EXPLANATION_INDEX.read_text()
    explanation_text = replace_between(
        explanation_text, TOCTREE_START, TOCTREE_END, build_toctree(docs)
    )
    EXPLANATION_INDEX.write_text(explanation_text)


def sync_pointer_blocks() -> tuple[int, int]:
    synced = 0
    missing_markers: list[str] = []
    for rel_path in AGENT_POINTER_FILES:
        path = REPO_ROOT / rel_path
        if not path.exists():
            continue
        text = path.read_text()
        if POINTER_START not in text or POINTER_END not in text:
            missing_markers.append(rel_path)
            continue
        body = POINTER_BLOCK_TEXT_BY_FILE.get(rel_path, POINTER_BLOCK_TEXT)
        new_text = replace_between(text, POINTER_START, POINTER_END, body)
        if new_text != text:
            path.write_text(new_text)
        synced += 1
    if missing_markers:
        raise SystemExit(
            "These agent-instructions files exist but have no "
            f"{POINTER_START!r}/{POINTER_END!r} block: {', '.join(missing_markers)}. "
            "Add one manually (see docs/explanation/design/agents-md-convention.md), then "
            "re-run this script."
        )
    return synced, len(AGENT_POINTER_FILES)


def main() -> None:
    docs = find_design_docs()
    sync_design_index(docs)
    print(f"Indexed {len(docs)} design doc(s).")

    synced, _ = sync_pointer_blocks()
    print(f"Checked {synced} agent-instructions file(s) for an AGENTS.md pointer block.")


if __name__ == "__main__":
    main()
