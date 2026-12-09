---
title: AGENTS.md as the canonical agent-instructions file
status: draft
date: 2026-12-09
last_updated: 2026-12-09
participants:
  - Gregory Lemieux
  - Claude (co-design)
related:
  - CLAUDE.md
  - .claude/skills/co-design/SKILL.md
  - .claude/skills/co-design/scripts/build_index.py
supersedes: null
superseded_by: null
tags: [documentation, tooling, agents]
---

<!--
This template is language- and paradigm-agnostic: it captures a decision and its
rationale, not an implementation. Sections marked *(optional)* may be omitted for small
decisions — don't pad them out just to fill the template. Keep prose plain; prefer
concrete references (file paths, flag names, commit/PR links) over abstractions.
-->

# AGENTS.md as the canonical agent-instructions file

## Context / Problem

This repo's agent-facing instructions currently live only in `CLAUDE.md`, and the
`co-design` workflow is packaged exclusively as a Claude Code skill
(`.claude/skills/co-design/`). Both are reusable in intent — `SKILL.md` explicitly says the
template and workflow "can be copied into another repository as-is" — but Claude-specific in
practice: `CLAUDE.md` is a filename only Claude Code recognizes by convention, and the
workflow's prose, template, and indexing script all live under a Claude-specific directory.

`AGENTS.md` is an emerging cross-tool convention for a repo's canonical, agent-agnostic
operational context. As other coding agents (Cursor, GitHub Copilot, Gemini CLI, etc.) get
used on this or future projects, the instructions and the design-doc workflow need a home
that isn't tied to one vendor's file-naming and skill-loading conventions, while Claude Code
should still be able to auto-trigger the workflow the way it does today.

## Goals

- A single, agent-agnostic file (`AGENTS.md`) holds this repo's canonical operational
  context, including the generated design-doc index.
- Every agent-specific instructions file (`CLAUDE.md`, and any of `.cursor/rules`,
  `.github/copilot-instructions.md`, `GEMINI.md` this project adopts later) contains a
  verifiable pointer to `AGENTS.md` instead of duplicating its content.
- Agent-specific files may retain a short adapter section for content that genuinely doesn't
  generalize (e.g. Claude Code's skill-triggering mechanism).
- The co-design workflow's instructions are written once, in an agent-neutral location, and
  are followable by a human or any agent without Claude Code's skill system.
- Claude Code continues to auto-trigger the workflow as a skill, by wrapping the neutral doc.
- A script can verify (and repair) that known agent files' pointer blocks match the canonical
  text, catching drift.

## Non-goals

- Creating stub files for agents not currently in use on this repo (`.cursor/rules`,
  `.github/copilot-instructions.md`, `GEMINI.md`) — these are documented as examples of the
  pattern, created only when the project actually adopts that tool.
- Wiring the verification script into CI (e.g. `lint.yml`) — left as an open item; this
  design only requires the script to exist and be runnable locally/by the skill.
- Making the co-design *workflow* automatically discoverable/triggerable by agents other
  than Claude Code (e.g. a Cursor rule that auto-invokes it) — other agents are expected to
  be told explicitly to follow `docs/how-to/co-design.md`, not to auto-detect intent the way
  a Claude Code skill description does.
- Redesigning the design-doc template or the Diátaxis publishing pipeline.

## Constraints

- Must not break the existing Sphinx/Diátaxis doc build
  (`docs/explanation/index.md` toctree + symlinks).
- The regenerated index content must stay valid in both `AGENTS.md` (plain Markdown) and
  `docs/explanation/index.md` (MyST).
- Must preserve Claude Code's ability to auto-discover and trigger the co-design skill via
  `SKILL.md` frontmatter (`name`/`description`), since that's how Claude's skill-matching
  works.
- No new third-party dependencies in the sync script (matches the existing
  `build_index.py` approach of a hand-rolled frontmatter parser).

## Assumptions

- `AGENTS.md` is a name other coding agents either already read natively or can be pointed
  to without friction — it's an emerging convention, not yet universal.
- The project will add `.cursor/rules`, `.github/copilot-instructions.md`, `GEMINI.md`, etc.
  only when it actually starts using those tools; until then they don't exist on disk.
- The pointer block's canonical text may differ per file when a tool has a native
  content-transclusion mechanism (e.g. Claude Code's `@path` import, confirmed in its
  official docs to inline the referenced file's content into context — see Reference), but
  defaults to a plain prose link for any tool without a confirmed equivalent. Adapter content
  is appended after the block either way, not interpolated into it.

## Dependencies

- Builds on the existing design-doc indexing mechanism (`build_index.py` and the markers in
  `CLAUDE.md` / `docs/explanation/index.md`) — this doc changes its target file and location
  rather than replacing its purpose.
- No other existing design docs to depend on (first one in the repo).

## Options considered

**1. AGENTS.md as canonical + thin pointer stubs (chosen).**
Move canonical content to `AGENTS.md`; every tool-specific file becomes a short stub
pointing to it plus an optional adapter section. `AGENTS.md` carries no single vendor's
branding and is gaining recognition as the cross-tool default. The pointer+adapter split
cleanly separates shared vs. tool-specific concerns without duplication.

**2. Symlink `CLAUDE.md` -> `AGENTS.md` (and other agent files similarly) (rejected).**
Keeps one physical file. Rejected: can't hold an adapter section (the whole point of
`CLAUDE.md` having Claude-specific notes), fragile across tools/OSes that don't handle
symlinks uniformly, and git stores the symlink target as content, which is confusing when
the pointer target changes.

**3. Keep `CLAUDE.md` as the canonical file; point other agents' files at it (rejected).**
`CLAUDE.md` is a Claude Code-specific filename, foreign to other tools by convention —
pointing a Cursor or Copilot file at a "CLAUDE"-named file sends the wrong signal about
ownership/portability and forgoes `AGENTS.md`'s growing cross-tool recognition.

**4. Duplicate content by hand across all agent files, synced manually (rejected).**
Manual sync drifts immediately — the exact failure mode the pointer-block design and its
verification script exist to prevent.

**5. Keep `SKILL.md` as the one canonical workflow doc; other agents read it directly from
`.claude/skills/co-design/SKILL.md` (rejected).**
Simpler, no file moves. Rejected: inconsistent with the `AGENTS.md` pattern just adopted one
level up — the canonical doc would live at a Claude-specific path, undermining the goal that
the workflow be followable without Claude Code.

**6. Move the canonical workflow doc to `docs/how-to/co-design.md` (Diátaxis "how-to"
category, already exists in this repo); `SKILL.md` becomes a thin Claude-specific wrapper
(chosen).**
Consistent with the `AGENTS.md`/`CLAUDE.md` split, and gets the workflow published on the
existing docs site for free (`docs/how-to/` is already built and indexed).

**7. `CLAUDE.md`'s pointer block: plain prose link to `AGENTS.md` for every tool, uniformly
(rejected as the sole mechanism for `CLAUDE.md`).**
A uniform prose sentence is simple and matches every other agent file. Rejected as
`CLAUDE.md`'s only pointer: it depends on Claude choosing to act on an instruction to go read
another file, where Claude Code's own `@path` import syntax (documented at
code.claude.com/docs/en/memory, confirmed via the `claude-code-guide` agent) guarantees the
referenced file's content is loaded into context automatically — strictly stronger, with no
added cost.

**8. `CLAUDE.md`'s pointer block uses `@AGENTS.md` (Claude Code's native import syntax)
instead of prose; other agent files keep the prose+link text (chosen).**
`@AGENTS.md` on its own line is the pattern shown in Claude Code's own documentation for
exactly this use case (sharing instructions with other tools via a sibling file). It still
lives inside the same `<!-- agents-pointer:start/end -->` markers so the sync script can
verify/repair it like any other pointer block — only the canonical text inside the markers
differs for this one file. Other agent files (`.cursor/rules`, `.github/copilot-instructions.md`,
`GEMINI.md`) keep the prose+link text because none has a confirmed equivalent transclusion
mechanism; switching them later is a one-line change to the sync script's per-file text map,
not a structural change.

## Design

- **`AGENTS.md` (new, repo root)** becomes the canonical operational-context file. Content =
  today's `CLAUDE.md` body (Project + Design documentation sections), reworded to drop
  Claude-specific framing (e.g. "the `co-design` skill" → "the co-design workflow,
  documented at `docs/how-to/co-design.md`"). The generated design-index block
  (`<!-- design-index:start/end -->`) moves here verbatim.

- **`CLAUDE.md`** becomes a stub: a marker-delimited pointer block
  (`<!-- agents-pointer:start/end -->`) containing `@AGENTS.md` — Claude Code's native import
  syntax, which inlines `AGENTS.md`'s content into context automatically rather than just
  instructing Claude to go read it — followed by a short "Claude Code specifics" section
  noting the co-design workflow is wired up as a Claude Code skill at
  `.claude/skills/co-design/` for auto-triggering.

- **`docs/how-to/co-design.md` (new)** becomes the canonical workflow document: the
  step-by-step process currently in `SKILL.md`'s body (steps 1-10 and Notes), rewritten
  without Claude-specific framing ("this skill" → "this workflow"; "Load the template from
  `assets/...`" → "Load the template from `tools/co-design/design-doc-template.md`"). Linked
  from `docs/how-to/index.md` alongside the existing `installation.md` guide.

- **`tools/co-design/` (new directory, repo root)** holds the two non-prose assets the
  workflow needs: `design-doc-template.md` (moved from
  `.claude/skills/co-design/assets/`) and `sync_agent_docs.py` (renamed/moved from
  `.claude/skills/co-design/scripts/build_index.py`).

- **`tools/co-design/sync_agent_docs.py`** extends `build_index.py`'s responsibilities:
  - Keeps `find_design_docs`, `parse_frontmatter`, `build_table`, `build_toctree`,
    `replace_between` as-is, with path constants updated (`REPO_ROOT =
    Path(__file__).resolve().parents[2]`; writes to `AGENTS.md` instead of `CLAUDE.md`).
  - Adds a registry, e.g. `AGENT_POINTER_FILES = ["CLAUDE.md", ".cursor/rules",
    ".cursorrules", ".github/copilot-instructions.md", "GEMINI.md"]`, a default
    `POINTER_BLOCK_TEXT` constant (prose + link), and a per-file override map,
    `POINTER_BLOCK_TEXT_BY_FILE = {"CLAUDE.md": "@AGENTS.md"}`, for files whose tool has a
    confirmed native transclusion mechanism.
  - Adds `sync_pointer_blocks()`: for each path in the registry that exists on disk, if it
    contains the `<!-- agents-pointer:start/end -->` markers, rewrite the block to match
    `POINTER_BLOCK_TEXT_BY_FILE.get(path, POINTER_BLOCK_TEXT)` (self-healing drift); if the
    file exists but has no markers at all, raise `SystemExit` naming the file and asking a
    human to add the marker block once, since the script shouldn't guess where to insert it
    or what adapter content to preserve around it. Files not present on disk are silently
    skipped.
  - `main()` does three things in one invocation: rebuild the design index, rebuild the
    explanation toctree, and sync pointer blocks — printing a one-line summary of each.

- **`.claude/skills/co-design/SKILL.md`** keeps its YAML frontmatter (`name`/`description`)
  unchanged, since that drives Claude Code's skill discovery/triggering, but its body shrinks
  to: a pointer to `docs/how-to/co-design.md` as the source of truth for the process, a note
  that `tools/co-design/design-doc-template.md` is the template, and the command to run
  `python tools/co-design/sync_agent_docs.py`. The old `assets/` and `scripts/`
  subdirectories are removed from `.claude/skills/co-design/`.

- **`docs/explanation/index.md`** keeps the generated toctree as before; its prose is updated
  to cite `docs/how-to/co-design.md` instead of `.claude/skills/co-design/`.

## Pseudocode / main components

```
def sync_pointer_blocks():
    for rel_path in AGENT_POINTER_FILES:
        path = REPO_ROOT / rel_path
        if not path.exists():
            continue  # tool not adopted yet — not this script's job to create it
        text = path.read_text()
        if markers_present(text):
            body = POINTER_BLOCK_TEXT_BY_FILE.get(rel_path, POINTER_BLOCK_TEXT)
            path.write_text(replace_between(text, START, END, body))
        else:
            raise SystemExit(f"{rel_path} has no agents-pointer block — add one manually")
```

## Roll-out plan

1. Create `AGENTS.md` with migrated content from `CLAUDE.md`.
2. Create `docs/how-to/co-design.md` with the migrated workflow steps from `SKILL.md`; link
   it from `docs/how-to/index.md`.
3. Create `tools/co-design/`; move `design-doc-template.md` and `build_index.py` (renamed
   `sync_agent_docs.py`) there; update internal path constants; add the pointer-block
   registry/sync logic.
4. Rewrite `CLAUDE.md` as the stub (pointer block + Claude Code specifics section).
5. Rewrite `.claude/skills/co-design/SKILL.md` as the thin wrapper; delete its old
   `assets/`/`scripts/` subdirectories.
6. Run `python tools/co-design/sync_agent_docs.py` once to confirm it regenerates
   `AGENTS.md`'s index and reports the `CLAUDE.md` pointer block as in sync.
7. Update `docs/explanation/index.md` prose reference.
8. This design doc itself gets re-indexed under the new mechanism as part of the same change.

## Consequences / Tradeoffs accepted

- One extra layer of indirection for anyone opening `CLAUDE.md` expecting full content;
  mitigated by making the pointer the very first thing in the file.
- The sync script now has two responsibilities (index generation + pointer-block sync)
  instead of one; acceptable since both are "keep generated/derived content in sync with
  repo state."
- Moving `.claude/skills/co-design/scripts` and `assets` out from under `.claude/` means the
  skill package is no longer self-contained — a Claude Code user now also needs
  `tools/co-design/` and `docs/how-to/co-design.md`. Accepted as the direct cost of
  agent-neutrality.

## Open items / future updates

- Wiring `sync_agent_docs.py` (e.g. a `--check` mode) into CI (`lint.yml`) to catch drift
  automatically instead of relying on contributors to remember to run it.
- Deciding whether newly-adopted agent files (when `.cursor/rules` etc. are actually added)
  get their adapter sections filled in by a human each time, or whether the workflow should
  prompt for that as part of onboarding a new tool.
- Whether `AGENTS.md` should gain its own frontmatter/marker convention if more generated
  sections get added later.

## Reference

- The `AGENTS.md` convention as an emerging cross-tool standard for agent-facing repo
  instructions (no project-specific precedent yet — this is the first adoption here).
- Claude Code's `@path` memory-import syntax: documented at
  code.claude.com/docs/en/memory (import resolution, recursion limit, the `@AGENTS.md`
  sharing-instructions example) — confirmed via the `claude-code-guide` agent during this
  doc's amendment on 2026-12-09.

## Amendment log

Dated entries recording changes to this doc after it reached `accepted` status. Don't
silently rewrite history — append instead.
