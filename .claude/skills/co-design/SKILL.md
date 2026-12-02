---
name: co-design
description: Use when starting a non-trivial design decision, feature proposal, or architecture change that should be captured as a durable, structured design document co-authored between a human and Claude (and reviewable by other developers). Produces a Diátaxis "Explanation"-category markdown doc with YAML frontmatter, colocated with the relevant code, and indexes it in CLAUDE.md and docs/explanation/index.md. Triggers on requests like "let's design X", "write a design doc for X", "should we do A or B", "/co-design", or any request to capture design rationale rather than just implement something.
---

# Co-design workflow

This skill runs a repeatable process for turning a design conversation into a durable,
structured artifact: a `DESIGN.md`-style document that is human-readable on its own, and
also ingestible into a Diátaxis/Sphinx documentation site. The template this skill fills in
is paradigm- and language-agnostic — it captures a decision and its rationale, not an
implementation — so this skill is intended to be reusable across projects, not just this
repo.

Do not write the whole document yourself and hand it over for approval. This is a
*co-design* workflow: work through each section with the human, asking rather than
assuming, especially for Context/Goals/Non-goals and the options considered.

## Steps

1. **Decide placement.**
   - Module- or subsystem-scoped decision: colocate as `<dir>/DESIGN.md` next to the owning
     code (mirrors the `regression/DESIGN.md` precedent in this repo).
   - Cross-cutting or repo-wide decision with no single owning directory: place directly at
     `docs/explanation/design/<slug>.md`.
   - If unsure which applies, ask.

2. **Load the template** from `assets/design-doc-template.md` in this skill directory as the
   starting point. Do not invent a different structure.

3. **Fill Context / Problem, Goals, and Non-goals collaboratively.** Ask clarifying
   questions about scope, motivation, and what's explicitly out of bounds before moving on.
   Don't assume — this section anchors everything after it.

4. **Fill Constraints, Assumptions, and Dependencies** from what's known about the
   environment, codebase, and related work. Call out assumptions explicitly so they're
   checkable later.

5. **Propose options considered.** Lay out real alternatives with tradeoffs, not a strawman
   and a foregone conclusion. Let the human pick or amend the choice. Record both the chosen
   option and rejected ones, each with rationale.

6. **Write the Design section** as agreed: one bullet per decision, each with its "why".
   This is the section future readers lean on most — keep it concrete (file paths, flag
   names, function names), not abstract.

7. **Fill the optional sections only where they add value**: Pseudocode/main components,
   Roll-out plan, Consequences/Tradeoffs, Open items. Skip what doesn't apply rather than
   padding the doc. Leave `Lessons learned` for a later amendment, after implementation.

8. **Save the file** at the location from step 1, with frontmatter `status: draft` (or
   `proposed` once ready for other developers' review) and today's date in `date` and
   `last_updated`.

9. **Regenerate the indexes** by running:
   ```sh
   python .claude/skills/co-design/scripts/build_index.py
   ```
   This rewrites the CLAUDE.md index table (between its `<!-- design-index:start -->` /
   `<!-- design-index:end -->` markers) and `docs/explanation/index.md`'s toctree/symlinks
   from whatever `DESIGN.md` / `docs/explanation/design/*.md` files exist on disk — don't
   hand-edit either index.

10. **For amendments to an already-`accepted` doc**, never rewrite the Design or Options
    sections in place. Append a dated entry to the Amendment log describing what changed and
    why, and update `last_updated`. Bump `status` to `superseded` (and set `superseded_by`)
    only when a new doc fully replaces this one.

## Notes

- The template and this workflow have no project-specific assumptions baked in — they can be
  copied into another repository as-is.
- The output is plain Markdown + YAML frontmatter on purpose: it stays human-readable in a
  plain editor or `git show`, and is also directly consumable by Sphinx+MyST for the
  ReadTheDocs export path, with no translation step.
