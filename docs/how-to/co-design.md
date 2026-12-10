# How to co-design a decision record

This is a repeatable process for turning a design conversation into a durable, structured
artifact: a `DESIGN.md`-style document that is human-readable on its own, and also
ingestible into a Diátaxis/Sphinx documentation site. The template this workflow fills in is
paradigm- and language-agnostic — it captures a decision and its rationale, not an
implementation — so this workflow is reusable across projects, not just this one, and by any
agent or human, not just Claude Code.

Do not write the whole document solo and hand it over for approval. This is a *co-design*
workflow: work through each section with the human, asking rather than assuming, especially
for Context/Goals/Non-goals and the options considered.

## When to propose this workflow

A change is design-worthy — worth asking the developer about, even if they didn't request
it — if it does any of the following:

- Introduces or removes a dependency.
- Changes a public API, CLI flag, file format, or other compatibility surface.
- Picks between two or more real alternatives with genuine tradeoffs.
- Introduces a new architectural component or changes how data flows through the system.
- Affects correctness, performance, or security in a way future maintainers need the "why" for.
- Establishes or changes a repo-wide convention.
- The rationale wouldn't be reconstructable from the diff alone.

It's routine — proceed without asking, without touching documentation — if it's a bug fix
restoring documented/intended behavior, a typo/formatting/comment-only change, a refactor with
no behavior change and no new rationale, a test added for existing behavior, or a dependency
patch bump with no API impact.

When a change is design-worthy, propose a specific weight rather than assuming "yes" always
means the full workflow below: a new or amended design doc, a lighter note (e.g. in
`AGENTS.md` or `README.md`), or explicitly offer to skip documenting it. For example:

> This touches on a non-trivial decision: \<one-line reason>. Want me to write this up as a
> design doc, just note it in AGENTS.md/README, or skip documenting it for now?

Only proceed with the steps below once the developer has picked the full design-doc option.

## Steps

1. **Decide placement.**
   - Module- or subsystem-scoped decision: colocate as `<dir>/DESIGN.md` next to the owning
     code (mirrors the `regression/DESIGN.md` precedent in this repo).
   - Cross-cutting or repo-wide decision with no single owning directory: place directly at
     `docs/explanation/design/<slug>.md`.
   - If unsure which applies, ask.

2. **Load the template** from `tools/co-design/design-doc-template.md` as the starting
   point. Do not invent a different structure.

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
   python tools/co-design/sync_agent_docs.py
   ```
   This rewrites the `AGENTS.md` index table (between its `<!-- design-index:start -->` /
   `<!-- design-index:end -->` markers), `docs/explanation/index.md`'s toctree/symlinks, and
   the agent-pointer blocks described below — from whatever `DESIGN.md` /
   `docs/explanation/design/*.md` files and agent-instructions files exist on disk. Don't
   hand-edit any of these.

10. **For amendments to an already-`accepted` doc**, never rewrite the Design or Options
    sections in place. Append a dated entry to the Amendment log describing what changed and
    why, and update `last_updated`. Bump `status` to `superseded` (and set `superseded_by`)
    only when a new doc fully replaces this one.

## Keeping agent-instruction files in sync

This repo's agent-facing operational context lives in [AGENTS.md](../../AGENTS.md).
Tool-specific files (`CLAUDE.md`, and any of `.cursor/rules`,
`.github/copilot-instructions.md`, `GEMINI.md` this project adopts) hold only a pointer back
to `AGENTS.md` plus whatever is genuinely specific to that tool. See
[the design doc behind this convention](../explanation/design/agents-md-convention.md) for
the rationale. `python tools/co-design/sync_agent_docs.py` verifies and repairs those pointer
blocks as part of the same run that regenerates the design-doc indexes.

## Notes

- The template and this workflow have no project-specific assumptions baked in — they can be
  copied into another repository as-is.
- The output is plain Markdown + YAML frontmatter on purpose: it stays human-readable in a
  plain editor or `git show`, and is also directly consumable by Sphinx+MyST for the
  ReadTheDocs export path, with no translation step.
