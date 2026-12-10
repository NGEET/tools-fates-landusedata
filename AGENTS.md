# AGENTS.md

Operational context for working in this repository. Keep this file short — it is loaded
into every session regardless of task, so it holds only what every session needs, not
project history or design rationale (that lives in design docs, see below).

This is the canonical, agent-agnostic instructions file for this repo. Tool-specific files
(`CLAUDE.md`, and any of `.cursor/rules`, `.github/copilot-instructions.md`, `GEMINI.md` this
project adopts) hold only a pointer back here plus whatever is genuinely specific to that
tool — see
[docs/explanation/design/agents-md-convention.md](docs/explanation/design/agents-md-convention.md)
for the rationale.

## Project

`landusedata` is a Python CLI (`fates-landusedata`) that builds NetCDF land-use input
datasets for the FATES land model from LUH2/LUH3 and CLM5 THESIS source data. See
`README.md` for installation and usage.

## Design documentation

Non-trivial design decisions are recorded as structured design docs (`DESIGN.md`, colocated
with the code they concern, or `docs/explanation/design/<slug>.md` for cross-cutting
decisions) rather than left in chat history or commit messages alone. Follow the co-design
workflow documented at [docs/how-to/co-design.md](docs/how-to/co-design.md) to create or
amend one — it defines the template and the collaborative process. These docs are also
published under the "Explanation" section of the project's documentation site (see `docs/`).

### Recognizing when to propose it

If a change does any of the following, ask the developer whether and how to document it
before considering the work done — don't decide silently either way:

- Introduces or removes a dependency.
- Changes a public API, CLI flag, file format, or other compatibility surface.
- Picks between two or more real alternatives with genuine tradeoffs.
- Introduces a new architectural component or changes how data flows through the system.
- Affects correctness, performance, or security in a way future maintainers need the "why" for.
- Establishes or changes a repo-wide convention.
- The rationale wouldn't be reconstructable from the diff alone.

If none apply (bug fixes, typos, refactors with no new rationale, etc.), proceed without
asking and without touching documentation. See
[docs/how-to/co-design.md](docs/how-to/co-design.md) for the full guidance, including
counter-examples and how to propose the right weight (full design doc vs. a lighter note).

The table below is generated — do not hand-edit it. After adding, moving, or retiring a
design doc, regenerate it with:

```sh
python tools/co-design/sync_agent_docs.py
```

<!-- design-index:start -->
| Title | Status | Last updated | Path |
| --- | --- | --- | --- |
| AGENTS.md as the canonical agent-instructions file | draft | 2026-12-09 | [docs/explanation/design/agents-md-convention.md](docs/explanation/design/agents-md-convention.md) |
| When to propose a documentation update | draft | 2026-12-09 | [docs/explanation/design/when-to-propose-documentation.md](docs/explanation/design/when-to-propose-documentation.md) |
<!-- design-index:end -->
