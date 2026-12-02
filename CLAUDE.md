# CLAUDE.md

Operational context for working in this repository. Keep this file short — it is loaded
into every session regardless of task, so it holds only what every session needs, not
project history or design rationale (that lives in design docs, see below).

## Project

`landusedata` is a Python CLI (`fates-landusedata`) that builds NetCDF land-use input
datasets for the FATES land model from LUH2/LUH3 and CLM5 THESIS source data. See
`README.md` for installation and usage.

## Design documentation

Non-trivial design decisions are recorded as structured design docs (`DESIGN.md`, colocated
with the code they concern, or `docs/explanation/design/<slug>.md` for cross-cutting
decisions) rather than left in chat history or commit messages alone. Use the `co-design`
skill (`.claude/skills/co-design/`) to create or amend one — it defines the template and the
collaborative workflow. These docs are also published under the "Explanation" section of the
project's documentation site (see `docs/`).

The table below is generated — do not hand-edit it. After adding, moving, or retiring a
design doc, regenerate it with:

```sh
python .claude/skills/co-design/scripts/build_index.py
```

<!-- design-index:start -->
_No design docs yet. Run the `co-design` skill to create the first one._
<!-- design-index:end -->
