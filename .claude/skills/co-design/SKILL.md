---
name: co-design
description: Use when starting a non-trivial design decision, feature proposal, or architecture change that should be captured as a durable, structured design document co-authored between a human and Claude (and reviewable by other developers). Produces a Diátaxis "Explanation"-category markdown doc with YAML frontmatter, colocated with the relevant code, and indexes it in AGENTS.md and docs/explanation/index.md. Triggers on requests like "let's design X", "write a design doc for X", "should we do A or B", "/co-design", or any request to capture design rationale rather than just implement something — and also applies when Claude itself notices a change meets this bar during other work, even without an explicit request (see docs/how-to/co-design.md's "When to propose this workflow").
---

# Co-design workflow

This skill exists so Claude Code can discover and auto-trigger the co-design workflow from a
conversation. The workflow itself is agent-agnostic documentation, not Claude-specific, so it
lives outside `.claude/`:

- **Follow [docs/how-to/co-design.md](../../../docs/how-to/co-design.md)** for the full
  step-by-step process — placement, template, collaboration, saving, indexing, amendments.
- **Template**: `tools/co-design/design-doc-template.md`.
- **Regenerate indexes** (design-doc index, toctree, agent-pointer blocks) with:

```sh
python tools/co-design/sync_agent_docs.py
```

See
[docs/explanation/design/agents-md-convention.md](../../../docs/explanation/design/agents-md-convention.md)
for why the workflow and its assets moved out of this skill directory.
