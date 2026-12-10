---
title: When to propose a documentation update
status: draft
date: 2026-12-09
last_updated: 2026-12-09
participants:
  - Gregory Lemieux
  - Claude (co-design)
related:
  - AGENTS.md
  - docs/how-to/co-design.md
  - docs/explanation/design/agents-md-convention.md
supersedes: null
superseded_by: null
tags: [documentation, workflow, agents]
---

<!--
This template is language- and paradigm-agnostic: it captures a decision and its
rationale, not an implementation. Sections marked *(optional)* may be omitted for small
decisions — don't pad them out just to fill the template. Keep prose plain; prefer
concrete references (file paths, flag names, commit/PR links) over abstractions.
-->

# When to propose a documentation update

## Context / Problem

AGENTS.md already states that non-trivial design decisions should be recorded as structured
design docs rather than left in chat history or commit messages alone. But nothing tells an
agent to actively *notice* when a change it's making meets that bar and say something — an
agent can just as easily implement a real design decision silently (losing the rationale) or,
overcorrecting, propose documentation for every change regardless of size (training the
developer to reflexively dismiss the prompt). This doc is proactive/preventive — not a
response to a specific incident — closing that gap with an explicit, checkable trigger and a
required human confirmation step, rather than leaving it to unstated agent judgment.

## Goals

- An agent can classify a change as "design-worthy" or "routine" using a concrete, checkable
  list of signals, not vague judgment alone.
- For a design-worthy change, the agent asks the developer whether (and how) to document it,
  proposing a specific weight — full co-design workflow vs. a lighter doc update — rather than
  silently deciding either way.
- For a routine change, the agent proceeds without asking and without spending any time on
  documentation.
- The behavior is agent-agnostic: it lives primarily in AGENTS.md so any agent follows it, not
  only Claude Code via skill-matching.

## Non-goals

- Fully automating the classification (e.g. a lint rule or CI gate that flags undocumented
  design changes) — this is in-the-loop agent behavior during a session, not an automated
  check. Left as an open item.
- Guaranteeing every "yes" produces a full `DESIGN.md` — see Design below for the
  variable-weight response.
- Tuning the checklist's precision/recall from real usage data — there's no usage history yet;
  revisit via amendment once there is.

## Constraints

- Must not conflict with the existing `co-design` `SKILL.md` trigger phrases (Claude Code's
  own skill-matching on explicit requests like "let's design X") — this heuristic is a
  complement: it covers the case where the developer didn't use a trigger phrase but the agent
  notices a design-worthy change unprompted.
- AGENTS.md states its own constraint to stay short; the addition there must be a compact
  checklist, with full elaboration and examples living in `docs/how-to/co-design.md` instead.

## Assumptions

- The checklist signals are necessary-but-not-sufficient hints, not a strict algorithm — an
  agent still applies judgment about whether a signal is substantive in context.
- Developers want to be asked for genuinely non-trivial decisions, not interrupted for routine
  work — hence a routine-change path that skips the prompt entirely rather than asking and
  defaulting to "no."

## Dependencies

- Builds on [docs/how-to/co-design.md](../../how-to/co-design.md) (adds a new section ahead of
  its existing Steps) and `AGENTS.md`'s "Design documentation" section (adds a subsection).
- Related to, but distinct from,
  [agents-md-convention.md](agents-md-convention.md), which covers where instructions live,
  not when to propose writing them.

## Options considered

**1. Agent decides silently whether to document, with no prompt (rejected).**
Either risks silently skipping real rationale, or silently spending time/creating docs the
developer didn't want — both are surprising, and the second wastes effort that was never
asked for.

**2. Agent asks for every change, with no routine-change filter (rejected).**
Simplest to implement. Rejected: noisy for routine work (bug fixes, typos), and trains the
developer to reflexively dismiss the prompt — the opposite of the intended effect.

**3. General qualitative judgment only, no checklist (rejected).**
Matches the existing `SKILL.md` description's phrasing ("non-trivial design decision").
Rejected in favor of a concrete checklist: a bulleted list of signals is easier for any agent
to apply consistently and for a human to audit or amend later than an unstated vibe.

**4. Checklist-driven classification + ask-only-if-triggered, with a variable-weight response
(chosen).**
A short, concrete checklist decides whether to ask at all; when it does, the agent proposes a
specific weight (full design doc, a lighter doc note, or skip) rather than assuming "yes"
always means the full workflow. Routine changes get no prompt and no doc work.

**5. Agent always proposes the full co-design workflow when it asks, never a lighter option
(rejected).**
Simpler response shape. Rejected: takes away the developer's ability to right-size
documentation effort to the decision's actual weight — a small-but-real decision (e.g. a
naming convention) may warrant a one-line AGENTS.md note, not a full `DESIGN.md`.

## Design

- **`AGENTS.md`**, under "Design documentation", gains a compact subsection, e.g.
  "### Recognizing when to propose it", listing design-worthy signals:
  - Introduces or removes a dependency.
  - Changes a public API, CLI flag, file format, or other compatibility surface.
  - Picks between two or more real alternatives with genuine tradeoffs.
  - Introduces a new architectural component or changes how data flows through the system.
  - Affects correctness guarantees, performance characteristics, or security posture in a way
    future maintainers need the "why" for.
  - Establishes or changes a repo-wide convention.
  - The rationale wouldn't be reconstructable from the diff alone.

  Followed by the rule: *if any apply, ask the developer whether and how to document the
  change before considering it done; if none apply, proceed without asking or touching
  documentation.* Links to `docs/how-to/co-design.md` for full detail.

- **`docs/how-to/co-design.md`** gains a new section, "## When to propose this workflow",
  placed before "## Steps", containing:
  - The same checklist, plus explicit routine-change counter-examples (bug fix restoring
    documented/intended behavior; typos/formatting/comment-only changes; refactors with no
    behavior change and no new rationale; adding tests for existing behavior; dependency patch
    bumps with no API impact) so the boundary is concrete on both sides.
  - The variable-weight guidance: when asking, propose a specific weight — full co-design
    workflow (new/amended `DESIGN.md`), a lighter update (e.g. a note in `AGENTS.md` or
    `README.md`), or explicitly offer to skip — rather than treating "yes" as one-size-fits-all.
  - An example prompt an agent can adapt: *"This touches on a non-trivial decision: \<one-line
    reason>. Want me to write this up as a design doc, just note it in AGENTS.md/README, or
    skip documenting it for now?"*

- **`.claude/skills/co-design/SKILL.md`** description gains a short clause noting it also
  applies when Claude notices a change meets this bar during other work, not only when the
  developer uses an explicit trigger phrase — keeping Claude Code's own skill-matching in sync
  with the agent-agnostic behavior defined in AGENTS.md.

## Roll-out plan

1. Add the "Recognizing when to propose it" subsection to `AGENTS.md`.
2. Add the "When to propose this workflow" section to `docs/how-to/co-design.md`.
3. Update `.claude/skills/co-design/SKILL.md`'s frontmatter `description` with the proactive-
   recognition clause.
4. Run `python tools/co-design/sync_agent_docs.py` to index this design doc.

## Consequences / Tradeoffs accepted

- Adds length to `AGENTS.md`, in some tension with its own "keep short" directive — mitigated
  by keeping the checklist terse and pushing elaboration/examples to
  `docs/how-to/co-design.md`.
- Compliance depends on how well an agent follows AGENTS.md; this isn't enforced by tooling,
  same trust model as every other instruction in that file.
- A broad checklist signal (e.g. "changes a public API") could still over-trigger on small
  changes; the routine-change counter-examples are meant to bound this, but false positives
  are possible until the heuristic is exercised in practice.

## Open items / future updates

- Whether an automated check (CI or otherwise) should eventually flag likely-undocumented
  design changes, rather than relying solely on in-the-loop agent behavior.
- Revisiting the checklist's precision/recall once there's real usage history — too naggy vs.
  missed opportunities.
- Whether tool-specific adapter sections (once `.cursor/rules` etc. are adopted) need their own
  restatement of this behavior, or whether their pointer back to `AGENTS.md` is sufficient
  (expectation: sufficient, since this is core operational guidance, not tool-specific).

## Reference

- [agents-md-convention.md](agents-md-convention.md) — the pointer-file convention this doc's
  changes are layered on top of.

## Amendment log

Dated entries recording changes to this doc after it reached `accepted` status. Don't
silently rewrite history — append instead.
