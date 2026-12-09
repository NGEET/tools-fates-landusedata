---
title: <short, specific title>
status: draft            # draft | proposed | accepted | superseded | deprecated
date: <YYYY-MM-DD>        # date this doc was started
last_updated: <YYYY-MM-DD>
participants:
  - <human name>
  - Claude (co-design)
related: []               # code paths, issue/PR links this doc concerns or touches
supersedes: null          # path to a prior design doc this replaces, or null
superseded_by: null       # path to a newer design doc, filled in only once this is superseded
tags: []
---

<!--
This template is language- and paradigm-agnostic: it captures a decision and its
rationale, not an implementation. Sections marked *(optional)* may be omitted for small
decisions — don't pad them out just to fill the template. Keep prose plain; prefer
concrete references (file paths, flag names, commit/PR links) over abstractions.
-->

# <Title>

## Context / Problem

What problem are we solving, and why does it need a deliberate decision rather than just
being implemented? What prompted this now?

## Goals

What must be true when this is done. Bullet list, each one testable/falsifiable.

## Non-goals

What this explicitly does not attempt to solve, even if related. Prevents scope creep and
tells future readers a gap was deliberate, not an oversight.

## Constraints

Technical, organizational, or time limits that bound the solution space (e.g. must run on
GitHub-hosted runners, must not add a new hard dependency, must ship before X).

## Assumptions

Assumptions the design relies on, stated explicitly so they can be checked and revisited if
they turn out to be false.

## Dependencies

Upstream/downstream systems, libraries, or other design docs this one relies on or affects.
Link other design docs by path so the dependency graph is traceable.

## Options considered

For each option: a short description, then whether it was **chosen** or **rejected**, and
the rationale either way — including tradeoffs accepted, not just reasons.

**1. <Option name> (chosen | rejected).**
<Description and rationale.>

**2. <Option name> (chosen | rejected).**
<Description and rationale.>

## Design

The chosen approach, broken into individual decisions. One bullet per decision, each
stating the decision and its "why" — this is the section future readers will lean on most.

- **<Decision>.** <Why.>
- **<Decision>.** <Why.>

## Pseudocode / main components *(optional)*

Language-agnostic sketch of key components or control flow — enough to communicate shape,
not a real implementation.

## Roll-out plan *(optional)*

How the change ships: phasing, migration steps, backward compatibility, feature flags.

## Consequences / Tradeoffs accepted

What this design costs — explicitly, not just what it buys.

## Open items / future updates

Deferred-not-rejected scope, open questions, things worth revisiting later.

## Lessons learned *(optional, filled in after implementation)*

What held up, what surprised the team, what would be done differently. Added
retrospectively — don't block acceptance on this section.

## Reference

Links to related docs, prior art, external resources, standards.

## Amendment log

Dated entries recording changes to this doc after it reached `accepted` status. Don't
silently rewrite history — append instead.

- `<YYYY-MM-DD>`: <what changed and why>
