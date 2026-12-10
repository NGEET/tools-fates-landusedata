# Explanation

Understanding-oriented material: why things are built the way they are. These are the
project's design docs — each one records a decision, the options considered, and the
rationale, written through the co-design workflow (see
[docs/how-to/co-design.md](../how-to/co-design.md) and the "Design documentation" section of
the repo's [AGENTS.md](../../AGENTS.md)).

Design docs are authored colocated with the code they concern (e.g. `<module>/DESIGN.md`)
so they stay next to what they describe; the entries below are symlinked in automatically.
Don't add or edit entries here by hand — run:

```sh
python tools/co-design/sync_agent_docs.py
```

<!-- design-toctree:start -->
```{toctree}
:maxdepth: 1
agents-md-convention
when-to-propose-documentation
```
<!-- design-toctree:end -->
