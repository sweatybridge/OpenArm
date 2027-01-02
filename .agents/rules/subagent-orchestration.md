---
trigger: model_decision
description: >-
  Token-efficient subagent orchestration guidelines. Apply whenever delegating work to subagents
  or running multi-round code review, audit, and fix loops across multiple files or directories.
---

# Subagent Orchestration & Token Hygiene

When delegating to subagents or running multi-round review/fix loops:

- **Pre-slice context before delegating:** Pass exact target file paths and production-only line
  ranges (excluding `tests/`, test fixtures, and Rust `#[cfg(test)]` blocks) in canonical sorted
  order so subagents avoid multi-turn exploration and maximize prompt-cache reuse across passes.
- **One auditor per disjoint scope:** Assign 1 read-only auditor per area/directory. Only split a
  large area along **disjoint** subdirectories (zero file overlap) — never fan out overlapping
  subagents over the same files.
- **Prevent early stopping inside the single auditor:** Give each auditor an explicit checklist of
  axes/invariants requiring a brief `PASS` or finding sign-off per axis so it exhausts the area in
  one pass instead of trickling findings across many rounds.
- **Apply edits in the parent:** Do not spawn `self` fixer subagents for code edits the parent can
  apply directly from the auditor's verified line citations.
- **Sweep sibling sites per bug class:** Before committing a fix, run a targeted `rg` sweep for all
  sibling call sites sharing that invariant class and fix them in the same round.
- **Cap concurrency and retire finished subagents:** Keep active subagent concurrency at `1–2`
  (strictly `1` if quota errors occur) to avoid wasted partial runs, freeze unmodified areas once
  converged, and `kill` completed subagents when no longer needed.
- **Keep default model inheritance unless opted in:** Use `Model: "inherit"` by default; only use a
  tiered scan/verify funnel (`flash` wide scan → top-tier deep verification) when the user asks for
  it.
