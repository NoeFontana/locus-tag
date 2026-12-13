---
name: dep-bump
description: >-
  Safely review, bump, and verify Rust (Cargo) or Python (uv) dependencies in
  locus-tag while enforcing feature-minimal hygiene and supply-chain checks.
---

# Dependency Bump Workflow

## 1. Respect repository hygiene constraints

Per `docs/engineering/constraints.md`:
- Never add `rand` / stochastic crates to non-dev `[dependencies]`.
- Keep `default-features = false` and minimal `features = [...]` allowlists on
  `nalgebra`, `ndarray`, `helicoid`, and `helicoid-linalg`.
- Keep `features = ["release_max_level_info"]` on every `tracing` entry.
- Check `deny.toml` when licenses, advisories, or duplicate versions change.

## 2. Update lockfiles via package tools (never hand-edit)

- Rust: `cargo update -p <crate>` (or edit `Cargo.toml` and run `cargo update --workspace`).
- Python: `uv lock --upgrade-package <pkg>` (then `uv sync --all-groups --all-extras`).

## 3. Verify locally before pushing

```bash
just develop
just audit
just lint
just test
just schema-check
just doc-rust
just build-docs
just lint-docs
```
