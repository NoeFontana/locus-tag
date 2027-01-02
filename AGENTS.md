# AGENTS.md

Machine-facing project instructions (`CLAUDE.md` imports this via `@AGENTS.md`).
NEVER invent architectural rules or constraints — if a rule is not in this file
or the docs below, check first or ask before assuming.

## Commands

All workflows go through `just` (`just --list` for all recipes):

```bash
just bootstrap     # uv sync --all-groups --all-extras + maturin develop (--profile pyext)
just develop       # incremental FFI rebuild (--profile pyext)
just lint          # fmt check + clippy (-D warnings) + ruff + basedpyright
just test          # nextest + pytest + doctests + insta snapshot check
just test-fast     # locus-core lib tests only (<2s)
just schema-check  # verify committed profile schema matches code
just audit         # cargo deny check
just doc-rust      # RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
just build-docs    # check_nav + zensical build --strict --clean
just lint-docs     # codespell on docs/ (excluding engineering/ and changelogs/)
just pre-pr        # lint + audit + test + schema-check + doc-rust + lint-docs
```

Single-test invocations:
- Rust: `cargo nextest run -p locus-core -- <test_name>`
- Python: `uv run pytest tests/test_python_api.py::test_name`

## Architecture

```text
crates/locus-core/          pure Rust detector; profiles/*.json embedded at build
crates/locus-py/            PyO3 extension (`locus._core`) + `locus/` Python package & `.pyi`
xtask/                      dataset fetch & developer helpers
tools/                      Typer CLI (`tools/cli.py`), benchmarking, schema export
tests/                      Python integration tests and Rust regression harnesses
docs/{engineering,explanation,reference,how-to,tutorials}/  canonical engineering & user docs
```

## Hard constraints

Always enforce [`docs/engineering/core.md`](docs/engineering/core.md) and [`docs/engineering/constraints.md`](docs/engineering/constraints.md):
- **Zero hot-loop allocations (`detect()`):** never allocate via `Vec::new`, `Box::new`, or `HashMap::new` on the hot path — use `bumpalo::Bump` arenas or stack containers (`SmallVec` / fixed arrays). Large SoA structs (≥64 KB, e.g. `DetectionBatch`) must expose only `new_boxed() -> Box<Self>` (never by-value `-> Self` or `Default`).
- **Safety & error handling:** `unsafe_code = "deny"` / `undocumented_unsafe_blocks = "deny"` (every `unsafe` needs a preceding `// SAFETY:` comment); `unwrap_used`, `expect_used`, and `panic` are denied (`thiserror` + `Result`).
- **FFI & SIMD boundary:** validate contiguous `PyReadonlyArray2<u8>` strides once and raise `ValueError` on non-contiguous views; never copy into `Vec<u8>`. SIMD image buffers require ≥3 bytes tail padding.
- **Dependencies:** no `rand` / stochastic crates in `[dependencies]` (only `[dev-dependencies]` or optional `bench-internals`). Set `default-features = false` + explicit `features = [...]` on `nalgebra`, `ndarray`, `helicoid`, `helicoid-linalg`. Every `tracing` dep must set `features = ["release_max_level_info"]`.
- **Profiles:** `crates/locus-core/profiles/*.json` are authoritative over Rust constants and embedded via `include_str!`; run `just schema-check` after config changes.
- **Toolchain:** stable Rust, edition `2024`, MSRV `1.92`, Python `>=3.11` (`abi3-py311` wheel).

## Load on demand

| Topic | File |
| :--- | :--- |
| Core principles & constraints | `docs/engineering/core.md`, `docs/engineering/constraints.md` |
| System architecture & pipeline | `docs/explanation/architecture.md`, `docs/explanation/coordinates.md` |
| `DetectionBatch` SoA & FFI contracts | `docs/engineering/detection-batch-contract.md`, `docs/engineering/ffi_contracts.md` |
| Style & quality gates | `docs/engineering/{rust-style,python-style,general-style,quality-gates}.md` |
| Embedded profiles & release runbook | `docs/engineering/profiles.md`, `docs/engineering/release-runbook.md` |

## Skills & finishing

Project skills live in `.agents/skills/`: `testing`, `perf-benchmark`, `release`, and `dep-bump`.
Before finishing, run `just pre-pr` (plus `just build-docs` when touching `docs/` or `zensical.toml`).
