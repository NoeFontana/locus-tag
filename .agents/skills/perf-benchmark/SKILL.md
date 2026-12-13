---
name: perf-benchmark
description: Run and analyze performance benchmarks for locus-tag (Python end-to-end, Rust regression, and divan micro-benchmarks).
---

# Performance Benchmark Skill

Guides benchmarking the Locus library to verify latency and recall targets.

## 1. End-to-End Evaluation (Python CLI)

Compile the Python extension with release optimizations and `bench-internals`:

```bash
uv run maturin develop --release --manifest-path crates/locus-py/Cargo.toml --features bench-internals
```

Run the benchmark suite via `tools/cli.py`:

```bash
PYTHONPATH=. uv run --group bench tools/cli.py bench real --compare
```

**Success Criteria:**
- Latency (Median): `< 1.1 ms` (`640x480`)
- Recall: `> 98%`
- Verify hardware metadata (`lscpu`, `/proc/cpuinfo`), `--release`, and thread count (`RAYON_NUM_THREADS`) per `docs/engineering/constraints.md`.

## 2. Regression Suite (Rust)

Isolate detector timing with `--test-threads=1` to avoid CPU contention:

```bash
# ICRA 2020 suite
TRACY_NO_INVARIANT_CHECK=1 cargo test --release --test regression_icra2020 -- --test-threads=1

# Render-Tag suite (Synthetic Hub Data)
TRACY_NO_INVARIANT_CHECK=1 LOCUS_HUB_DATASET_DIR=tests/data/hub_cache cargo test --release --test regression_render_tag -- --test-threads=1
```

## 3. Micro-benchmarks (Rust)

Use `divan` benchmarks in `crates/locus-core`:

```bash
cargo bench --workspace
```

## 4. Profiling with Tracy

1. Enable the `tracy` feature (`--features tracy`).
2. Run your binary or benchmark (`TRACY_NO_INVARIANT_CHECK=1` if needed).
3. Inspect captured spans in the Tracy profiler GUI.
