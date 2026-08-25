# samuel-python-cosine-sim

[![CodSpeed](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://app.codspeed.io/codspeed-samuel-test/armada-kipp-wizard-e2e-2026-08-25?utm_source=badge)

A pure-Python cosine similarity search.

```bash
uv sync
uv run pytest
```

## Layout

- `src/samuel_python_cosine_sim/search.py` — `dot`, `norm`, `cosine_similarity`, `top_k_similar`
- `tests/test_search.py` — correctness tests, with numpy as an oracle
- `benchmarks/test_search_bench.py` — CodSpeed benchmarks

## Benchmarks

Benchmarks run with [pytest-codspeed](https://codspeed.io/docs/benchmarks/python):

```bash
uv run pytest benchmarks/ --codspeed
```
