"""CodSpeed benchmarks for the cosine similarity search primitives."""

from __future__ import annotations

import random

import pytest

from samuel_python_cosine_sim.search import (
    Vector,
    cosine_similarity,
    dot,
    norm,
    top_k_similar,
)


def make_vector(dim: int, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(dim)]


def make_corpus(n_docs: int, dim: int, seed: int = 0) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n_docs)]


@pytest.mark.parametrize("dim", [128, 1024])
def test_dot(benchmark, dim: int) -> None:
    a = make_vector(dim, seed=1)
    b = make_vector(dim, seed=2)

    result = benchmark(dot, a, b)

    assert isinstance(result, float)


@pytest.mark.parametrize("dim", [128, 1024])
def test_norm(benchmark, dim: int) -> None:
    a = make_vector(dim, seed=3)

    result = benchmark(norm, a)

    assert result > 0.0


def test_cosine_similarity(benchmark) -> None:
    a = make_vector(1024, seed=4)
    b = make_vector(1024, seed=5)

    result = benchmark(cosine_similarity, a, b)

    assert -1.0 <= result <= 1.0


@pytest.mark.parametrize(
    ("n_docs", "dim"),
    [(200, 128), (1000, 384)],
    ids=["small", "medium"],
)
def test_top_k_similar(benchmark, n_docs: int, dim: int) -> None:
    docs: list[Vector] = make_corpus(n_docs, dim, seed=6)
    query = make_vector(dim, seed=7)

    results = benchmark(top_k_similar, query, docs, 10)

    assert len(results) == 10


def test_top_k_similar_full_ranking(benchmark) -> None:
    """Worst case for the sort: every document is returned."""
    n_docs = 500
    docs: list[Vector] = make_corpus(n_docs, 128, seed=8)
    query = make_vector(128, seed=9)

    results = benchmark(top_k_similar, query, docs, n_docs)

    assert len(results) == n_docs
