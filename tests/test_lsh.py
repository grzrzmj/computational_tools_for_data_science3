




import numpy as np
import pandas as pd

from src.lsh import (
    shingle,
    build_docs,
    minhash,
    minhash_signature,
    build_signatures,
    jaccard,
    estimated_jaccard,
    s_curve,
    lsh_candidates,
    similar_lsh,
    groups_from_pairs,
    account_scores,
    comparison_efficiency,
    run_lsh,
    score_accounts,
    find_groups,
)


def _make_edit(user, title, namespace=0):
    return {
        "event_id": f"{user}-{title}",
        "user": user,
        "title": title,
        "namespace": namespace,
        "bot": False,
        "is_temp": False,
    }


def test_shingle_and_build_docs():
    assert shingle(1, ["A", "B", "C"]) == {"A", "B", "C"}
    assert shingle(2, ["A", "B", "C"]) == {"A | B", "B | C"}

    edits = pd.DataFrame([
        _make_edit("Alice", "A"),
        _make_edit("Alice", "B"),
        _make_edit("Alice", "C"),
        _make_edit("Bob", "A"),
        _make_edit("Bob", "B"),
        _make_edit("Bob", "C"),
        _make_edit("Charlie", "X"),
        _make_edit("Charlie", "Y"),
        _make_edit("Charlie", "Z"),
    ])

    docs = build_docs(edits, min_shingles=2)

    assert set(docs) == {"Alice", "Bob", "Charlie"}
    assert docs["Alice"] == {"A", "B", "C"}
    assert docs["Alice"] == docs["Bob"]

    docs_q2 = build_docs(edits, q=2, min_shingles=2)
    assert docs_q2["Alice"] == {"A | B", "B | C"}


def test_minhash_and_signatures():
    shingles = {"A", "B", "C", "D"}

    h = minhash(shingles, seed=1)
    assert isinstance(h, (int, np.integer))

    signature = minhash_signature(shingles, k=100)
    assert len(signature) == 100
    assert signature.dtype == np.int64

    docs = {
        "Alice": {"A", "B", "C"},
        "Bob": {"A", "B", "C"},
        "Charlie": {"X", "Y", "Z"},
    }

    signatures = build_signatures(docs, k=100)

    assert set(signatures) == set(docs)
    assert len(signatures["Alice"]) == 100
    np.testing.assert_array_equal(signatures["Alice"], signatures["Bob"])


def test_jaccard_and_estimated_jaccard():
    assert jaccard({"A", "B"}, {"A", "B"}) == 1.0
    assert jaccard({"A", "B"}, {"B", "C"}) == 1 / 3
    assert jaccard({"A"}, {"B"}) == 0.0
    assert jaccard(set(), set()) == 0.0

    sig_a = np.array([1, 2, 3, 4, 5])
    sig_b = np.array([1, 2, 8, 4, 9])

    assert estimated_jaccard(sig_a, sig_b) == 0.6


def test_s_curve_and_lsh_candidates():
    probability = s_curve(0.8, bands=25, rows=4)

    assert 0 <= probability <= 1
    assert probability > s_curve(0.2, bands=25, rows=4)

    signatures = {
        "Alice": np.array([1, 2, 3, 4]),
        "Bob": np.array([1, 2, 3, 4]),
        "Charlie": np.array([8, 9, 10, 11]),
    }

    candidates = lsh_candidates(signatures, bands=2, rows=2)

    assert ("Alice", "Bob") in candidates


def test_similar_lsh_and_groups():
    docs = {
        "Alice": {"A", "B", "C", "D"},
        "Bob": {"A", "B", "C", "D"},
        "Charlie": {"X", "Y", "Z", "W"},
    }

    signatures = {
        "Alice": np.array([1, 2, 3, 4]),
        "Bob": np.array([1, 2, 3, 4]),
        "Charlie": np.array([8, 9, 10, 11]),
    }

    stats = {}

    pairs = similar_lsh(
        docs,
        signatures,
        threshold=0.8,
        bands=2,
        rows=2,
        stats=stats,
    )

    assert len(pairs) == 1
    assert pairs[0][0:2] == ("Alice", "Bob")
    assert pairs[0][2] == 1.0
    assert stats["candidates"] == 1
    assert stats["pass_exact"] == 1

    test_pairs = [
        ("Alice", "Bob", 0.9),
        ("Bob", "Charlie", 0.8),
        ("David", "Eve", 0.7),
    ]

    groups = groups_from_pairs(test_pairs)

    assert {"Alice", "Bob", "Charlie"} in groups
    assert {"David", "Eve"} in groups


def test_account_scores_and_comparison_efficiency():
    pairs = [
        ("Alice", "Bob", 0.9),
        ("Bob", "Charlie", 0.7),
    ]

    scores = account_scores(
        pairs,
        ["Alice", "Bob", "Charlie", "David"]
    )

    assert scores["Alice"] == 0.9
    assert scores["Bob"] == 0.9
    assert scores["Charlie"] == 0.7
    assert scores["David"] == 0.0
    assert scores.name == "lsh_score"

    result = comparison_efficiency(
        n_accounts=100,
        candidate_pairs=50,
    )

    assert result["brute_force_pairs"] == 4950
    assert result["lsh_comparisons"] == 50
    assert result["reduction_percent"] > 0
    assert result["comparison_ratio"] == 50 / 4950


def test_run_lsh_pipeline():
    rows = []

    for user in ["Alice", "Bob"]:
        for i in range(30):
            rows.append(_make_edit(user, f"Page{i}"))

    for i in range(30):
        rows.append(_make_edit("Charlie", f"Other{i}"))

    edits = pd.DataFrame(rows)

    result = run_lsh(
        edits,
        min_shingles=3,
        threshold=0.8,
    )

    assert "documents" in result
    assert "signatures" in result
    assert "pairs" in result
    assert "groups" in result
    assert "scores" in result
    assert "stats" in result

    assert "Alice" in result["documents"]
    assert "Bob" in result["documents"]
    assert result["num_hashes"] == result["bands"] * result["rows"]

    assert isinstance(result["scores"], pd.Series)
    assert result["scores"].name == "lsh_score"


def test_score_accounts_and_find_groups():
    rows = []

    for user in ["Alice", "Bob"]:
        for i in range(20):
            rows.append(_make_edit(user, f"Page{i}"))

    for i in range(20):
        rows.append(_make_edit("Charlie", f"Other{i}"))

    edits = pd.DataFrame(rows)

    scores = score_accounts(
        edits,
        min_shingles=3,
        threshold=0.8,
    )

    groups = find_groups(
        edits,
        min_shingles=3,
        threshold=0.8,
    )

    assert isinstance(scores, pd.Series)
    assert scores.name == "lsh_score"
    assert isinstance(groups, list)
