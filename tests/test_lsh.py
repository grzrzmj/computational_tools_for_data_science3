import numpy as np
import pandas as pd
import pytest

from src import lsh


# ============================================================
# 1. TEST DATA
# ============================================================

@pytest.fixture
def sample_documents():

    return {
        "User_A": {"Page1", "Page2", "Page3", "Page4"},
        "User_B": {"Page1", "Page2", "Page3", "Page4"},
        "User_C": {"Page1", "Page2", "Page5"},
        "User_D": {"Page10", "Page11", "Page12"},
    }


# ============================================================
# 2. TEST JACCARD SIMILARITY
# ============================================================

def test_identical_sets():

    set1 = {"A", "B", "C"}
    set2 = {"A", "B", "C"}

    assert lsh.jaccard_similarity(set1, set2) == 1.0


def test_completely_different_sets():

    set1 = {"A", "B"}
    set2 = {"C", "D"}

    assert lsh.jaccard_similarity(set1, set2) == 0.0


def test_partially_similar_sets():

    set1 = {"A", "B", "C"}
    set2 = {"A", "B", "D"}

    assert lsh.jaccard_similarity(set1, set2) == pytest.approx(0.5)


def test_empty_sets():

    assert lsh.jaccard_similarity(set(), set()) == 0.0


# ============================================================
# 3. TEST DATA PREPARATION
# ============================================================

def test_prepare_documents():

    edits = pd.DataFrame({
        "user": ["A", "A", "A", "B", "B", "B"],
        "title": [
            "Page1", "Page2", "Page3",
            "Page1", "Page4", "Page5"
        ],
        "namespace": [0, 0, 0, 0, 0, 0]
    })

    documents = lsh.prepare_documents(edits)

    assert "A" in documents
    assert "B" in documents

    assert len(documents["A"]) == 3
    assert len(documents["B"]) == 3


def test_prepare_documents_removes_non_article_pages(monkeypatch):

    monkeypatch.setattr(lsh, "MIN_PAGES", 2)

    edits = pd.DataFrame({
        "user": ["A", "A", "B", "B"],
        "title": ["Page1", "Page2", "Page3", "Page4"],
        "namespace": [0, 0, 1, 1]
    })

    documents = lsh.prepare_documents(edits)

    assert "A" in documents
    assert "B" not in documents


# ============================================================
# 4. TEST EXACT JACCARD PAIR DETECTION
# ============================================================

def test_find_jaccard_pairs(sample_documents, monkeypatch):

    monkeypatch.setattr(lsh, "THRESHOLD", 0.5)

    results, elapsed = lsh.find_jaccard_pairs(
        sample_documents
    )

    assert not results.empty

    pairs = set(
        zip(results["user1"], results["user2"])
    )

    assert ("User_A", "User_B") in pairs

    assert elapsed >= 0

    assert all(
        results["jaccard"] >= 0.5
    )


# ============================================================
# 5. TEST MINHASH SIGNATURE CREATION
# ============================================================

def test_create_minhash_signatures(sample_documents):

    signatures, elapsed = lsh.create_minhash_signatures(
        sample_documents
    )

    assert len(signatures) == len(sample_documents)

    assert "User_A" in signatures
    assert "User_B" in signatures

    assert elapsed >= 0


def test_identical_users_have_identical_signatures(sample_documents):

    signatures, _ = lsh.create_minhash_signatures(
        sample_documents
    )

    similarity = signatures["User_A"].jaccard(
        signatures["User_B"]
    )

    assert similarity == 1.0


# ============================================================
# 6. TEST LSH PAIR DETECTION
# ============================================================

def test_lsh_finds_identical_users(sample_documents, monkeypatch):

    monkeypatch.setattr(lsh, "THRESHOLD", 0.5)

    signatures, _ = lsh.create_minhash_signatures(
        sample_documents
    )

    results, elapsed, candidates = lsh.find_lsh_pairs(
        signatures,
        sample_documents
    )

    pair = tuple(sorted(("User_A", "User_B")))

    assert pair in candidates

    assert pair in set(
        zip(results["user1"], results["user2"])
    )

    assert elapsed >= 0


# ============================================================
# 7. TEST JACCARD AND LSH COMPARISON
# ============================================================

def test_compare_methods():

    jaccard_results = pd.DataFrame({
        "user1": ["A", "A", "B"],
        "user2": ["B", "C", "C"],
        "jaccard": [0.9, 0.7, 0.6]
    })

    lsh_results = pd.DataFrame({
        "user1": ["A", "A"],
        "user2": ["B", "C"],
        "jaccard": [0.9, 0.7]
    })

    summary = lsh.compare_methods(
        jaccard_results,
        lsh_results
    )

    assert summary["jaccard_pairs"] == 3
    assert summary["lsh_pairs"] == 2
    assert summary["common_pairs"] == 2
    assert summary["missed_pairs"] == 1

    assert summary["recall"] == pytest.approx(2 / 3)


# ============================================================
# 8. TEST BOT AND SOCKPUPPET CLASSIFICATION
# ============================================================

def test_check_account_labels():

    results = pd.DataFrame({
        "user1": ["Bot_A", "User_A"],
        "user2": ["User_A", "User_B"],
        "jaccard": [0.9, 0.8],
        "shared_pages": [5, 4]
    })

    lab = pd.DataFrame({
        "user": ["Bot_A", "User_A", "User_B"],
        "is_bot": [True, False, False],
        "label": ["bot", "normal", "harmful"],
        "sockmaster": [None, "User_B", None]
    }).set_index("user")

    output = lsh.check_account_labels(
        results,
        lab
    )

    assert output["bot_related"].sum() == 1

    assert output["harmful_related"].sum() == 1

    assert output["known_sockpuppet_relationship"].sum() == 1


# ============================================================
# 9. TEST THAT LABELS ARE ADDED TO RESULTS
# ============================================================

def test_label_columns_are_created():

    results = pd.DataFrame({
        "user1": ["A"],
        "user2": ["B"],
        "jaccard": [0.8],
        "shared_pages": [4]
    })

    lab = pd.DataFrame({
        "user": ["A", "B"],
        "is_bot": [True, False],
        "label": ["bot", "normal"],
        "sockmaster": [None, None]
    }).set_index("user")

    output = lsh.check_account_labels(
        results,
        lab
    )

    expected_columns = [
        "user1_is_bot",
        "user2_is_bot",
        "user1_label",
        "user2_label",
        "bot_related",
        "harmful_related",
        "known_sockpuppet_relationship"
    ]

    for column in expected_columns:

        assert column in output.columns
