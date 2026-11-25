"""MinHash + Locality-Sensitive Hashing (LSH):
Find Wikipedia accounts that edit almost the same pages.

Usage:
    from src.load import load_edits
    from src.lsh import run_lsh, score_accounts, find_groups

    edits = load_edits()
    out = run_lsh(edits)

    out["scores"]
    out["groups"]
    out["pairs"]
"""

from __future__ import annotations
import os
import time
from itertools import combinations
from collections import defaultdict
import mmh3
import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from src.load import load_edits, load_blocks
from src import labels


# ============================================================
# PARAMETERS
# ============================================================

NUM_PERM = 128

# Jaccard similarity threshold
THRESHOLD = 0.10

# Minimum number of unique pages per account
MIN_PAGES = 3

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD AND PREPARE DATA
# ============================================================

def prepare_documents(edits):

    data = edits.copy()

    data = data.dropna(subset=["user", "title"])

    data["namespace"] = pd.to_numeric(
        data["namespace"],
        errors="coerce"
    )

    # Only Wikipedia article edits
    data = data[data["namespace"] == 0]

    data["user"] = data["user"].astype(str)
    data["title"] = data["title"].astype(str)

    # Each account is represented by its unique edited pages
    documents = (
        data.groupby("user")["title"]
        .apply(set)
        .to_dict()
    )

    # Remove accounts with too few pages
    documents = {
        user: pages
        for user, pages in documents.items()
        if len(pages) >= MIN_PAGES
    }

    print(f"Accounts analysed: {len(documents):,}")

    return documents


# ============================================================
# 2. EXACT JACCARD SIMILARITY
# ============================================================

def jaccard_similarity(set1, set2):

    intersection = len(set1 & set2)
    union = len(set1 | set2)

    if union == 0:
        return 0.0

    return intersection / union


# ============================================================
# 3. FIND SIMILAR PAIRS USING EXACT JACCARD
# ============================================================

def find_jaccard_pairs(documents):

    print("\nRunning exact Jaccard comparison...")

    users = list(documents.keys())

    results = []

    total_pairs = len(users) * (len(users) - 1) // 2

    print(f"Total account pairs to compare: {total_pairs:,}")

    start = time.perf_counter()

    for user1, user2 in combinations(users, 2):

        similarity = jaccard_similarity(
            documents[user1],
            documents[user2]
        )

        if similarity >= THRESHOLD:

            shared_pages = len(
                documents[user1] & documents[user2]
            )

            results.append({
                "user1": user1,
                "user2": user2,
                "jaccard": similarity,
                "shared_pages": shared_pages
            })

    elapsed = time.perf_counter() - start

    results_df = pd.DataFrame(results)

    if not results_df.empty:

        results_df = results_df.sort_values(
            "jaccard",
            ascending=False
        )

    print(f"Jaccard execution time: {elapsed:.2f} seconds")

    print(f"Similar pairs found: {len(results_df):,}")

    return results_df, elapsed


# ============================================================
# 4. CREATE MINHASH SIGNATURES
# ============================================================

def create_minhash_signatures(documents):

    print("\nCreating MinHash signatures...")

    signatures = {}

    start = time.perf_counter()

    for user, pages in documents.items():

        signature = MinHash(num_perm=NUM_PERM)

        signature.update_batch([
            page.encode("utf-8")
            for page in pages
        ])

        signatures[user] = signature

    elapsed = time.perf_counter() - start

    print(f"Signatures created: {len(signatures):,}")

    print(f"Signature creation time: {elapsed:.2f} seconds")

    return signatures, elapsed


# ============================================================
# 5. FIND SIMILAR PAIRS USING LSH
# ============================================================

def find_lsh_pairs(signatures, documents):

    print("\nRunning LSH comparison...")

    start = time.perf_counter()

    lsh = MinHashLSH(
        threshold=THRESHOLD,
        num_perm=NUM_PERM
    )

    for user, signature in signatures.items():

        lsh.insert(user, signature)

    candidate_pairs = set()

    for user, signature in signatures.items():

        candidates = lsh.query(signature)

        for candidate in candidates:

            if candidate != user:

                pair = tuple(sorted((user, candidate)))

                candidate_pairs.add(pair)

    results = []

    # Verify LSH candidates with exact Jaccard
    for user1, user2 in candidate_pairs:

        similarity = jaccard_similarity(
            documents[user1],
            documents[user2]
        )

        if similarity >= THRESHOLD:

            shared_pages = len(
                documents[user1] & documents[user2]
            )

            results.append({
                "user1": user1,
                "user2": user2,
                "jaccard": similarity,
                "shared_pages": shared_pages
            })

    elapsed = time.perf_counter() - start

    results_df = pd.DataFrame(results)

    if not results_df.empty:

        results_df = results_df.sort_values(
            "jaccard",
            ascending=False
        )

    print(f"LSH candidate pairs: {len(candidate_pairs):,}")

    print(f"Verified similar pairs: {len(results_df):,}")

    print(f"LSH execution time (including index and verification): {elapsed:.2f} seconds")

    return results_df, elapsed, candidate_pairs


# ============================================================
# 6. COMPARE JACCARD AND LSH RESULTS
# ============================================================

def compare_methods(jaccard_results, lsh_results):

    jaccard_pairs = set(
        zip(
            jaccard_results["user1"],
            jaccard_results["user2"]
        )
    )

    lsh_pairs = set(
        zip(
            lsh_results["user1"],
            lsh_results["user2"]
        )
    )

    common_pairs = jaccard_pairs & lsh_pairs

    missed_pairs = jaccard_pairs - lsh_pairs

    print("\n========== JACCARD VS LSH ==========")

    print(f"Jaccard similar pairs: {len(jaccard_pairs):,}")

    print(f"LSH similar pairs: {len(lsh_pairs):,}")

    print(f"Pairs found by both methods: {len(common_pairs):,}")

    print(f"Pairs missed by LSH: {len(missed_pairs):,}")

    recall = (
        len(common_pairs) / len(jaccard_pairs)
        if jaccard_pairs
        else 0
    )

    print(f"LSH recall compared with exact Jaccard: {recall:.4f}")

    return {
        "jaccard_pairs": len(jaccard_pairs),
        "lsh_pairs": len(lsh_pairs),
        "common_pairs": len(common_pairs),
        "missed_pairs": len(missed_pairs),
        "lsh_recall": recall
    }


# ============================================================
# 7. CHECK BOT AND SOCKPUPPET LABELS
# ============================================================

def check_account_labels(results, lab):

    if results.empty:

        print("\nNo similar pairs available for label analysis.")

        return results.copy()

    label_data = lab.copy()

    # Use account column as index if available
    if "user" in label_data.columns:

        label_data = label_data.set_index("user")

    label_data.index = label_data.index.astype(str)

    # Read bot labels
    if "is_bot" in label_data.columns:

        bot_map = label_data["is_bot"].to_dict()

    else:

        bot_map = {}

    # Read general account labels
    if "label" in label_data.columns:

        label_map = (
            label_data["label"]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .to_dict()
        )

    else:

        label_map = {}

    # Read sockpuppet information
    if "sockmaster" in label_data.columns:

        sockmaster_map = label_data["sockmaster"].to_dict()

    else:

        sockmaster_map = {}

    output = results.copy()

    output["user1_is_bot"] = (
        output["user1"].map(bot_map).fillna(False)
    )

    output["user2_is_bot"] = (
        output["user2"].map(bot_map).fillna(False)
    )

    output["user1_label"] = (
        output["user1"].map(label_map).fillna("unknown")
    )

    output["user2_label"] = (
        output["user2"].map(label_map).fillna("unknown")
    )

    output["user1_sockmaster"] = (
        output["user1"].map(sockmaster_map)
    )

    output["user2_sockmaster"] = (
        output["user2"].map(sockmaster_map)
    )

    output["bot_related"] = (
        output["user1_is_bot"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )
        |
        output["user2_is_bot"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )
    )

    output["harmful_related"] = (
        output["user1_label"].str.contains(
            "harmful",
            case=False,
            na=False
        )
        |
        output["user2_label"].str.contains(
            "harmful",
            case=False,
            na=False
        )
    )

    master1 = output["user1_sockmaster"]
    master2 = output["user2_sockmaster"]

    same_master = (
        master1.notna()
        & master2.notna()
        & (master1.astype(str) == master2.astype(str))
    )

    user1_is_master = (
        master2.notna()
        & (output["user1"].astype(str) == master2.astype(str))
    )

    user2_is_master = (
        master1.notna()
        & (output["user2"].astype(str) == master1.astype(str))
    )

    output["known_sockpuppet_relationship"] = (
        same_master | user1_is_master | user2_is_master
    )

    return output


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():

    overall_start = time.perf_counter()

    print("\n========== LOADING DATA ==========")

    edits = load_edits()

    blocks = load_blocks()

    print(f"Edit records: {len(edits):,}")

    # Existing classification from labels.py
    lab = labels.build_labels(edits, blocks)

    print(f"Label records: {len(lab):,}")

    # Prepare account page sets
    documents = prepare_documents(edits)

    # --------------------------------------------------------
    # Exact Jaccard
    # --------------------------------------------------------

    jaccard_results, jaccard_time = find_jaccard_pairs(
        documents
    )

    # --------------------------------------------------------
    # MinHash signatures
    # --------------------------------------------------------

    signatures, signature_time = create_minhash_signatures(
        documents
    )

    # --------------------------------------------------------
    # LSH
    # --------------------------------------------------------

    lsh_results, lsh_time, candidate_pairs = find_lsh_pairs(
        signatures,
        documents
    )

    # --------------------------------------------------------
    # Compare methods
    # --------------------------------------------------------

    comparison = compare_methods(
        jaccard_results,
        lsh_results
    )

    # --------------------------------------------------------
    # Check bots and sockpuppets
    # --------------------------------------------------------

    labelled_results = check_account_labels(
        lsh_results,
        lab
    )

    print("\n========== BOT AND SOCKPUPPET RESULTS ==========")

    if not labelled_results.empty:

        print(
            "Pairs involving bots: "
            f"{labelled_results['bot_related'].sum():,}"
        )

        print(
            "Pairs involving harmful accounts: "
            f"{labelled_results['harmful_related'].sum():,}"
        )

        print(
            "Pairs with known sockpuppet relationships: "
            f"{labelled_results['known_sockpuppet_relationship'].sum():,}"
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    jaccard_results.to_csv(
        os.path.join(OUTPUT_DIR, "jaccard_similar_pairs.csv"),
        index=False
    )

    lsh_results.to_csv(
        os.path.join(OUTPUT_DIR, "lsh_similar_pairs.csv"),
        index=False
    )

    labelled_results.to_csv(
        os.path.join(OUTPUT_DIR, "lsh_pairs_with_labels.csv"),
        index=False
    )

    # --------------------------------------------------------
    # Save comparison summary
    # --------------------------------------------------------

    summary = pd.DataFrame([
        {
            "method": "Exact Jaccard",
            "execution_time_seconds": jaccard_time,
            "similar_pairs": len(jaccard_results)
        },
        {
            "method": "LSH (including MinHash signatures)",
            "execution_time_seconds": signature_time + lsh_time,
            "similar_pairs": len(lsh_results)
        }
    ])

    summary.to_csv(
        os.path.join(OUTPUT_DIR, "method_comparison.csv"),
        index=False
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    overall_time = time.perf_counter() - overall_start

    print("\n========== FINAL SUMMARY ==========")

    print(f"Accounts analysed: {len(documents):,}")

    print(f"Jaccard similar pairs: {len(jaccard_results):,}")

    print(f"LSH similar pairs: {len(lsh_results):,}")

    print(f"LSH candidate pairs: {len(candidate_pairs):,}")

    print(f"Jaccard execution time: {jaccard_time:.2f} seconds")

    print(f"MinHash signature creation: {signature_time:.2f} seconds")

    print(f"LSH execution time: {lsh_time:.2f} seconds")

    print(f"Total execution time: {overall_time:.2f} seconds")

    print(f"Results saved in: {OUTPUT_DIR}/")

    print("\nAnalysis completed.")


if __name__ == "__main__":

    main()
