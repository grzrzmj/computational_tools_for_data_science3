""" Find Wikipedia accounts that edit similar pages using MinHash and LSH."""

import time
from itertools import combinations

import pandas as pd
from datasketch import MinHash, MinHashLSH


from src.load import load_edits, load_blocks
from src import labels

# ---------- settings ----------

NUM_PERM = 128
THRESHOLD = 0.30
MIN_PAGES = 3
ARTICLE_NAMESPACE = 0


# ---------- preparing account documents ----------

def prepare_documents(edits):
    """
    Represent each account as a set of unique article pages.

    Only namespace 0 (Wikipedia articles) is included.
    Accounts with fewer than MIN_PAGES are excluded.
    """

    required_columns = {"user", "title", "namespace"}
    missing = required_columns - set(edits.columns)

    if missing:
        raise ValueError(f"Missing columns in edits: {missing}")

    data = edits[["user", "title", "namespace"]].copy()

    data = data.dropna(subset=["user", "title"])

    data["user"] = data["user"].astype(str)

    data["namespace"] = pd.to_numeric(
        data["namespace"],
        errors="coerce"
    )

    data = data.dropna(subset=["namespace"])

    # Keep only article pages.
    data = data[
        data["namespace"] == ARTICLE_NAMESPACE
    ]

    # Remove duplicate account-page combinations.
    data = data.drop_duplicates(
        subset=["user", "title"]
    )

    # Create one set of pages for each account.
    documents = (
        data.groupby("user")["title"]
        .apply(set)
        .to_dict()
    )

    # Remove accounts with fewer than MIN_PAGES.
    documents = {
        user: pages
        for user, pages in documents.items()
        if len(pages) >= MIN_PAGES
    }

    return documents


# ---------- exact Jaccard similarity ----------

def jaccard_similarity(set1, set2):
    """
    Calculate exact Jaccard similarity between two sets.

    Jaccard similarity = intersection / union
    """

    union = set1 | set2

    if not union:
        return 0.0

    intersection = set1 & set2

    return len(intersection) / len(union)


def find_jaccard_pairs(documents):
    """
    Compare every possible pair of accounts using
    exact Jaccard similarity.
    """

    start = time.perf_counter()

    users = list(documents.keys())

    total_pairs = len(users) * (len(users) - 1) // 2

    print(f"Total account pairs to compare: {total_pairs:,}")

    results = []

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

    result_df = pd.DataFrame(
        results,
        columns=[
            "user1",
            "user2",
            "jaccard",
            "shared_pages"
        ]
    )

    print(f"Jaccard execution time: {elapsed:.2f} seconds")
    print(f"Similar pairs found: {len(result_df):,}")

    return result_df, elapsed


# ---------- creating MinHash signatures ----------

def create_minhash_signatures(documents):
    """
    Create one MinHash signature for each account.
    """

    start = time.perf_counter()

    signatures = {}

    for user, pages in documents.items():

        minhash = MinHash(num_perm=NUM_PERM)

        for page in pages:

            minhash.update(
                str(page).encode("utf-8")
            )

        signatures[user] = minhash

    elapsed = time.perf_counter() - start

    print(f"Signatures created: {len(signatures):,}")
    print(f"Signature creation time: {elapsed:.2f} seconds")

    return signatures, elapsed


# ---------- finding similar pairs using LSH ----------

def find_lsh_pairs(signatures, documents):
    """
    Use LSH to find candidate account pairs.

    Verify every candidate using exact Jaccard similarity.
    """

    start = time.perf_counter()

    lsh = MinHashLSH(
        threshold=THRESHOLD,
        num_perm=NUM_PERM
    )

    # Insert signatures into the LSH index.
    for user, signature in signatures.items():

        lsh.insert(
            user,
            signature
        )

    candidate_pairs = set()

    # Find candidate pairs for each account.
    for user, signature in signatures.items():

        candidates = lsh.query(signature)

        for candidate in candidates:

            if candidate == user:
                continue

            pair = tuple(sorted([user, candidate]))

            candidate_pairs.add(pair)

    # Verify candidates using exact Jaccard similarity.
    verified_results = []

    for user1, user2 in candidate_pairs:

        pages1 = documents[user1]
        pages2 = documents[user2]

        similarity = jaccard_similarity(
            pages1,
            pages2
        )

        if similarity >= THRESHOLD:

            verified_results.append({
                "user1": user1,
                "user2": user2,
                "jaccard": similarity,
                "shared_pages": len(pages1 & pages2)
            })

    elapsed = time.perf_counter() - start

    result_df = pd.DataFrame(
        verified_results,
        columns=[
            "user1",
            "user2",
            "jaccard",
            "shared_pages"
        ]
    )

    print(f"LSH candidate pairs: {len(candidate_pairs):,}")
    print(f"Verified similar pairs: {len(result_df):,}")

    print(
        "LSH execution time "
        f"(including index and verification): {elapsed:.2f} seconds"
    )

    return result_df, elapsed, candidate_pairs


# ---------- comparing Jaccard and LSH ----------

def compare_methods(jaccard_results, lsh_results):
    """
    Compare the pairs found by exact Jaccard
    with the pairs found by LSH.
    """

    exact_pairs = set(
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

    common_pairs = exact_pairs & lsh_pairs

    missed_pairs = exact_pairs - lsh_pairs

    if exact_pairs:
        recall = len(common_pairs) / len(exact_pairs)
    else:
        recall = 0.0

    comparison = {
        "jaccard_pairs": len(exact_pairs),
        "lsh_pairs": len(lsh_pairs),
        "common_pairs": len(common_pairs),
        "missed_pairs": len(missed_pairs),
        "recall": recall
    }

    print("\n========== JACCARD VS LSH ==========")

    print(f"Jaccard similar pairs: {len(exact_pairs):,}")
    print(f"LSH similar pairs: {len(lsh_pairs):,}")
    print(f"Pairs found by both methods: {len(common_pairs):,}")
    print(f"Pairs missed by LSH: {len(missed_pairs):,}")

    print(
        f"LSH recall compared with exact Jaccard: {recall:.4f}"
    )

    return comparison


# ---------- checking account labels ----------

def check_account_labels(results, lab):
    """
    Add bot, harmful and sockmaster information
    to each LSH pair.
    """

    results = results.copy()

    if results.empty:

        results["user1_is_bot"] = pd.Series(dtype=bool)
        results["user2_is_bot"] = pd.Series(dtype=bool)
        results["user1_label"] = pd.Series(dtype=object)
        results["user2_label"] = pd.Series(dtype=object)
        results["user1_sockmaster"] = pd.Series(dtype=object)
        results["user2_sockmaster"] = pd.Series(dtype=object)
        results["bot_related"] = pd.Series(dtype=bool)
        results["harmful_related"] = pd.Series(dtype=bool)
        results["known_sockpuppet_relationship"] = pd.Series(dtype=bool)

        return results

    lab = lab.copy()
    lab.index = lab.index.astype(str)

    # Ensure required label columns exist.
    if "is_bot" not in lab.columns:
        lab["is_bot"] = False

    if "label" not in lab.columns:
        lab["label"] = "normal"

    if "sockmaster" not in lab.columns:
        lab["sockmaster"] = None

    results["user1"] = results["user1"].astype(str)
    results["user2"] = results["user2"].astype(str)

    # Add information for the first account.
    results["user1_is_bot"] = (
        results["user1"]
        .map(lab["is_bot"])
        .fillna(False)
        .astype(bool)
    )

    results["user1_label"] = (
        results["user1"]
        .map(lab["label"])
        .fillna("normal")
    )

    results["user1_sockmaster"] = (
        results["user1"]
        .map(lab["sockmaster"])
    )

    # Add information for the second account.
    results["user2_is_bot"] = (
        results["user2"]
        .map(lab["is_bot"])
        .fillna(False)
        .astype(bool)
    )

    results["user2_label"] = (
        results["user2"]
        .map(lab["label"])
        .fillna("normal")
    )

    results["user2_sockmaster"] = (
        results["user2"]
        .map(lab["sockmaster"])
    )

    # Check whether at least one account is a bot.
    results["bot_related"] = (
        results["user1_is_bot"]
        | results["user2_is_bot"]
    )

    # Check whether at least one account is harmful.
    results["harmful_related"] = (
        results["user1_label"].eq("harmful")
        | results["user2_label"].eq("harmful")
    )

    # Check known sockpuppet relationships.
    same_master = (
        results["user1_sockmaster"].notna()
        & results["user2_sockmaster"].notna()
        & (
            results["user1_sockmaster"].astype(str)
            == results["user2_sockmaster"].astype(str)
        )
    )

    user1_is_master = (
        results["user2_sockmaster"].notna()
        & (
            results["user2_sockmaster"].astype(str)
            == results["user1"]
        )
    )

    user2_is_master = (
        results["user1_sockmaster"].notna()
        & (
            results["user1_sockmaster"].astype(str)
            == results["user2"]
        )
    )

    results["known_sockpuppet_relationship"] = (
        same_master
        | user1_is_master
        | user2_is_master
    )

    return results


# ---------- finding connected groups ----------

def find_groups(pairs):
    """
    Find connected groups of accounts from LSH pairs.

    Accounts connected directly or indirectly
    belong to the same group.
    """

    if pairs.empty:

        return pd.DataFrame(
            columns=["group_id", "user", "group_size"]
        )

    adjacency = {}

    for _, row in pairs.iterrows():

        user1 = str(row["user1"])
        user2 = str(row["user2"])

        adjacency.setdefault(user1, set()).add(user2)
        adjacency.setdefault(user2, set()).add(user1)

    visited = set()
    groups = []
    group_id = 0

    for user in adjacency:

        if user in visited:
            continue

        group_id += 1

        stack = [user]
        component = []

        visited.add(user)

        while stack:

            current = stack.pop()

            component.append(current)

            for neighbour in adjacency[current]:

                if neighbour not in visited:

                    visited.add(neighbour)
                    stack.append(neighbour)

        group_size = len(component)

        for account in component:

            groups.append({
                "group_id": group_id,
                "user": account,
                "group_size": group_size
            })

    return pd.DataFrame(groups)


# ---------- running the complete pipeline ----------

def run_lsh(edits, lab=None, pipeline_start=None):
    """
    Run the complete Jaccard and MinHash-LSH analysis.

    Results are returned in memory.
    No files are saved.
    """

    if pipeline_start is None:
        pipeline_start = time.perf_counter()

    # Build labels if they were not provided.
    if lab is None:

        blocks = load_blocks()

        lab = labels.build_labels(
            edits,
            blocks
        )

    print(f"Edit records: {len(edits):,}")
    print(f"Label records: {len(lab):,}")

    # Prepare account page sets.
    documents = prepare_documents(edits)

    print(f"Accounts analysed: {len(documents):,}")

    if len(documents) < 2:
        raise ValueError(
            "Not enough accounts with the required number "
            "of edited pages to compare."
        )

    # Run exact Jaccard comparison.
    print("\nRunning exact Jaccard comparison...")

    jaccard_results, jaccard_time = (
        find_jaccard_pairs(documents)
    )

    # Create MinHash signatures.
    print("\nCreating MinHash signatures...")

    signatures, minhash_time = (
        create_minhash_signatures(documents)
    )

    # Run LSH comparison.
    print("\nRunning LSH comparison...")

    lsh_results, lsh_time, candidate_pairs = (
        find_lsh_pairs(
            signatures,
            documents
        )
    )

    # Compare both methods.
    comparison = compare_methods(
        jaccard_results,
        lsh_results
    )

    # Add account labels to LSH results.
    labelled_results = check_account_labels(
        lsh_results,
        lab
    )

    # Count bot, harmful and sockpuppet-related pairs.
    bot_pairs = int(labelled_results["bot_related"].sum())

    harmful_pairs = int(
        labelled_results["harmful_related"].sum()
    )

    sockpuppet_pairs = int(
        labelled_results[
            "known_sockpuppet_relationship"
        ].sum()
    )

    print("\n========== BOT AND SOCKPUPPET RESULTS ==========")

    print(f"Pairs involving bots: {bot_pairs:,}")
    print(f"Pairs involving harmful accounts: {harmful_pairs:,}")

    print(
        f"Pairs with known sockpuppet relationships: "
        f"{sockpuppet_pairs:,}"
    )

    # Find connected groups.
    groups = find_groups(lsh_results)

    # Calculate total execution time.
    total_time = time.perf_counter() - pipeline_start

    timing = {
        "jaccard": jaccard_time,
        "minhash": minhash_time,
        "lsh": lsh_time,
        "total": total_time
    }

    print("\n========== FINAL SUMMARY ==========")

    print(f"Accounts analysed: {len(documents):,}")
    print(f"Jaccard similar pairs: {len(jaccard_results):,}")
    print(f"LSH similar pairs: {len(lsh_results):,}")
    print(f"LSH candidate pairs: {len(candidate_pairs):,}")

    print(f"Jaccard execution time: {jaccard_time:.2f} seconds")
    print(f"MinHash signature creation: {minhash_time:.2f} seconds")
    print(f"LSH execution time: {lsh_time:.2f} seconds")
    print(f"Total execution time: {total_time:.2f} seconds")

    print("\nAnalysis completed.")

    return {
        "scores": labelled_results,
        "groups": groups,
        "pairs": lsh_results,
        "jaccard": jaccard_results,
        "comparison": comparison,
        "documents": documents,
        "signatures": signatures,
        "candidate_pairs": candidate_pairs,
        "timing": timing
    }


# ---------- run from terminal ----------

def run_and_save(edits):
    """Run MinHash + LSH (without the brute-force comparison) and save the similar pairs
    to data/processed/lsh_pairs.csv for final.ipynb."""
    from src.config import PROCESSED
    documents = prepare_documents(edits)
    signatures, _ = create_minhash_signatures(documents)
    pairs, _, _ = find_lsh_pairs(signatures, documents)
    pairs.to_csv(PROCESSED / "lsh_pairs.csv", index=False)
    print(f"Saved {len(pairs):,} pairs to data/processed/lsh_pairs.csv")
    return pairs

if __name__ == "__main__":

    pipeline_start = time.perf_counter()

    print("\n========== LOADING DATA ==========")

    edits = load_edits()
    blocks = load_blocks()

    print(f"Edit records: {len(edits):,}")
    print(f"Block records: {len(blocks):,}")

    lab = labels.build_labels(
        edits,
        blocks
    )

    print("\nAccount label counts:")
    print(lab["label"].value_counts().to_string())

    results = run_lsh(
        edits,
        lab,
        pipeline_start=pipeline_start
    )
