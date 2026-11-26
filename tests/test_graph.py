import networkx as nx
import pandas as pd
import pytest

from src import graph


def fake_edits():
    """two clear groups: a,b,c edit pages P1-P3, x,y,z edit Q1-Q3, one bridge page."""
    rows = []
    for u in "abc":
        rows += [(u, f"P{i}", 0) for i in range(3)]
    for u in "xyz":
        rows += [(u, f"Q{i}", 0) for i in range(3)]
    rows += [("c", "Bridge", 0), ("x", "Talk:Bridge", 1)]   # talk page counts as the same page
    rows += [("a", "User talk:x", 3), ("x", "User talk:x", 3)]  # ns 3 is ignored
    df = pd.DataFrame(rows, columns=["user", "title", "namespace"])
    df["dt"] = pd.Timestamp("2026-11-12", tz="UTC")
    df["is_temp"] = df["user"] == "z"
    return df


def test_graph_and_groups():
    G = graph.build_graph(fake_edits())
    assert set(G) == set("abcxyz")
    assert G.has_edge("c", "x") and not G.has_edge("a", "x")
    assert G.nodes["z"]["is_temp"]
    groups = graph.louvain(G)
    assert {frozenset(g) for g in groups} == {frozenset("abc"), frozenset("xyz")}


def test_modularity_matches_networkx():
    G = graph.build_graph(fake_edits())
    for groups in (graph.louvain(G), [set("abx"), set("cyz")], [set(G)]):
        assert graph.modularity(G, groups) == pytest.approx(nx.community.modularity(G, groups))


def test_louvain_close_to_networkx():
    """our Louvain should reach about the same modularity as networkx's on a harder graph."""
    G = nx.planted_partition_graph(8, 30, 0.3, 0.02, seed=1)
    ours = graph.louvain(G)
    theirs = nx.community.louvain_communities(G, seed=0)
    assert sum(len(g) for g in ours) == len(G)
    assert graph.modularity(G, ours) == pytest.approx(nx.community.modularity(G, theirs), abs=0.02)


def test_scores_leave_self_out():
    G = graph.build_graph(fake_edits())
    groups = graph.louvain(G)
    lab = pd.DataFrame({"label": ["harmful", "normal", "normal"], "sockmaster": [None, None, None]},
                       index=["a", "b", "c"])
    s = graph.account_scores(G, groups, lab)
    assert s.loc["a", "score"] == 0
    assert s.loc["b", "score"] == pytest.approx(0.5)
    assert s.loc["x", "score"] == 0
