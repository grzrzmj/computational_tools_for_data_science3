"""co-edit graph of accounts, split into groups with Louvain.

    from src.load import load_edits, load_blocks
    from src import labels, graph

    edits = load_edits()
    lab = labels.build_labels(edits, load_blocks())

    G = graph.build_graph(edits, day="2026-11-12")      # or day=None for the whole week
    groups = graph.louvain(G)
    graph.modularity(G, groups)                          # our own modularity
    scores = graph.account_scores(G, groups, lab)        # one row per account, for evaluate.py
    graph.community_summary(scores).head(20)             # which groups hold the harmful accounts
    graph.sock_cohesion(scores, lab)                     # do sockpuppets of one person share a group?

how the graph is built:
    nodes  accounts that share at least one page with another account
    edges  two accounts edited the same page(s)
    pages  articles (ns 0) and their talk pages (ns 1), counted as the same page.
        user talk and Wikipedia: pages are left out: warnings and vandalism reports
        would link vandals to the people warning them. 
        would link vandals to the people warning them.

down-weighting, so hubs don't connect everyone:
    page a page with k editors adds 1/(k-1) to each pair (Newman's collaboration weight),
        pages with more than max_editors editors are dropped
    account  the weight is divided by sqrt(pages_u * pages_v), so very active accounts
        (mostly bots) don't get huge weights just by editing everything
"""
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse

NAMESPACES = (0, 1)


# ---------- building the graph ----------

def page_key(edits):
    """'Talk:X' and 'X' become the same page."""
    return edits["title"].where(edits["namespace"] != 1, edits["title"].str.removeprefix("Talk:"))


def build_graph(edits, day=None, namespaces=NAMESPACES, max_editors=100, min_weight=0.0):
    """weighted co-edit graph. day='2026-11-12' keeps only that (UTC) day."""
    e = edits[edits["namespace"].isin(namespaces)]
    if day is not None:
        e = e[e["dt"].dt.strftime("%Y-%m-%d") == day]
    e = pd.DataFrame({"user": e["user"], "page": page_key(e)}).drop_duplicates()

    k = e.groupby("page")["user"].transform("size")       # editors per page
    n_pages = e.groupby("user")["page"].transform("size")  # pages per account (before filtering)
    e = e.assign(k=k, n_pages=n_pages)
    e = e[(e["k"] >= 2) & (e["k"] <= max_editors)]

    users, u = np.unique(e["user"], return_inverse=True)
    _, p = np.unique(e["page"], return_inverse=True)
    B = sparse.csr_matrix((np.ones(len(e)), (u, p)))       # account x page
    w = 1.0 / (e.groupby(p)["k"].first().to_numpy() - 1)   # page weight
    A = sparse.triu(B @ sparse.diags(w) @ B.T, k=1).tocoo()  # each pair once, no self loops

    deg = e.groupby(u)["n_pages"].first().to_numpy()
    weight = A.data / np.sqrt(deg[A.row] * deg[A.col])
    keep = weight > min_weight

    G = nx.Graph()
    G.add_weighted_edges_from(zip(users[A.row[keep]], users[A.col[keep]], weight[keep]))
    temp = set(edits.loc[edits["is_temp"], "user"])
    nx.set_node_attributes(G, {n: n in temp for n in G}, "is_temp")
    print(f"Graph: {G.number_of_nodes():,} accounts, {G.number_of_edges():,} edges "
        f"({len(users) - G.number_of_nodes():,} accounts lost all edges to min_weight)")
    return G


# ---------- clustering ----------

def louvain(G, resolution=1.0, seed=0, max_levels=20):
    """Louvain, written by us. list of groups (sets of accounts), largest first.
    repeats two phases until nothing changes:
    1. move nodes: each node joins the neighbouring group that raises modularity most.
        moving node i into group c gains   k_i,c / m - resolution * tot_c * k_i / (2 m^2)
            k_i,c: weight from i to nodes in c
            k_i: weighted degree of i
            tot_c: sum of degrees in c
            m: total edge weight
    2. merge: every group becomes one node; edges inside a group become a self loop.
    """
    rng = np.random.default_rng(seed)
    adj = {n: {} for n in G} # node -> {neighbour: weight}, self loops allowed
    for a, b, w in G.edges(data="weight", default=1.0):
        adj[a][b] = adj[a].get(b, 0.0) + w
        if a != b:
            adj[b][a] = adj[b].get(a, 0.0) + w
    members = {n: {n} for n in G} # current node -> original accounts

    for _ in range(max_levels):
        part, moved = _move_nodes(adj, resolution, rng)
        if not moved:
            break
        adj, members = _merge(adj, part, members)
    return sorted(members.values(), key=len, reverse=True)


def _degree(adj, n):
    return sum(adj[n].values()) + adj[n].get(n, 0.0) # a self loop counts twice


def _move_nodes(adj, resolution, rng):
    """phase 1. returns node -> group and whether any node moved."""
    k = {n: _degree(adj, n) for n in adj}
    m2 = sum(k.values()) # 2m
    if m2 == 0:
        return {n: n for n in adj}, False
    part = {n: n for n in adj}
    tot = dict(k) # group -> sum of degrees
    nodes = list(adj)
    moved_any = False
    improved = True
    while improved:
        improved = False
        for i in rng.permutation(len(nodes)):
            n = nodes[i]
            old = part[n]
            links = {} # group -> weight from n into it
            for v, w in adj[n].items():
                if v != n:
                    links[part[v]] = links.get(part[v], 0.0) + w
            tot[old] -= k[n]                       # take n out of its group
            best, best_gain = old, links.get(old, 0.0) - resolution * tot[old] * k[n] / m2
            for c, w in links.items():
                gain = w - resolution * tot[c] * k[n] / m2   # same formula, times m
                if gain > best_gain + 1e-12:
                    best, best_gain = c, gain
            tot[best] += k[n]
            if best != old:
                part[n] = best
                improved = moved_any = True
    return part, moved_any


def _merge(adj, part, members):
    """phase 2. one node per group, edge weights summed."""
    new_adj = {c: {} for c in set(part.values())}
    for a, nbrs in adj.items():
        for b, w in nbrs.items():
            ca, cb = part[a], part[b]
            if a == b:                             # existing self loop, stored once
                new_adj[ca][ca] = new_adj[ca].get(ca, 0.0) + w
            elif ca == cb:                         # inside edge, seen from both ends -> halve
                new_adj[ca][ca] = new_adj[ca].get(ca, 0.0) + w / 2
            else:
                new_adj[ca][cb] = new_adj[ca].get(cb, 0.0) + w
    new_members = {c: set() for c in new_adj}
    for n, c in part.items():
        new_members[c] |= members[n]
    return new_adj, new_members


def modularity(G, groups, resolution=1.0):
    """Q = sum over groups of  L_c / m  -  resolution * (d_c / 2m)^2
        L_c  total weight of edges inside group c
        d_c  sum of weighted degrees of the accounts in c
        m    total edge weight
    written by us; should match nx.community.modularity."""
    group_of = {n: i for i, g in enumerate(groups) for n in g}
    inside = np.zeros(len(groups))
    degree = np.zeros(len(groups))
    m = 0.0
    for a, b, w in G.edges(data="weight", default=1.0):
        m += w
        degree[group_of[a]] += w
        degree[group_of[b]] += w
        if group_of[a] == group_of[b]:
            inside[group_of[a]] += w
    return float(np.sum(inside / m - resolution * (degree / (2 * m)) ** 2))


# ---------- results ----------

def account_scores(G, groups, lab):
    """one row per account in the graph.
    score = share of the OTHER accounts in its group that are harmful or bots
    (the account itself is left out, so its own label doesn't leak into its score)."""
    rows = [(n, i, len(g)) for i, g in enumerate(groups) for n in g]
    df = pd.DataFrame(rows, columns=["user", "community", "size"]).set_index("user")
    df["is_temp"] = pd.Series(nx.get_node_attributes(G, "is_temp"))
    df["label"] = lab["label"].reindex(df.index).fillna("normal")
    bad = df["label"].isin(["harmful", "bot"]).astype(int)
    group_bad = bad.groupby(df["community"]).transform("sum")
    df["score"] = ((group_bad - bad) / (df["size"] - 1)).where(df["size"] > 1, 0.0)
    return df.sort_values("score", ascending=False)


def community_summary(scores, min_size=5):
    """per group: size, counts per label, and lift = harmful share / harmful share overall."""
    s = scores[scores["size"] >= min_size]
    t = pd.crosstab(s["community"], s["label"])
    for c in ("bot", "harmful", "normal"):
        if c not in t:
            t[c] = 0
    t["size"] = t[["bot", "harmful", "normal"]].sum(axis=1)
    t["temp"] = s.groupby("community")["is_temp"].sum()
    base_h = (scores["label"] == "harmful").mean()
    base_b = (scores["label"] == "bot").mean()
    t["harmful_lift"] = (t["harmful"] / t["size"]) / base_h if base_h else np.nan
    t["bot_lift"] = (t["bot"] / t["size"]) / base_b if base_b else np.nan
    return t.sort_values(["harmful_lift", "size"], ascending=False)


def sock_cohesion(scores, lab, n_random=1000, seed=0):
    """for each sockmaster with 2+ accounts in the graph: share of account pairs that are in the
    same group, compared with random pairs of accounts (what you'd get by chance)."""
    socks = lab["sockmaster"].dropna()
    socks = socks[socks.index.isin(scores.index)]
    comm = scores["community"]
    same = total = 0
    masters = 0
    for _, accts in socks.groupby(socks):
        if len(accts) < 2:
            continue
        masters += 1
        c = comm[accts.index].to_numpy()
        same += sum(c[i] == c[j] for i in range(len(c)) for j in range(i + 1, len(c)))
        total += len(c) * (len(c) - 1) // 2
    rng = np.random.default_rng(seed)
    a, b = rng.choice(comm.to_numpy(), (2, n_random))
    out = {"sockmasters": masters, "pairs": total,
           "same_group": same / total if total else np.nan, "random": float(np.mean(a == b))}
    print(out)
    return out


def run_and_save(edits, lab, day=None):
    """Build the graph, run Louvain and save scores and groups to data/processed for final.ipynb."""
    from .evaluate import save_scores, save_groups
    G = build_graph(edits, day=day)
    groups = louvain(G)
    print(f"Louvain: {len(groups):,} groups, modularity {modularity(G, groups):.3f}")
    scores = account_scores(G, groups, lab)
    save_scores("graph", scores["score"])
    save_groups("louvain", groups)
    return G, groups, scores
