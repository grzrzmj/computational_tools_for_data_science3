"""Figures for final.ipynb. Each function draws one figure and returns it.

Colours: labels are always bot = blue, harmful = orange, normal = grey;
methods are always Isolation Forest = blue, LSH = orange, Graph = green, Combined = yellow.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .config import ROOT
from .evaluate import expected_cumulative_hits

LABEL_COLORS = {"bot": "#257de0", "harmful": "#f47230", "normal": "#b3b3b3"}
METHOD_COLORS = {"Isolation Forest": "#257de0", "LSH": "#f47230", "Graph": "#00b894", "Combined": "#f2a600"}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"

SAVE_DIR = ROOT / "figures"   # every figure is saved here as PDF; set to None to switch off


def _save(fig, name):
    if SAVE_DIR is not None:
        Path(SAVE_DIR).mkdir(exist_ok=True)
        fig.savefig(Path(SAVE_DIR) / f"{name}.pdf", bbox_inches="tight")


def style():
    """Call once at the top of the notebook: sharp (retina) figures, a light font, small text."""
    try:                                   # crisp figures in Jupyter / VS Code on high-resolution screens
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats("retina")
    except ImportError:
        pass
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Inter", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9.5, "axes.titleweight": "normal", "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlelocation": "left",
        "axes.titlepad": 8, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.4, "legend.frameon": False,
    })


def _scores_on(s, index):
    """Every labelled account gets a score; unscored accounts count as least suspicious."""
    s = s[~s.index.duplicated()].reindex(index)
    return s.fillna(s.min())


# ---------- 1-2. data and labels ----------

def edits_per_day(edits):
    per_day = (edits.assign(day=edits.dt.dt.strftime("%b %d"),
                            who=edits.bot.map({True: "Bots", False: "Other accounts"}))
                    .groupby(["day", "who"]).size().unstack("who")[["Other accounts", "Bots"]])
    fig, ax = plt.subplots(figsize=(7, 2.6))
    per_day.plot.bar(ax=ax, color=[LABEL_COLORS["normal"], LABEL_COLORS["bot"]], width=0.8,
                     edgecolor="white", linewidth=1, rot=0)
    ax.set(title="Edits per day", xlabel="", ylabel="Edits")
    ax.legend(title=None, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0))
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    _save(fig, "edits_per_day")
    return fig, per_day


def accounts_vs_edits(edits, lab):
    """Share of accounts vs share of edits per label: few bots make many edits."""
    order = ["bot", "harmful", "normal"]
    acc = lab["label"].value_counts(normalize=True).reindex(order)
    ed = edits["user"].map(lab["label"]).fillna("normal").value_counts(normalize=True).reindex(order)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.0), sharey=True)
    for ax, data, title in [(axes[0], acc, "Share of accounts"), (axes[1], ed, "Share of edits")]:
        ax.barh(order, data.values, color=[LABEL_COLORS[o] for o in order], height=0.6)
        for y, v in enumerate(data.values):
            ax.text(v + 0.01, y, f"{v:.1%}", va="center", color=TEXT, fontsize=7.5)
        ax.set(title=title, xlim=(0, 1.15))
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].invert_yaxis()
    fig.tight_layout()
    _save(fig, "accounts_vs_edits")
    return fig


def block_categories(lab, not_harmful=("username", "self")):
    counts = lab["block_category"].value_counts().sort_values()
    colors = [LABEL_COLORS["normal"] if c in not_harmful else LABEL_COLORS["harmful"] for c in counts.index]
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(counts) + 0.8))
    ax.barh(counts.index.str.replace("_", " "), counts.values, color=colors, height=0.6)
    for y, v in enumerate(counts.values):
        ax.text(v + counts.max() * 0.01, y, f"{v:,}", va="center", color=TEXT, fontsize=7.5)
    ax.set(title="Blocked accounts by reason (grey: not counted as harmful)", xlabel="Accounts")
    ax.grid(axis="y", visible=False)
    _save(fig, "block_categories")
    return fig


# ---------- 3. Isolation Forest ----------

def score_by_label(scores, lab, title="Isolation Forest score by label", xlabel="Anomaly score"):
    """Distribution of a score for each label (each curve sums to 1)."""
    s = scores[~scores.index.duplicated()]
    df = pd.DataFrame({"score": s, "label": lab["label"].reindex(s.index).fillna("normal")})
    bins = np.linspace(df["score"].min(), df["score"].max(), 40)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    for label in ["normal", "harmful", "bot"]:
        x = df.loc[df["label"] == label, "score"]
        if len(x):
            ax.hist(x, bins=bins, weights=np.ones(len(x)) / len(x), histtype="step", linewidth=1.4,
                    color=LABEL_COLORS[label], label=f"{label} ({len(x):,})")
    ax.set(title=title, xlabel=xlabel, ylabel="Share of accounts")
    ax.legend()
    _save(fig, "isoforest_scores")
    return fig


def feature_by_label(feats, lab, columns, log=()):
    """Small multiples: median and middle 50% of each feature, per label."""
    df = feats[columns].join(lab["label"]).fillna({"label": "normal"})
    order = ["normal", "harmful", "bot"]
    fig, axes = plt.subplots(1, len(columns), figsize=(2.3 * len(columns), 2.4))
    for ax, col in zip(np.atleast_1d(axes), columns):
        q = df.groupby("label")[col].quantile([0.25, 0.5, 0.75]).unstack().reindex(order)
        if col in log:
            q = q.clip(lower=0.5)          # log axis: values below 0.5 are drawn at 0.5
        for y, (label, row) in enumerate(q.iterrows()):
            ax.plot([row[0.25], row[0.75]], [y, y], color=LABEL_COLORS[label], linewidth=4, alpha=0.35,
                    solid_capstyle="round")
            ax.plot(row[0.5], y, "o", color=LABEL_COLORS[label], markersize=5)
        ax.set(title=col.replace("_", " ") + (" (log)" if col in log else ""), yticks=range(len(order)), ylim=(-0.6, len(order) - 0.4))
        ax.set_yticklabels(order if ax is np.atleast_1d(axes)[0] else [])
        if col in log:
            ax.set_xscale("log")
        ax.margins(x=0.15)
        ax.grid(axis="y", visible=False)
        ax.title.set_fontsize(8)
    fig.suptitle("Behaviour per label: median (dot) and middle 50% (bar); log axis where marked", x=0.01, ha="left",
                 fontsize=9.5)
    fig.tight_layout()
    fig.subplots_adjust(top=0.75)
    _save(fig, "features_by_label")
    return fig


# ---------- 4. LSH ----------

def s_curve(b, r, threshold):
    """Probability that a pair becomes an LSH candidate, by its Jaccard similarity."""
    s = np.linspace(0, 1, 201)
    p = 1 - (1 - s ** r) ** b
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    ax.plot(s, p, color=METHOD_COLORS["LSH"], linewidth=1.4)
    ax.axvline(threshold, color=MUTED, linestyle="--", linewidth=1)
    ax.text(threshold + 0.02, 0.05, f"threshold {threshold}", color=MUTED, fontsize=7.5)
    ax.set(title=f"LSH S-curve (b = {b} bands, r = {r} rows)", xlabel="Jaccard similarity of two accounts",
           ylabel="P(candidate pair)", xlim=(0, 1), ylim=(0, 1.02))
    _save(fig, "lsh_s_curve")
    return fig


def harmful_share_by_similarity(pairs, lab, bins=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0)):
    """For pairs found by LSH: how often is at least one of the two accounts harmful?"""
    bad = lab["label"].eq("harmful")
    p = pairs.assign(harmful=pairs["user1"].map(bad).fillna(False) | pairs["user2"].map(bad).fillna(False),
                     band=pd.cut(pairs["jaccard"], bins=list(bins), include_lowest=True))
    t = p.groupby("band", observed=False).agg(pairs=("harmful", "size"), share=("harmful", "mean"))
    base = 1 - (1 - bad.mean()) ** 2              # chance for a random pair
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    names = [f"{iv.left:.1f}-{iv.right:.1f}" for iv in t.index]
    ax.bar(names, t["share"], color=METHOD_COLORS["LSH"], width=0.6)
    for x, (v, n) in enumerate(zip(t["share"], t["pairs"])):
        ax.text(x, v + 0.01, f"{v:.0%}\n({n:,} pairs)", ha="center", va="bottom", color=TEXT, fontsize=7)
    ax.axhline(base, color=MUTED, linestyle="--", linewidth=1, label=f"two random accounts ({base:.0%})")
    ax.legend(fontsize=7, loc="upper left")
    ax.set(title="LSH pairs with a harmful account, by similarity", xlabel="Jaccard similarity",
           ylabel="Pairs with a harmful account", ylim=(0, min(1, t["share"].max() * 1.35 + 0.05)))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", visible=False)
    _save(fig, "lsh_similarity")
    return fig, t


# ---------- 5. graph ----------

def community_scatter(summary, base_rate):
    """Every Louvain community: size against share of harmful accounts."""
    share = summary["harmful"] / summary["size"]
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.scatter(summary["size"], share, s=12, color=METHOD_COLORS["Graph"], alpha=0.6, edgecolor="white",
               linewidth=0.5)
    ax.axhline(base_rate, color=MUTED, linestyle="--", linewidth=1, label=f"all accounts ({base_rate:.1%})")
    ax.legend(fontsize=7, loc="upper right")
    ax.set(xscale="log", title="Louvain communities: size vs harmful share", xlabel="Accounts in community (log)",
           ylabel="Harmful accounts")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _save(fig, "community_scatter")
    return fig


def draw_community(G, members, lab, title, seed=0):
    """Draw one community: accounts coloured by label, links = shared pages."""
    H = G.subgraph(members)
    pos = nx.spring_layout(H, weight="weight", seed=seed, k=1.5 / np.sqrt(max(len(H), 1)))
    label = lab["label"].reindex(list(H.nodes)).fillna("normal")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    w = np.array([d.get("weight", 1.0) for *_, d in H.edges(data=True)])
    nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#cccccc",
                           width=0.2 + 1.2 * w / w.max() if len(w) else 0.5)
    for name in ["normal", "harmful", "bot"]:
        nodes = [n for n in H.nodes if label[n] == name]
        nx.draw_networkx_nodes(H, pos, nodelist=nodes, ax=ax, node_color=LABEL_COLORS[name], node_size=30,
                               edgecolors="white", linewidths=0.6, label=f"{name} ({len(nodes)})")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=7)
    ax.axis("off")
    _save(fig, "community")
    return fig


def sock_families(group_report):
    """Two accounts of the same person vs two random accounts: how often in the same group?"""
    t = group_report[["sock_together", "random_together"]].dropna()
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.bar(x - 0.2, t["sock_together"], 0.38, color=LABEL_COLORS["harmful"], label="same person (sockpuppets)")
    ax.bar(x + 0.2, t["random_together"], 0.38, color=LABEL_COLORS["normal"], label="two random accounts")
    for i, (a, b) in enumerate(t.values):
        ax.text(i - 0.2, a + 0.01, f"{a:.0%}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.text(i + 0.2, b + 0.01, f"{b:.1%}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set(xticks=x, title="Do accounts of one person end up in the same group?",
           ylabel="Pairs in the same group", ylim=(0, max(0.1, t.values.max() * 1.6)))
    ax.set_xticklabels(t.index)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="upper left")
    _save(fig, "sock_families")
    return fig


# ---------- 6. evaluation ----------

def roc_curves(scores, lab):
    """ROC curve of every method, for bots and for harmful accounts."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, target in zip(axes, ["bot", "harmful"]):
        y = (lab["label"] == target).to_numpy()
        for name, s in scores.items():
            v = _scores_on(s, lab.index).to_numpy()
            order = np.argsort(-v, kind="stable")
            hits, vs = y[order], v[order]
            ends = np.r_[np.flatnonzero(vs[1:] != vs[:-1]), len(vs) - 1]   # one point per distinct score
            tpr = np.r_[0, np.cumsum(hits)[ends] / hits.sum()]
            fpr = np.r_[0, np.cumsum(~hits)[ends] / (~hits).sum()]
            auc = np.trapezoid(tpr, fpr)
            ax.plot(fpr, tpr, color=METHOD_COLORS.get(name, MUTED), linewidth=1.4, label=f"{name} ({auc:.2f})")
        ax.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1)
        ax.set(title=f"Finding {'bots' if target == 'bot' else 'harmful accounts'}",
               xlabel="False positive rate", xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(title="method (ROC-AUC)", fontsize=7, title_fontsize=7, loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.tight_layout()
    _save(fig, "roc")
    return fig


def precision_at_k(scores, lab, target="harmful", k_max=1000):
    """Share of `target` among each method's k most suspicious accounts, against the base rate."""
    y = (lab["label"] == target).to_numpy()
    k = np.arange(1, k_max + 1)
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for name, s in scores.items():
        hits = expected_cumulative_hits(y, _scores_on(s, lab.index).to_numpy())[:k_max]
        ax.plot(k, hits / k, color=METHOD_COLORS.get(name, MUTED), linewidth=1.4, label=name)
    ax.axhline(y.mean(), color=MUTED, linestyle="--", linewidth=1, label=f"all accounts ({y.mean():.1%})")
    ax.set(xscale="log", title=f"Share of {target} accounts among the k most suspicious",
           xlabel="k (log scale)", ylabel="Precision@k", ylim=(0, 1.02))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(fontsize=7)
    _save(fig, f"precision_at_k_{target}")
    return fig
