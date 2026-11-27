"""who is a bot, who is harmful, and which sockpuppets belong together.

    from src.load import load_edits, load_blocks
    from src import labels

    edits, blocks = load_edits(), load_blocks()
    lab = labels.build_labels(edits, blocks)
    lab["label"].value_counts()

three labels per account:
    bot      Wikipedia's bot flag on its edits, or member of the bot group
    harmful  blocked (vandalism, sockpuppetry, spam, disruption, ...), not just for a bad username
    normal   everyone else

optional extra labels from the Wikipedia API (run once, they are saved to data/processed):
    labels.fetch_bot_group()              all approved bot accounts
    labels.fetch_block_status(accounts)   blocks made AFTER our collection window
    labels.fetch_sock_categories(blocked) which person is behind each sockpuppet
"""
import re
import time

import pandas as pd
import requests

from .config import API_URL, PROCESSED, USER_AGENT

# block reason -> category. the first match wins.
CATEGORIES = [
    ("self",       r"self-requested"),                                  # the user asked to be blocked
    ("unapproved_bot", r"bot script|\bBRFA\b|unapproved bot"),              # a bot running without approval
    ("sock",       r"sock|multiple accounts|checkuser|evad|evasion|long-term abuse|\bLTA\b"),
    ("spam",       r"spam|advertis|promot|soablock|paid editing|WP:PAID"),
    ("vandal",     r"vandal|vblock"),
    ("disruptive", r"disrupt|edit warring|ewblock|3RR|three-revert|harass|NOTHERE|not here to"
                   r"|edit filter|unsourced|unconstructive|removal of content"),
    ("username",   r"username|ublock"),
]
NOT_HARMFUL = {"username", "self"}   # blocked because of the account name, or at the user's own request

REVERT = re.compile(r"(?i)\b(?:undid|revert)")
REVERTED_USER = re.compile(r"by \[\[Special:Contrib(?:utions|s)/([^|\]]+)")


# ---------- reading block reasons ----------

def reason_category(reason):
    for name, pattern in CATEGORIES:
        if re.search(pattern, reason, re.IGNORECASE):
            return name
    return "other"


def sockmaster(reason):
    """Name of the person behind a sockpuppet, if the block reason says it."""
    m = re.search(r"Sockpuppet investigations/([^\]|]+)", reason)
    if m:
        return m.group(1).strip()
    m = re.search(r"checkuserblock-account\}\}:?\s*(.+)$", reason)
    if m and "[" not in m.group(1) and not m.group(1).startswith("Abusing"):
        return m.group(1).strip()
    return None


def current_blocks(blocks):
    """One row per account that is still blocked at the end of the window (unblocks removed)."""
    last = blocks.sort_values("dt").groupby("account").last()
    last = last[last["action"].isin(["block", "reblock"])].copy()
    last["category"] = last["reason"].map(reason_category)
    last["sockmaster"] = last["reason"].map(sockmaster)
    return last[["dt", "category", "sockmaster", "duration", "reason"]]


# ---------- reverts ----------

def reverted_counts(edits):
    """How many times each account's edits were reverted, read from other edits' comments."""
    c = edits.loc[edits["comment"].str.contains(REVERT), "comment"]
    users = c.str.extract(REVERTED_USER, expand=False).dropna().str.replace("_", " ")
    return users.value_counts().rename("n_reverted")


# ---------- puts it together ----------

def build_labels(edits, blocks, bot_group=None, later_blocks=None, sock_categories=None):
    """One row per account that edited. Optional inputs come from the fetch_ functions below."""
    lab = edits.groupby("user").agg(n_edits=("event_id", "size"), flagged_edits=("bot", "sum"))
    lab["is_bot"] = lab["flagged_edits"] > 0
    if bot_group is not None:
        lab["is_bot"] |= lab.index.isin(bot_group)

    blk = current_blocks(blocks)
    if later_blocks is not None:            # blocks after the window, from fetch_block_status
        extra = later_blocks[~later_blocks.index.isin(blk.index)].copy()
        extra["category"] = extra["reason"].map(reason_category)
        extra["sockmaster"] = extra["reason"].map(sockmaster)
        blk = pd.concat([blk, extra[["category", "sockmaster", "reason"]]])
    lab = lab.join(blk[["category", "sockmaster", "reason"]].rename(columns={"category": "block_category",
                                                                              "reason": "block_reason"}))
    if sock_categories is not None:         # categories are more reliable than block reasons
        lab["sockmaster"] = pd.Series(sock_categories).reindex(lab.index).fillna(lab["sockmaster"])

    lab["n_reverted"] = reverted_counts(edits).reindex(lab.index).fillna(0).astype(int)
    lab["blocked"] = lab["block_category"].notna()
    lab["label"] = "normal"
    lab.loc[lab["blocked"] & ~lab["block_category"].isin(NOT_HARMFUL), "label"] = "harmful"
    lab.loc[lab["is_bot"], "label"] = "bot"
    print(lab["label"].value_counts().to_string())
    return lab


def save_labels(lab):
    lab.to_csv(PROCESSED / "labels.csv")


def read_labels():
    return pd.read_csv(PROCESSED / "labels.csv", index_col=0)


# ---------- wikipedia API (run once, results saved) ----------

def _session():
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def _query(session, params):
    """Run an API query, following 'continue' until all results are in."""
    params = {"action": "query", "format": "json", "formatversion": 2, **params}
    while True:
        data = session.get(API_URL, params=params, timeout=30).json()
        yield data
        if "continue" not in data:
            return
        params.update(data["continue"])


def _batches(items, n=50):
    items = list(items)
    for i in range(0, len(items), n):
        yield items[i:i + n]


def fetch_bot_group():
    """All accounts in Wikipedia's 'bot' group (approved bots)."""
    s = _session()
    bots = [u["name"] for d in _query(s, {"list": "allusers", "augroup": "bot", "aulimit": "max"})
            for u in d["query"]["allusers"]]
    pd.Series(bots, name="user").to_csv(PROCESSED / "bot_group.csv", index=False)
    print(f"{len(bots):,} accounts in the bot group")
    return set(bots)


def fetch_block_status(accounts):
    """Current block status of each account. Catches blocks made after the collection window.
    About 1 request per 50 accounts, so 80,000 accounts take roughly 10-15 minutes."""
    s = _session()
    rows = []
    for i, batch in enumerate(_batches(accounts)):
        for d in _query(s, {"list": "users", "ususers": "|".join(batch), "usprop": "blockinfo"}):
            for u in d["query"]["users"]:
                if "blockid" in u:
                    rows.append({"account": u["name"], "reason": u.get("blockreason", ""),
                                 "expiry": u.get("blockexpiry"), "blocked_at": u.get("blockedtimestamp")})
        if i % 100 == 0:
            print(f"{i * 50:,} accounts checked, {len(rows):,} blocked", end="\r")
        time.sleep(0.1)
    df = pd.DataFrame(rows, columns=["account", "reason", "expiry", "blocked_at"]).set_index("account")
    df.to_csv(PROCESSED / "block_status.csv")
    print(f"\n{len(df):,} of {len(accounts):,} accounts are blocked now")
    return df


def parse_sock_categories(data):
    """account -> sockmaster, from one API response of prop=categories on User: pages."""
    out = {}
    for page in data.get("query", {}).get("pages", []):
        for c in page.get("categories", []):
            m = re.match(r"Category:(?:Suspected )?Wikipedia sockpuppets of (.+)", c["title"])
            if m:
                out[page["title"].removeprefix("User:")] = m.group(1)
    return out


def fetch_sock_categories(accounts):
    """Sockmaster of each account, from the 'Wikipedia sockpuppets of X' category on its user page."""
    s = _session()
    out = {}
    for batch in _batches(accounts):
        titles = "|".join("User:" + a for a in batch)
        for d in _query(s, {"prop": "categories", "titles": titles, "cllimit": "max"}):
            out.update(parse_sock_categories(d))
        time.sleep(0.1)
    pd.Series(out, name="sockmaster").rename_axis("account").to_csv(PROCESSED / "sock_categories.csv")
    print(f"{len(out):,} accounts linked to {len(set(out.values())):,} sockmasters")
    return out