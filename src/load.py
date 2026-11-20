"""reads the collected Wikipedia events and cleans them.

    from src.load import load_edits, load_blocks
    edits = load_edits()               all days in data/raw
    blocks = load_blocks()             who got blocked, when and why
    edits = load_edits(sample=True)    the small sample in data/sample
"""
import re
import shutil
from functools import lru_cache

import pandas as pd

from .config import RAW, SAMPLE

IP = re.compile(r"^(\d{1,3}(\.\d{1,3}){3}|[0-9A-Fa-f]{0,4}(:[0-9A-Fa-f]{0,4}){2,7})$")
TEMP = re.compile(r"^~\d{4}-")       # temporary accounts like "~2026-59846-92"


@lru_cache(maxsize=2)
def read_events(folder):
    """reads all events from every daily file in a folder, removes duplicates. read once, then cached."""
    files = sorted(folder.glob("enwiki_rc_*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"No data files in {folder}")
    df = pd.concat([pd.read_json(f, lines=True, dtype=False) for f in files], ignore_index=True)
    for c in ("rev_old", "rev_new", "log_type", "log_action", "log_params"):
        if c not in df:                      
            df[c] = None
    n = len(df)
    df = df.drop_duplicates("event_id")
    df["dt"] = pd.to_datetime(df["dt"], utc=True, format="ISO8601")
    print(f"Read {len(files)} files: {len(df):,} events ({n - len(df):,} duplicates removed)")
    return df


def load_edits(sample=False):
    """one row per edit or page creation. bots are kept."""
    df = read_events(SAMPLE if sample else RAW)
    df = df[df["type"].isin(["edit", "new"]) & df["user"].notna()].copy()
    n = len(df)
    df = df[~df["user"].str.match(IP)]                     # IP addresses: not a stable identity
    df["bot"] = df["bot"].eq(True)                           # wikis bot flag
    df["minor"] = df["minor"].eq(True)
    df["is_temp"] = df["user"].str.match(TEMP)               # temporary account
    df["namespace"] = df["namespace"].astype(int)
    for c in ("len_old", "len_new", "rev_old", "rev_new"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["delta"] = df["len_new"].fillna(0) - df["len_old"].fillna(0)   # new page: len_old is empty
    df["comment"] = df["comment"].fillna("")
    cols = ["event_id", "dt", "type", "namespace", "title", "user", "bot", "is_temp", "minor",
            "len_old", "len_new", "delta", "rev_old", "rev_new", "comment"]
    df = df[cols].sort_values("dt").reset_index(drop=True)
    print(f"Edits: {len(df):,} by {df['user'].nunique():,} accounts "
          f"({n - len(df):,} IP edits removed, {df['bot'].mean():.0%} by bots)")
    return df


def load_blocks(sample=False):
    """one row per block, unblock or reblock."""
    df = read_events(SAMPLE if sample else RAW)
    b = df[df["log_type"] == "block"].copy()
    b["account"] = b["title"].str.removeprefix("User:")
    b["duration"] = b["log_params"].map(lambda p: p.get("duration") if isinstance(p, dict) else None)
    b = b.rename(columns={"user": "admin", "comment": "reason", "log_action": "action"})
    b["reason"] = b["reason"].fillna("")
    b = b[["dt", "account", "action", "duration", "reason", "admin"]].sort_values("dt").reset_index(drop=True)
    print(f"Blocks: {len(b):,} events, {b['account'].nunique():,} accounts")
    return b


def make_sample(day):
    """copy one day's file into data/sample (e.g. make_sample("2026-11-12"))."""
    src = RAW / f"enwiki_rc_{day}.jsonl.gz"
    shutil.copy(src, SAMPLE / src.name)
    print(f"Copied {src.name} to data/sample ({src.stat().st_size / 1e6:.0f} MB)")
