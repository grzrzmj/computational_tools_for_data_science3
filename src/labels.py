import re
import pandas as pd

CATEGORIES = [                       
    ("sock",     r"sock|multiple accounts|checkuser"),
    ("spam",     r"spam|advertis|promot"),
    ("vandal",   r"vandal|disrupt"),
    ("username", r"username"),
]


def reason_category(reason):
    for name, pattern in CATEGORIES:
        if re.search(pattern, reason, re.IGNORECASE):
            return name
    return "other"


def sockmaster(reason):
    """Name of the person behind a sockpuppet, if the block reason gives it."""
    m = re.search(r"Sockpuppet investigations/([^\]|]+)", reason)
    if m:
        return m.group(1).strip()
    m = re.search(r"checkuserblock-account\}\}:?\s*(.+)$", reason)
    if m and "[" not in m.group(1) and not m.group(1).startswith("Abusing"):
        return m.group(1).strip()
    return None


def block_labels(df):
    """One row per blocked account (its latest block)."""
    b = df[(df.log_type == "block") & df.log_action.isin(["block", "reblock"])].copy()
    b["account"] = b["title"].str.removeprefix("User:")
    b["reason"] = b["comment"].fillna("")
    b["category"] = b["reason"].map(reason_category)
    b["sockmaster"] = b["reason"].map(sockmaster)
    b["duration"] = b["log_params"].map(lambda p: p.get("duration") if isinstance(p, dict) else None)
    return (b.sort_values("dt").groupby("account").last()
             [["dt", "category", "sockmaster", "duration", "reason"]])