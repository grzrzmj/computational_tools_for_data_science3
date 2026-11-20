import gzip
import json

from src import load


def event(**kw):
    """one event in the same format the collector writes."""
    e = dict(event_id="x", dt="2026-11-10T10:00:00Z", type="edit", namespace=0, title="Page",
             user="Alice", bot=False, minor=False, len_old=100, len_new=120, rev_old=1, rev_new=2,
             comment="fix", log_type=None, log_action=None, log_params=None)
    e.update(kw)
    return e


def write(folder, events):
    with gzip.open(folder / "enwiki_rc_2026-11-10.jsonl.gz", "wt") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")


def test_load(tmp_path, monkeypatch):
    write(tmp_path, [
        event(event_id="1"),
        event(event_id="1"),                                         # duplicate
        event(event_id="2", user="192.168.0.1"),                     # IP address
        event(event_id="3", user="2001:db8::1"),                     # IPv6 address
        event(event_id="4", user="~2026-12345-67"),                  # temporary account
        event(event_id="5", user="FixBot", bot=True),                # bot
        event(event_id="6", type="new", len_old=None, len_new=50),   # new page
        event(event_id="7", type="log", namespace=2, title="User:Vandal1", user="AdminA",
              comment="Vandalism-only account", log_type="block", log_action="block",
              log_params={"duration": "infinity", "flags": "nocreate"}),
    ])
    monkeypatch.setattr(load, "RAW", tmp_path)
    edits = load.load_edits()
    blocks = load.load_blocks()

    assert sorted(edits["event_id"]) == ["1", "4", "5", "6"]         # no duplicate, no IPs, no block
    assert edits.set_index("event_id").loc["4", "is_temp"]
    assert edits.set_index("event_id").loc["5", "bot"]
    assert edits.set_index("event_id").loc["6", "delta"] == 50
    assert edits.set_index("event_id").loc["1", "delta"] == 20

    assert len(blocks) == 1
    b = blocks.iloc[0]
    assert (b.account, b.duration, b.reason, b.admin) == ("Vandal1", "infinity", "Vandalism-only account", "AdminA")
