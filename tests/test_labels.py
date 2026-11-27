import pandas as pd

from src import labels


def test_reason_category():
    assert labels.reason_category("{{checkuserblock-account}}: Abusing [[WP:SOCK|multiple accounts]]") == "sock"
    assert labels.reason_category("[[WP:DISRUPTONLY|Vandalism-only account]]") == "vandal"
    assert labels.reason_category("{{uw-spamublock}}") == "spam"
    assert labels.reason_category("[[WP:Edit warring|Edit warring]]") == "disruptive"
    assert labels.reason_category("{{uw-ublock}}") == "username"
    assert labels.reason_category("[[WP:Blocking policy#Evasion of blocks|Block evasion]]") == "sock"
    assert labels.reason_category("Repeatedly triggering the [[WP:Edit filter|Edit filter]]") == "disruptive"
    assert labels.reason_category("Running a [[WP:BOT|bot script]] without [[WP:BRFA|approval]]") == "unapproved_bot"
    assert labels.reason_category("self-requested [[Special:Diff/1360527834]]") == "self"
    assert labels.reason_category("something else") == "other"


def test_sockmaster():
    assert labels.sockmaster("{{checkuserblock-account}} Goosoft") == "Goosoft"
    assert labels.sockmaster("Abusing multiple accounts: see [[Wikipedia:Sockpuppet investigations/Foo Bar]]") == "Foo Bar"
    assert labels.sockmaster("{{checkuserblock-account}}: Abusing [[WP:SOCK|multiple accounts]]") is None


def test_parse_sock_categories():
    data = {"query": {"pages": [
        {"title": "User:Sock1", "categories": [{"title": "Category:Wikipedia sockpuppets of Goosoft"}]},
        {"title": "User:Normal", "categories": [{"title": "Category:Wikipedians in Denmark"}]},
        {"title": "User:Nopage", "missing": True},
    ]}}
    assert labels.parse_sock_categories(data) == {"Sock1": "Goosoft"}


def edit(user, comment="", bot=False):
    return {"event_id": f"{user}-{comment}", "user": user, "bot": bot, "comment": comment}


def test_build_labels():
    edits = pd.DataFrame([
        edit("Alice"), edit("Alice", "fix typo"),
        edit("FixBot", bot=True),
        edit("Vandal1"), edit("Vandal1", "x"),
        edit("Sock1"),
        edit("BadName"),
        edit("Unblocked"),
        edit("Patroller", "Reverting possible vandalism by [[Special:Contribs/Vandal1|Vandal1]] to version by Alice"),
        edit("Patroller", "Undid revision [[Special:Diff/12|12]] by [[Special:Contributions/Vandal1|Vandal1]] ([[User talk:Vandal1|talk]])"),
    ])
    t = pd.Timestamp("2026-11-12", tz="UTC")
    blocks = pd.DataFrame([
        {"dt": t, "account": "Vandal1", "action": "block", "duration": "infinity", "reason": "Vandalism-only account"},
        {"dt": t, "account": "Sock1", "action": "block", "duration": "infinity", "reason": "{{checkuserblock-account}} Goosoft"},
        {"dt": t, "account": "BadName", "action": "block", "duration": "infinity", "reason": "{{uw-ublock}}"},
        {"dt": t, "account": "Unblocked", "action": "block", "duration": "31 hours", "reason": "vandalism"},
        {"dt": t + pd.Timedelta(hours=1), "account": "Unblocked", "action": "unblock", "duration": None, "reason": "mistake"},
    ])
    later = pd.DataFrame({"reason": ["Spam-only account"]}, index=pd.Index(["Alice"], name="account"))

    lab = labels.build_labels(edits, blocks, later_blocks=later)

    assert lab.loc["FixBot", "label"] == "bot"
    assert lab.loc["Vandal1", "label"] == "harmful"
    assert lab.loc["Sock1", "sockmaster"] == "Goosoft"
    assert lab.loc["BadName", "label"] == "normal"        # blocked only for the name
    assert lab.loc["Unblocked", "label"] == "normal"      # block was lifted
    assert lab.loc["Alice", "label"] == "harmful"         # blocked after the window
    assert lab.loc["Vandal1", "n_reverted"] == 2
    assert lab.loc["Patroller", "label"] == "normal"