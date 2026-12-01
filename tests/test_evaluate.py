import numpy as np
import pandas as pd
import pytest

from src import evaluate


@pytest.fixture
def lab():
    return pd.DataFrame({
        "label": ["bot", "harmful", "harmful", "harmful", "normal", "normal", "normal", "normal"],
        "sockmaster": [None, "Master", "Master", None, None, None, None, None],
        "n_edits": [100, 5, 6, 7, 10, 11, 12, 13],
    }, index=["Bot1", "Sock1", "Sock2", "Vandal", "A", "B", "C", "D"])


def test_roc_auc():
    y = [1, 1, 0, 0]
    assert evaluate.roc_auc(y, [4, 3, 2, 1]) == 1.0          # perfect
    assert evaluate.roc_auc(y, [1, 2, 3, 4]) == 0.0          # exactly wrong
    assert evaluate.roc_auc(y, [1, 1, 1, 1]) == 0.5          # all tied = guessing


def test_average_precision_and_precision_at_k():
    y = [1, 0, 1, 0]
    s = [4, 3, 2, 1]                                          # hits at rank 1 and 3
    assert evaluate.average_precision(y, s) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert evaluate.precision_at_k(y, s, 2) == 0.5


def test_score_report_counts_unscored_as_least_suspicious(lab):
    # scores only the harmful accounts and one normal account
    s = pd.Series({"Sock1": 0.9, "Sock2": 0.8, "Vandal": 0.7, "A": 0.1})
    rep = evaluate.score_report({"m": s}, lab, ks=(3,))
    row = rep.loc[("m", "harmful")]
    assert row["coverage"] == 4
    assert row["positives"] == 3
    assert row["roc_auc"] == 1.0
    assert row["precision@3"] == 1.0


def test_group_report(lab):
    groups = [{"Sock1", "Sock2", "A"}, {"B", "C"}, {"D"}]     # {"D"} is too small, ignored
    rep = evaluate.group_report({"m": groups}, lab).loc["m"]
    assert rep["groups"] == 2
    assert rep["accounts"] == 5
    assert rep["harmful_share"] == pytest.approx(2 / 5, abs=1e-3)          # report is rounded
    assert rep["harmful_lift"] == pytest.approx((2 / 5) / (3 / 8), abs=1e-3)
    assert rep["sock_pairs"] == 1
    assert rep["sock_together"] == 1.0
    assert rep["random_together"] == pytest.approx((3 + 1) / 10, abs=1e-3)   # 4 of 10 pairs share a group


def test_top_unlabelled(lab):
    s = pd.Series({"Sock1": 0.9, "B": 0.8, "A": 0.5, "Bot1": 0.95})
    top = evaluate.top_unlabelled(s, lab, k=2)
    assert list(top.index) == ["B", "A"]
    assert top["edits_url"].iloc[0].endswith("Special:Contributions/B")


def test_rank_average():
    a = pd.Series({"x": 1.0, "y": 2.0})
    b = pd.Series({"x": 10.0, "y": 5.0})
    comb = evaluate.rank_average({"a": a, "b": b})
    assert comb["x"] == comb["y"]                               # opposite rankings cancel out


def test_save_and_read(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "PROCESSED", tmp_path)
    s = pd.Series({"A": 0.5, "B Name": 0.9})
    evaluate.save_scores("m", s)
    assert evaluate.read_scores("m").to_dict() == s.to_dict()

    groups = [{"A", "B Name"}, {"C"}]
    evaluate.save_groups("m", groups)
    assert sorted(map(sorted, evaluate.read_groups("m"))) == sorted(map(sorted, groups))


def test_ties_do_not_favour_any_order():
    y = [1, 0, 0, 0]
    s = [1, 1, 1, 1]                                            # everything tied
    assert evaluate.precision_at_k(y, s, 2) == pytest.approx(0.5 / 2)
    assert evaluate.average_precision(y, s) == pytest.approx(0.25)
    assert evaluate.roc_auc(y, s) == 0.5
