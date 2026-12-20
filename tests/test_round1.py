import json

import numpy as np
import pytest

from bp06.analyze_round1 import auroc, recall_at_false
from bp06.config import ROUND1_RECORDS_DIR
from bp06.prompts import all_questions, clef_record, jev_payload, openai_payload


def rec(order=None, last=False):
    r = {"id": "x", "state": "s", "instructions": "t?", "criteria": {"a": "A", "b": "B"}, "target_last": last,
         "extra_questions": {"refund": {"type": "noul", "instructions": "r?"},
                             "length": {"type": "score", "instructions": "l?", "criteria": ["Short (x)", "Long (y)"]}}}
    if order:
        r["question_order"] = order
    return r


def test_question_order_is_respected_by_every_format():
    order = ["length", "target", "refund"]
    r = rec(order)
    assert list(all_questions(r)) == order
    assert list(jev_payload(r, "m")["questions"]) == order
    assert list(clef_record(r)["questions"]) == order
    assert [q["name"] for q in openai_payload(r, "m")["questions"]] == order


def test_default_orders_unchanged():
    assert list(all_questions(rec())) == ["target", "refund", "length"]
    assert list(all_questions(rec(last=True))) == ["refund", "length", "target"]


def test_question_order_must_match():
    with pytest.raises(ValueError):
        all_questions(rec(["target", "refund"]))


def test_recall_at_false_never_splits_ties():
    neg = np.array([0.1] * 90 + [0.9] * 10)
    pos = np.array([0.9] * 50 + [0.95] * 50)
    s = np.concatenate([neg, pos])
    lab = np.r_[np.zeros(100, bool), np.ones(100, bool)]
    rec5, fa5 = recall_at_false(s, lab, 0.05)
    assert fa5 <= 0.05 and rec5 == pytest.approx(0.5)
    rec10, fa10 = recall_at_false(s, lab, 0.10)
    assert fa10 == pytest.approx(0.10) and rec10 == pytest.approx(1.0)


def test_auroc_matches_definition():
    s, lab = np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1], bool)
    assert auroc(s, lab) == pytest.approx(0.75)


def load(task, cond):
    p = ROUND1_RECORDS_DIR / task / f"{cond}.jsonl"
    if not p.exists():
        pytest.skip("records_round1 not built")
    return [json.loads(x) for x in open(p)]


def test_permutation_records():
    for t in ("product", "issue"):
        p1, p2 = load("cfpb", f"e1_{t}_b8perm1"), load("cfpb", f"e1_{t}_b8perm2")
        b8 = load("cfpb", f"e1_{t}_b8")
        assert [r["id"] for r in p1] == [r["id"] for r in b8]
        for a, b in zip(p1, b8):
            assert sorted(a["question_order"]) == sorted(["target", *b["extra_questions"]])
            assert a["criteria"] == b["criteria"] and a["extra_questions"] == b["extra_questions"]
        assert np.mean([a["question_order"] != b["question_order"] for a, b in zip(p1, p2)]) > 0.9


def test_holdout_records():
    from bp06.config_round1 import HOLDOUTS
    from bp06.records import slug
    for h, held in HOLDOUTS.items():
        for c in ("none", "other", "noinfo"):
            rs = load("cfpb", f"e4{h}_{c}")
            assert not {slug(p) for p in held} & set(rs[0]["options"])
            for r in rs:
                assert r["meta"]["oot"] == (r["meta"]["product"] in held)
                assert (r["gold"] in r["options"]) == (not r["meta"]["oot"] or c != "none")
            assert len({r["id"] for r in rs}) == len(rs)


def test_swap_records():
    from bp06.config_round1 import SWAP_PAIRS
    from bp06.records import slug
    ref = {r["id"]: r for r in load("cfpb", "e3r_def")}
    for key, (pa, pb) in SWAP_PAIRS.items():
        rs = load("cfpb", f"e3r_swap_{key}")
        a, b = slug(pa), slug(pb)
        c, d = rs[0]["criteria"], ref[rs[0]["id"]]["criteria"]
        assert c[a].startswith(pa + ":") and c[b].startswith(pb + ":")
        assert c[a].split(": ", 1)[1] == d[b].split(": ", 1)[1] and c[b].split(": ", 1)[1] == d[a].split(": ", 1)[1]
        assert {k: v for k, v in c.items() if k not in (a, b)} == {k: v for k, v in d.items() if k not in (a, b)}
        assert all(r["id"] in ref and r["meta"]["product"] in (pa, pb) for r in rs)


def test_form_records():
    flat, pr, iss = load("cfpb", "e5_flat"), load("cfpb", "e5_product"), load("cfpb", "e5_issue_gp")
    sub = load("cfpb", "e5_sub_gi")
    assert [r["id"] for r in flat] == [r["id"] for r in pr] == [r["id"] for r in iss]
    assert {r["id"] for r in sub} <= {r["id"] for r in flat}
    for f, p, i in zip(flat, pr, iss):
        m = f["meta"]["leaf_meta"][f["gold"]]
        assert m[0] == p["gold"] and m[1] == i["gold"]
    assert len(flat[0]["options"]) == 150


def test_clinc_records():
    none, other = load("clinc", "c4_none"), load("clinc", "c4_other")
    assert len(none[0]["options"]) == 150 and len(other[0]["options"]) == 151
    assert sum(r["meta"]["oot"] for r in none) == 500
    dom, intent = load("clinc", "c2_domain"), load("clinc", "c2_intent_gd")
    assert len(dom) == len(intent) == 1000 and all(r["gold"] in r["options"] for r in dom + intent)
