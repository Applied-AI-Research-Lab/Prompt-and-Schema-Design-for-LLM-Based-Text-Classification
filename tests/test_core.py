import math

import numpy as np
import pytest

from bp06 import metrics as M
from bp06 import stats as S
from bp06.prompts import verbalized_probs
from bp06.readout import score_options
from bp06.runners.api import parse_response


CIDS = {c: i for i, c in enumerate("0123456789]")}


def make_backend(target: dict[str, float]):
    inv = {v: k for k, v in CIDS.items()}

    def fn(batch):
        out = []
        for ids in batch:
            s = "".join(inv[i] for i in ids[1:])
            mass = {}
            for lab, p in target.items():
                full = lab + "]"
                if full.startswith(s) and len(full) > len(s):
                    ch = full[len(s)]
                    mass[ch] = mass.get(ch, 0.0) + p
            tot = sum(mass.values())
            out.append({CIDS[ch]: math.log(m / tot) for ch, m in mass.items()})
        return out

    return fn


@pytest.mark.parametrize("k", [3, 12, 77, 151])
def test_trie_recovers_distribution(k):
    rng = np.random.default_rng(k)
    w = rng.dirichlet(np.ones(k))
    target = {str(i + 1): float(w[i]) for i in range(k)}
    probs, diags = score_options([[999]], [k], make_backend(target), CIDS, prune=0.0)
    np.testing.assert_allclose(probs[0], w, atol=1e-9)
    assert abs(diags[0]["mass"] - 1.0) < 1e-9


def test_trie_pruning_keeps_mass():
    target = {"1": 0.9, "2": 0.0999999, "12": 1e-7}
    probs, _ = score_options([[999]], [12], make_backend(target), CIDS, prune=1e-5)
    assert probs[0][0] == pytest.approx(0.9 / 0.9999999, rel=1e-6)


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1] * 50)
    P = np.eye(2)[y]
    assert M.ece_equal_mass(P, y) == pytest.approx(0.0)
    Pw = np.tile([0.99, 0.01], (100, 1))
    assert M.ece_equal_mass(Pw, y) == pytest.approx(0.49, abs=1e-9)


def test_brier_nll_accuracy():
    y = np.array([0, 1])
    P = np.array([[0.8, 0.2], [0.4, 0.6]])
    assert M.accuracy(P, y) == 1.0
    assert M.brier(P, y) == pytest.approx(((0.2**2 + 0.2**2) + (0.4**2 + 0.4**2)) / 2)
    assert M.nll(P, y) == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)


def test_aurc_perfect_ranking():
    y = np.array([0, 0, 0, 1])
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]])
    cov, risk = M.risk_coverage(P, y)
    assert risk[-1] == 0.25 and risk[0] == 0.0
    assert M.coverage_at_risk(P, y, 0.0) == 0.75


def test_holm_and_mcnemar():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    a = np.array([1] * 20 + [0] * 0, bool); b = np.array([0] * 20, bool)
    assert S.mcnemar_exact(a, b) < 1e-4
    assert S.mcnemar_exact(a, a) == 1.0


def test_tost():
    assert S.tost_equivalent(-0.01, 0.015, 0.02)
    assert not S.tost_equivalent(-0.03, 0.01, 0.02)


def test_jev_parse_and_verbalized():
    rec = {"options": ["a", "b", "c"]}
    data = {"model": "jev-1.13.0", "answers": {"target": {"type": "choice", "choice": "b",
            "probabilities": {"a": 0.1, "b": 0.7, "c": 0.2}, "confidence": 0.6}}, "usage": {"input_tokens": 50}}
    probs, meta = parse_response(rec, data)
    assert max(probs, key=probs.get) == "b" and meta["model_returned"] == "jev-1.13.0"
    v = verbalized_probs("c", 70, rec["options"])
    assert v["c"] == pytest.approx(0.7) and sum(v.values()) == pytest.approx(1.0)
    u = verbalized_probs("zzz", 70, rec["options"])
    assert u["a"] == pytest.approx(1 / 3)


import json as _json

from bp06 import records as R
from bp06.analyze import e2_table
from bp06.config import ALL_CONDITIONS, MULTI_QUESTION, conditions_for
from bp06.prompts import all_questions
from bp06.utils import read_jsonl, write_jsonl

PRODUCTS = list(R.PRODUCT_DEF)


def make_items(n, products, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        p = products[i % len(products)]
        issue = f"{p[:8]} issue {rng.integers(0, 3)}"
        out.append({"id": f"cfpb-{i}", "product": p, "sub_product": "sp", "issue": issue,
                    "sub_issue": f"{issue} sub {rng.integers(0, 2)}", "text": f"complaint {i} about {p}"})
    return out


def test_all_questions_order():
    rec = {"qtype": "choice", "instructions": "q", "criteria": {"a": "A"}, "extra_questions": {"x": {"type": "noul", "instructions": "x?"}}}
    assert list(all_questions(rec)) == ["target", "x"]
    assert list(all_questions({**rec, "target_last": True})) == ["x", "target"]


def test_api_keeps_extra_answers():
    rec = {"options": ["a", "b"], "extra_questions": {"leaf": {}, "refund": {}}}
    data = {"answers": {"target": {"probabilities": {"a": 0.9, "b": 0.1}},
                        "leaf": {"probabilities": {"l1": 0.6, "l2": 0.4}}, "refund": {"noul": 0.3}}}
    probs, meta = parse_response(rec, data)
    assert probs["a"] == pytest.approx(0.9) and meta["extra"]["leaf"]["l1"] == 0.6 and meta["extra"]["refund"] == 0.3


def test_records_build_all_conditions(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "TASKS_DIR", tmp_path)
    monkeypatch.setattr(R, "records_path", lambda t, c: tmp_path / "rec" / f"{c}.jsonl")
    monkeypatch.setattr(R, "N_E1", 60)
    monkeypatch.setattr(R, "N_E2_PER_PRODUCT", 10)
    d = tmp_path / "cfpb"; d.mkdir()
    test = make_items(400, PRODUCTS)
    held = [it for it in make_items(40, ["Student loan", "Vehicle loan or lease"], 1)]
    for i, it in enumerate(held):
        it["id"] = f"cfpb-h{i}"
    write_jsonl(d / "test.jsonl", test); write_jsonl(d / "heldout.jsonl", held)
    tax = {}
    for it in test + held:
        tax.setdefault(it["product"], {}).setdefault(it["issue"], set()).add(it["sub_issue"])
    (d / "taxonomy.json").write_text(_json.dumps({p: {i: sorted(s) for i, s in v.items()} for p, v in tax.items()}))
    R.main()
    for c in ALL_CONDITIONS:
        recs = read_jsonl(tmp_path / "rec" / f"{c}.jsonl")
        assert recs, c
        for r in recs:
            assert r["gold"] in r["options"] or (c == "e4_none" and r["meta"]["oot"]), (c, r["gold"])
            assert len(r["options"]) <= 255
    b8 = read_jsonl(tmp_path / "rec" / "e1_product_b8.jsonl")[0]
    assert len(b8["extra_questions"]) == 7
    e4 = read_jsonl(tmp_path / "rec" / "e4_other.jsonl")
    assert any(r["meta"]["oot"] and r["gold"] == "other" for r in e4)
    assert "student_loan" not in e4[0]["options"]
    swap = read_jsonl(tmp_path / "rec" / "e3_swap.jsonl")
    assert all(r["meta"]["product"] in R.SWAP for r in swap)


def test_hierarchical_is_exact_conjunction():
    ids = ["a", "b", "c", "d"]
    mk = lambda P, y, opts, recs=None: {"ids": ids, "pos": {i: k for k, i in enumerate(ids)}, "P": np.array(P, float),
                                       "y": np.array(y), "opts": opts, "recs": recs or [{"meta": {}}] * 4,
                                       "preds": {i: {"input_tokens": 10} for i in ids}}
    iss = mk([[1, 0], [1, 0], [0, 1], [0, 1]], [0, 0, 0, 1], ["i1", "i2"])
    sub = mk([[1, 0], [0, 1], [1, 0], [1, 0]], [0, 0, 0, 0], ["s1", "s2"])
    leaf_meta = [{"meta": {"leaf_issue": {"l1": "i1", "l2": "i2"}}}] * 4
    flat = mk([[1, 0], [0, 1], [1, 0], [0, 1]], [0, 0, 0, 1], ["l1", "l2"], leaf_meta)
    row = e2_table({("m", "e2_issue"): iss, ("m", "e2_sub_gold"): sub, ("m", "e2_flat"): flat}, ["m"])[0]
    assert row["hierarchical_acc"] == pytest.approx(0.5)
    assert row["coherence_independent"] == pytest.approx(0.5)


@pytest.mark.skipif(__import__("bp06.config", fromlist=["ROUND1"]).ROUND1, reason="main-run condition sets")
def test_single_question_models_skip_bundles():
    assert not set(conditions_for("cfpb", "pplx")) & MULTI_QUESTION
    assert MULTI_QUESTION <= set(conditions_for("cfpb", "jev"))


def test_load_handles_item_specific_option_sets(tmp_path, monkeypatch):
    import json as _json
    from bp06 import analyze as A
    recs = [{"id": "a", "options": ["x", "y"], "gold": "y"}, {"id": "b", "options": ["p", "q", "r"], "gold": "r"}]
    preds = [{"id": "a", "probs": {"x": 0.2, "y": 0.8}, "error": None},
             {"id": "b", "probs": {"p": 0.1, "q": 0.2, "r": 0.7}, "error": None}]
    rp, pp = tmp_path / "rec.jsonl", tmp_path / "pred.jsonl"
    rp.write_text("".join(_json.dumps(r) + "\n" for r in recs)); pp.write_text("".join(_json.dumps(r) + "\n" for r in preds))
    monkeypatch.setattr(A, "records_path", lambda t, c: rp)
    monkeypatch.setattr(A, "results_dir", lambda run: tmp_path / "res")
    (tmp_path / "res" / "raw" / "m" / "cfpb").mkdir(parents=True)
    pp.rename(tmp_path / "res" / "raw" / "m" / "cfpb" / "c.jsonl")
    d = A.load("x", "m", "c")
    assert (d["y"] >= 0).all() and (d["P"].argmax(1) == d["y"]).all()
