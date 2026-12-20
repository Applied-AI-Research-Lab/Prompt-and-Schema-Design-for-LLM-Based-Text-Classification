from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict

from .config import HELDOUT_PRODUCTS, RECORDS_DIR, ROUND1_RECORDS_DIR, ROUND1_TASKS_DIR, SEED, TASKS_DIR
from .config_round1 import (DRIFT_E1, E5_LEAVES, HOLDOUTS, N_E4_INTAX, N_E4_OOT, N_E5, N_SWAP_PER_PRODUCT, SWAP_PAIRS)
from .records import ABSTAIN, PRODUCT_DEF, product_criteria, q_choice, record, slug
from .utils import get_logger, read_jsonl, write_jsonl

log = get_logger("records_round1")
PRODUCT_Q = "Which financial product is this consumer complaint about?"
ISSUE_Q = "What is the main issue of this complaint?"
CLINC_ABSTAIN = {"c4_other": ("other", "Other: none of the listed requests."),
                 "c4_noinfo": ("not_enough_info", "Not enough information to decide.")}


def human(s: str) -> str:
    return s.replace("_", " ").capitalize()


def e1_items(test: list[dict]) -> list[dict]:
    ids = [r["id"] for r in read_jsonl(RECORDS_DIR / "cfpb" / "e1_product_b1.jsonl")]
    by = {r["id"]: r for r in test}
    return [by[i] for i in ids]


def cfpb(out: dict):
    d = TASKS_DIR / "cfpb"
    test, train = read_jsonl(d / "test.jsonl"), read_jsonl(d / "train.jsonl")
    tax = json.loads((d / "taxonomy.json").read_text())
    extra = read_jsonl(ROUND1_TASKS_DIR / "cfpb" / "oot_extra.jsonl")
    products = sorted(p for p in tax if p in PRODUCT_DEF)
    items = e1_items(test)

    for c in DRIFT_E1:
        shutil.copyfile(RECORDS_DIR / "cfpb" / f"{c}.jsonl", ROUND1_RECORDS_DIR / "cfpb" / f"{c}.jsonl")

    for t in ("product", "issue"):
        base = read_jsonl(RECORDS_DIR / "cfpb" / f"e1_{t}_b8.jsonl")
        for k in (1, 2):
            recs = []
            for r in base:
                order = ["target"] + list(r["extra_questions"])
                random.Random(f"{SEED}-perm{k}-{t}-{r['id']}").shuffle(order)
                recs.append({**r, "condition": f"e1_{t}_b8perm{k}", "target_last": False, "question_order": order})
            out[f"e1_{t}_b8perm{k}"] = recs

    for h, held in HOLDOUTS.items():
        intax_pool = [it for it in items if it["product"] not in held]
        intax = sorted(random.Random(f"{SEED}-{h}-intax").sample(intax_pool, N_E4_INTAX), key=lambda r: r["id"])
        oot = sorted([it for it in test if it["product"] in held] + [it for it in extra if it["split"] == f"oot_extra_{h}"],
                     key=lambda r: r["id"])
        assert len(oot) <= N_E4_OOT
        crit = product_criteria([p for p in products if p not in held], "def")
        for c in ("none", "other", "noinfo"):
            cond, key = f"e4{h}_{c}", f"e4_{c}"
            cr = dict(crit)
            if key in ABSTAIN:
                cr[ABSTAIN[key][0]] = ABSTAIN[key][1]
            recs = []
            for it in intax + oot:
                is_oot = it["product"] in held
                gold = (ABSTAIN[key][0] if key in ABSTAIN else "__out_of_taxonomy__") if is_oot else slug(it["product"])
                recs.append(record(it, cond, PRODUCT_Q, cr, gold, meta={"oot": is_oot, "holdout": h}))
            out[cond] = recs

    prod_def = product_criteria(products, "def")
    swap_items = []
    for p in sorted({p for pair in SWAP_PAIRS.values() for p in pair}):
        pool = [it for it in test if it["product"] == p]
        k = min(N_SWAP_PER_PRODUCT, len(pool))
        swap_items += sorted(random.Random(f"{SEED}-swap-{p}").sample(pool, k), key=lambda r: r["id"])
    swap_items.sort(key=lambda r: r["id"])
    out["e3r_def"] = [record(it, "e3r_def", PRODUCT_Q, prod_def, slug(it["product"])) for it in swap_items]
    for key, (pa, pb) in SWAP_PAIRS.items():
        sw = dict(prod_def)
        a, b = slug(pa), slug(pb)
        sw[a], sw[b] = prod_def[b].replace(pb, pa, 1), prod_def[a].replace(pa, pb, 1)
        cond = f"e3r_swap_{key}"
        out[cond] = [record(it, cond, PRODUCT_Q, sw, slug(it["product"]), meta={"pair": key})
                     for it in swap_items if it["product"] in (pa, pb)]

    leaves = [(p, i, s) for p in products for i in sorted(tax[p]) for s in (tax[p][i] or [""])]
    freq = Counter((r["product"], r["issue"], r["sub_issue"] if tax[r["product"]].get(r["issue"]) else "")
                   for r in train if r["product"] in tax and r["issue"] in tax[r["product"]])
    top = sorted(leaves, key=lambda l: (-freq.get(l, 0), l))[:E5_LEAVES]
    leaf_id = {l: f"leaf_{k:03d}" for k, l in enumerate(top)}
    leaf_crit = {leaf_id[l]: f"Product: {l[0]}. Issue: {l[1]}." + (f" Sub-issue: {l[2]}." if l[2] else "") for l in top}
    leaf_meta = {leaf_id[l]: [slug(l[0]), slug(l[1]), slug(l[2]) if l[2] else ""] for l in top}

    def leaf_of(it):
        return (it["product"], it["issue"], it["sub_issue"] if tax[it["product"]].get(it["issue"]) else "")

    pool = [it for it in items if leaf_of(it) in leaf_id]
    e5 = sorted(random.Random(f"{SEED}-e5").sample(pool, min(N_E5, len(pool))), key=lambda r: r["id"])
    out["e5_product"] = [record(it, "e5_product", PRODUCT_Q, prod_def, slug(it["product"])) for it in e5]
    out["e5_issue_gp"], out["e5_sub_gi"], out["e5_flat"] = [], [], []
    for it in e5:
        p, i, s = leaf_of(it)
        out["e5_issue_gp"].append(record(it, "e5_issue_gp", f"The complaint is about the product '{p}'. {ISSUE_Q}",
                                         {slug(x): x for x in sorted(tax[p])}, slug(i)))
        if len(tax[p][i]) >= 2:
            out["e5_sub_gi"].append(record(it, "e5_sub_gi",
                                           f"The complaint is about the issue '{i}'. Which sub-issue applies?",
                                           {slug(x): x for x in tax[p][i]}, slug(s)))
        out["e5_flat"].append(record(it, "e5_flat", "Which product, issue and sub-issue best describe this complaint?",
                                     leaf_crit, leaf_id[(p, i, s)], meta={"leaf_meta": leaf_meta}))
    log.info("E5: %d leaves of %d (training coverage %.3f); %d complaints, %d with a sub-issue step", len(top),
             len(leaves), sum(freq.get(l, 0) for l in top) / max(sum(freq.values()), 1), len(e5), len(out["e5_sub_gi"]))
    log.info("E4 holdouts: %s", {h: Counter(r["meta"]["oot"] for r in out[f"e4{h}_none"]) for h in HOLDOUTS})


def clinc(out: dict):
    d = ROUND1_TASKS_DIR / "clinc"
    ins, oos = read_jsonl(d / "inscope.jsonl"), read_jsonl(d / "oos.jsonl")
    domains = json.loads((d / "domains.json").read_text())
    dom_crit = {dm: human(dm) for dm in sorted(domains)}
    intents = sorted(i for ints in domains.values() for i in ints)
    int_crit = {i: human(i) for i in intents}

    def rec(it, cond, instr, crit, gold, meta=None):
        return {"id": it["id"], "task": "clinc", "condition": cond, "qtype": "choice", "text": it["text"],
                "state": f"User request to a virtual assistant: {it['text']}", "gold": gold, "instructions": instr,
                "options": list(crit), "criteria": crit, "extra_questions": {}, "target_last": False,
                "meta": {"domain": it["domain"], "intent": it["intent"], **(meta or {})}}

    out["c2_domain"] = [rec(it, "c2_domain", "Which area is this user request about?", dom_crit, it["domain"]) for it in ins]
    out["c2_intent_gd"] = [rec(it, "c2_intent_gd", f"The request is about the area '{human(it['domain'])}'. "
                               "Which request is the user making?", {i: human(i) for i in domains[it["domain"]]}, it["intent"])
                           for it in ins]
    for cond in ("c4_none", "c4_other", "c4_noinfo"):
        crit = dict(int_crit)
        if cond in CLINC_ABSTAIN:
            crit[CLINC_ABSTAIN[cond][0]] = CLINC_ABSTAIN[cond][1]
        recs = []
        for it in ins + oos:
            is_oos = it["intent"] == "oos"
            gold = (CLINC_ABSTAIN[cond][0] if cond in CLINC_ABSTAIN else "__out_of_scope__") if is_oos else it["intent"]
            recs.append(rec(it, cond, "Which request is the user making to the assistant?", crit, gold, meta={"oot": is_oos}))
        out[cond] = recs


def main():
    for t in ("cfpb", "clinc"):
        (ROUND1_RECORDS_DIR / t).mkdir(parents=True, exist_ok=True)
    out = {"cfpb": {}, "clinc": {}}
    cfpb(out["cfpb"])
    clinc(out["clinc"])
    for t, conds in out.items():
        for cond, recs in conds.items():
            write_jsonl(ROUND1_RECORDS_DIR / t / f"{cond}.jsonl", recs)
    log.info("records: %s", {t: {c: len(v) for c, v in conds.items()} for t, conds in out.items()})
    assert not set(HELDOUT_PRODUCTS) & {p for v in HOLDOUTS.values() for p in v}


if __name__ == "__main__":
    main()
