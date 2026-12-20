from __future__ import annotations

import json
import random
import re
from collections import Counter

from .config import HELDOUT_PRODUCTS, N_E1, N_E2_PER_PRODUCT, SEED, TASKS_DIR, records_path
from .utils import get_logger, read_jsonl, write_jsonl

log = get_logger("records")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


PRODUCT_DEF = {
    "Checking or savings account": ("deposit accounts at a bank or credit union, such as checking, savings, CDs",
                                    "account opening/closing, fees, deposits, overdrafts", "credit cards, loans"),
    "Credit card": ("credit cards issued by a bank, store or other lender",
                    "card fees, interest, billing disputes, rewards, card fraud", "prepaid cards, debit cards"),
    "Credit reporting or other personal consumer reports": (
        "credit reports, credit scores and other consumer reports kept by reporting companies",
        "incorrect information on a report, identity theft entries, investigations of disputes",
        "the original debt itself when the problem is with collection"),
    "Debt collection": ("attempts by collectors or creditors to collect a debt",
                        "collection calls, threats, debts not owed, validation notices",
                        "how the debt appears on a credit report"),
    "Debt or credit management": ("debt settlement, credit repair and debt management services",
                                  "fees and promises of debt relief or credit repair companies", "the underlying loans"),
    "Money transfer, virtual currency, or money service": (
        "sending or receiving money, payment apps, wire transfers, virtual currency, check cashing",
        "transfers not received, app account problems, crypto exchanges", "bank account fees"),
    "Mortgage": ("home loans, including servicing, modification and foreclosure",
                 "payments, escrow, loan modification, closing, foreclosure", "home equity lines are included"),
    "Payday loan, title loan, personal loan, or advance loan": (
        "payday loans, vehicle title loans, installment and personal loans, cash advances",
        "loan terms, charges, repayment problems", "mortgages, student loans, auto loans"),
    "Prepaid card": ("prepaid and gift cards, including government benefit cards",
                     "card fees, unauthorized transactions, problems using the card", "credit and debit cards"),
    "Student loan": ("federal and private student loans",
                     "repayment plans, forgiveness, servicer problems", "personal loans used for school costs"),
    "Vehicle loan or lease": ("auto loans and leases", "payments, repossession, lease-end charges",
                              "title loans (payday category)"),
}
SWAP = ("Credit card", "Checking or savings account")
ABSTAIN = {"e4_other": ("other", "Other: none of the listed products."),
           "e4_noinfo": ("not_enough_info", "Not enough information to decide.")}
LENGTH_LEVELS = ["Short (a few sentences)", "Medium (one or two paragraphs)", "Long (several paragraphs)"]


def product_criteria(products: list[str], style: str) -> dict[str, str]:
    out = {}
    for p in products:
        d, inc, exc = PRODUCT_DEF[p]
        if style == "label":
            out[slug(p)] = p
        elif style == "def":
            out[slug(p)] = f"{p}: {d}."
        else:
            out[slug(p)] = f"{p}: {d}. Includes {inc}. Excludes {exc}."
    return out


def q_choice(instr, criteria):
    return {"type": "choice", "instructions": instr, "criteria": criteria}


def record(item, cond, instr, criteria, gold, extras=None, target_last=False, meta=None):
    return {"id": item["id"], "task": "cfpb", "condition": cond, "qtype": "choice", "text": item["text"],
            "state": f"Consumer complaint narrative: {item['text']}", "gold": gold, "instructions": instr,
            "options": list(criteria), "criteria": criteria, "extra_questions": extras or {},
            "target_last": target_last, "meta": {"product": item["product"], "issue": item["issue"], **(meta or {})}}


def main():
    d = TASKS_DIR / "cfpb"
    test, heldout = read_jsonl(d / "test.jsonl"), read_jsonl(d / "heldout.jsonl")
    tax = json.loads((d / "taxonomy.json").read_text())
    products = sorted(p for p in tax if p in PRODUCT_DEF)
    all_issues = sorted({i for p in tax for i in tax[p]})
    issue_crit = {slug(i): i for i in all_issues}
    sub_products = Counter(it["sub_product"] for it in test if it["sub_product"])
    subp_crit = {slug(s): s for s, _ in sub_products.most_common(60)}
    rng = random.Random(SEED)
    e1_items = sorted(rng.sample(test, min(N_E1, len(test))), key=lambda r: r["id"])
    out = {}

    prod_def = product_criteria(products, "def")
    extras_common = {
        "sub_product": q_choice("Which specific sub-product is involved?", subp_crit),
        "refund": {"type": "noul", "instructions": "Is the consumer asking for money back (a refund, reimbursement or compensation)?"},
    }
    fillers = {
        "phone_call": {"type": "noul", "instructions": "Does the consumer mention a phone call?"},
        "dollar_amount": {"type": "noul", "instructions": "Does the consumer mention a specific dollar amount?"},
        "first_person": {"type": "noul", "instructions": "Is the complaint written in the first person?"},
        "length": {"type": "score", "instructions": "How long is the complaint?", "criteria": LENGTH_LEVELS},
    }
    targets = {
        "product": ("Which financial product is this consumer complaint about?", prod_def, lambda it: slug(it["product"])),
        "issue": ("What is the main issue the consumer is complaining about?", issue_crit, lambda it: slug(it["issue"])),
    }
    for t, (instr, crit, gold_fn) in targets.items():
        other_t = "issue" if t == "product" else "product"
        other = {other_t: q_choice(targets[other_t][0], targets[other_t][1])}
        b4 = {**other, **extras_common}
        b8 = {**b4, **fillers}
        for cond, extras, last in [(f"e1_{t}_b1", {}, False), (f"e1_{t}_b4", b4, False), (f"e1_{t}_b8", b8, False),
                                   (f"e1_{t}_b8last", b8, True), (f"e1_{t}_b1rep", {}, False)]:
            out[cond] = [record(it, cond, instr, crit, gold_fn(it), extras, last) for it in e1_items]
    for style in ("label", "def", "rules"):
        crit = product_criteria(products, style)
        out[f"e3_{style}"] = [record(it, f"e3_{style}", targets["product"][0], crit, slug(it["product"]))
                              for it in e1_items]
    swapped = dict(prod_def)
    a, b = slug(SWAP[0]), slug(SWAP[1])
    swapped[a], swapped[b] = (prod_def[b].replace(SWAP[1], SWAP[0], 1), prod_def[a].replace(SWAP[0], SWAP[1], 1))
    out["e3_swap"] = [record(it, "e3_swap", targets["product"][0], swapped, slug(it["product"]))
                      for it in e1_items if it["product"] in SWAP]

    top3 = [p for p, _ in Counter(it["product"] for it in test).most_common(3)]
    e2 = {c: [] for c in ("e2_issue", "e2_sub_gold", "e2_flat", "e2_both")}
    for p in top3:
        leaves = [(i, s) for i in sorted(tax[p]) for s in tax[p][i]]
        if len(leaves) > 255:
            freq = Counter((it["issue"], it["sub_issue"]) for it in test if it["product"] == p)
            leaves = sorted(leaves, key=lambda l: -freq.get(l, 0))[:255]
        leaf_crit = {f"leaf_{k:03d}": f"Issue: {i}. Sub-issue: {s}." for k, (i, s) in enumerate(leaves)}
        leaf_id = {(i, s): f"leaf_{k:03d}" for k, (i, s) in enumerate(leaves)}
        pool = [it for it in test if it["product"] == p and (it["issue"], it["sub_issue"]) in leaf_id
                and len(tax[p].get(it["issue"], [])) >= 2]
        items = sorted(random.Random(f"{SEED}-{p}").sample(pool, min(N_E2_PER_PRODUCT, len(pool))), key=lambda r: r["id"])
        iss_crit = {slug(i): i for i in sorted(tax[p])}
        for it in items:
            meta = {"leaf_issue": {lid: slug(i) for (i, s), lid in leaf_id.items()}}
            e2["e2_issue"].append(record(it, "e2_issue", "What is the main issue of this complaint?", iss_crit,
                                         slug(it["issue"]), meta=meta))
            sub_crit = {slug(s): s for s in tax[p][it["issue"]]}
            e2["e2_sub_gold"].append(record(it, "e2_sub_gold",
                                            f"The complaint is about the issue '{it['issue']}'. Which sub-issue applies?",
                                            sub_crit, slug(it["sub_issue"])))
            e2["e2_flat"].append(record(it, "e2_flat", "Which issue and sub-issue best describe this complaint?",
                                        leaf_crit, leaf_id[(it["issue"], it["sub_issue"])], meta=meta))
            e2["e2_both"].append(record(it, "e2_both", "What is the main issue of this complaint?", iss_crit,
                                        slug(it["issue"]),
                                        {"leaf": q_choice("Which issue and sub-issue best describe this complaint?", leaf_crit)},
                                        meta=meta))
    out.update(e2)

    in_tax = [p for p in products if p not in HELDOUT_PRODUCTS]
    crit4 = product_criteria(in_tax, "def")
    e4_items = [it for it in e1_items if it["product"] not in HELDOUT_PRODUCTS] + heldout + \
               [it for it in test if it["product"] in HELDOUT_PRODUCTS]
    for cond in ("e4_none", "e4_other", "e4_noinfo"):
        crit = dict(crit4)
        if cond in ABSTAIN:
            crit[ABSTAIN[cond][0]] = ABSTAIN[cond][1]
        recs = []
        for it in e4_items:
            oot = it["product"] in HELDOUT_PRODUCTS
            gold = (ABSTAIN[cond][0] if cond in ABSTAIN else "__out_of_taxonomy__") if oot else slug(it["product"])
            recs.append(record(it, cond, targets["product"][0], crit, gold, meta={"oot": oot}))
        out[cond] = recs

    for cond, recs in out.items():
        write_jsonl(records_path("cfpb", cond), recs)
    log.info("records: %s", {c: len(v) for c, v in out.items()})
    log.info("E2 products: %s | E4 out-of-taxonomy items: %d", top3, sum(r["meta"]["oot"] for r in out["e4_none"]))


if __name__ == "__main__":
    main()
