import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

R = Path(sys.argv[1])
RAW, REC = R / "results/round1/raw", R / "data/records_round1"
M7 = ["jev", "pplx_api", "openai", "clef", "pplx", "qwen_readout", "gemma_readout"]


def jl(p):
    p = Path(p)
    if not p.exists():
        p = p.with_name(p.name + ".gz")
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def recs(task, c):
    return {r["id"]: r for r in jl(REC / task / f"{c}.jsonl")}


def preds(m, task, c):
    return {r["id"]: r for r in jl(RAW / m / task / f"{c}.jsonl") if r.get("error") is None and r.get("probs")}


def top(pr):
    return max(pr["probs"], key=pr["probs"].get)


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


print("E5 flat / hierarchical")
for m in M7:
    rf, rp, ri, rs = recs("cfpb", "e5_flat"), recs("cfpb", "e5_product"), recs("cfpb", "e5_issue_gp"), recs("cfpb", "e5_sub_gi")
    pf, pp, pi, ps = preds(m, "cfpb", "e5_flat"), preds(m, "cfpb", "e5_product"), preds(m, "cfpb", "e5_issue_gp"), preds(m, "cfpb", "e5_sub_gi")
    ids = [i for i in rf if i in pf and i in pp and i in pi and (i not in rs or i in ps)]
    fl = np.mean([top(pf[i]) == rf[i]["gold"] for i in ids])
    hi = np.mean([top(pp[i]) == rp[i]["gold"] and top(pi[i]) == ri[i]["gold"] and (i not in rs or top(ps[i]) == rs[i]["gold"]) for i in ids])
    print(f"  {m:14s} n={len(ids)} flat={fl:.3f} hier={hi:.3f} diff={fl - hi:+.3f}")
print("CLINC150 flat / hierarchical")
for m in M7:
    rd, ri, rf = recs("clinc", "c2_domain"), recs("clinc", "c2_intent_gd"), recs("clinc", "c4_none")
    pd_, pi, pf = preds(m, "clinc", "c2_domain"), preds(m, "clinc", "c2_intent_gd"), preds(m, "clinc", "c4_none")
    ids = [i for i in rd if i in pd_ and i in pi and i in pf]
    dom = np.mean([top(pd_[i]) == rd[i]["gold"] for i in ids])
    flat = np.mean([top(pf[i]) == rf[i]["gold"] for i in ids])
    hier = np.mean([top(pd_[i]) == rd[i]["gold"] and top(pi[i]) == ri[i]["gold"] for i in ids])
    print(f"  {m:14s} n={len(ids)} domain={dom:.3f} flat={flat:.3f} hier={hier:.3f}")
print("E4 holdouts: AUROC (none: 1 - max probability; other / noinfo: probability of the abstention option)")
best = {}
for m in M7:
    for h in ["h2", "h3", "h4", "h5"]:
        row = {}
        for c, key in (("none", None), ("other", "other"), ("noinfo", "not_enough_info")):
            r, p = recs("cfpb", f"e4{h}_{c}"), preds(m, "cfpb", f"e4{h}_{c}")
            ids = [i for i in r if i in p]
            y = [int(r[i]["meta"]["oot"]) for i in ids]
            s = [1 - max(p[i]["probs"].values()) for i in ids] if key is None else [p[i]["probs"].get(key, 0.0) for i in ids]
            row[c] = auroc(y, s)
        best[(m, h)] = max(row, key=row.get)
        print(f"  {m:14s} {h} " + " ".join(f"{c}={v:.3f}" for c, v in row.items()))
print("'Other' best:", sum(v == "other" for v in best.values()), "of", len(best))
print("E3 swap mortgage <-> vehicle loan")
sw = {"mortgage": "vehicle_loan_or_lease", "vehicle_loan_or_lease": "mortgage"}
for m in M7:
    r, p = recs("cfpb", "e3r_swap_mo_vl"), preds(m, "cfpb", "e3r_swap_mo_vl")
    print(f"  {m:14s} acc={np.mean([top(p[i]) == r[i]['gold'] for i in p]):.3f} steered={np.mean([top(p[i]) == sw[r[i]['gold']] for i in p]):.3f}")
