import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, wilcoxon

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
RAW, REC = ROOT / "results/main/raw", ROOT / "data/records/cfpb"
MULTI = ["jev", "pplx_api", "openai", "clef"]
ALL7 = MULTI + ["pplx", "qwen_readout", "gemma_readout"]
N_BOOT, SEED, MARGIN = 10000, 0, 0.02

MERGE = [
    ["Problem with a company's investigation into an existing problem",
     "Problem with a company's investigation into an existing issue",
     "Problem with a credit reporting company's investigation into an existing problem"],
    ["Credit monitoring or identity theft protection services", "Identity theft protection or other monitoring services"],
    ["Closing an account", "Closing your account"],
    ["Trouble using the card", "Trouble using your card"],
    ["Getting a loan", "Getting a loan or lease", "Getting the loan"],
    ["Struggling to pay your loan", "Struggling to repay your loan"],
    ["Was approved for a loan, but didn't receive money", "Was approved for a loan, but didn't receive the money"],
]
CANON_NAME = {s: g[0] for g in MERGE for s in g}


def jl(p):
    p = Path(p)
    if not p.exists() and p.suffix == ".gz":
        p = p.with_suffix("")
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def _slug_names():
    out = {}
    for c in ("e1_issue_b1", "e2_issue"):
        for r in jl(REC / f"{c}.jsonl.gz"):
            out.update(r["criteria"])
    return out


SLUG2NAME = _slug_names()
CANON = {sl: CANON_NAME[nm] for sl, nm in SLUG2NAME.items() if nm in CANON_NAME}
assert sum(len(g) for g in MERGE) == len(set(CANON_NAME)) and set(CANON_NAME) <= set(SLUG2NAME.values()), "mapping names not found"


def load(model, cond):
    rp, pp = REC / f"{cond}.jsonl.gz", RAW / model / "cfpb" / f"{cond}.jsonl.gz"
    if not pp.exists() and not pp.with_suffix("").exists():
        return None
    preds = {}
    for r in jl(pp):
        if r.get("error") is None and r.get("probs"):
            preds[r["id"]] = r
    recs = [r for r in jl(rp) if r["id"] in preds]
    opts = list(dict.fromkeys(o for r in recs for o in r["options"]))
    P = np.array([[preds[r["id"]]["probs"].get(o, 0.0) for o in opts] for r in recs], float)
    P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    y = np.array([opts.index(r["gold"]) if r["gold"] in opts else -1 for r in recs])
    return {"recs": recs, "opts": opts, "P": P, "y": y, "pos": {r["id"]: k for k, r in enumerate(recs)}}


def rows(d, ids):
    return [d["pos"][i] for i in ids]


def common(*ds):
    s = set(ds[0]["pos"])
    for d in ds[1:]:
        s &= set(d["pos"])
    return sorted(s)


def correct(d, ids):
    k = rows(d, ids)
    return d["P"][k].argmax(1) == d["y"][k]


def pred_label(d, ids):
    return [d["opts"][j] for j in d["P"][rows(d, ids)].argmax(1)]


def boot(a, b, level=0.95):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(SEED)
    n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    al = (1 - level) / 2
    return float(d.mean()), float(np.quantile(bs, al)), float(np.quantile(bs, 1 - al))


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    return 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)


def tv(a, b, ids):
    return np.round(0.5 * np.abs(a["P"][rows(a, ids)] - b["P"][rows(b, ids)]).sum(1), 9)


def wil(x, noise):
    d = np.asarray(x) - np.asarray(noise)
    if np.all(d == 0):
        return 1.0, 0
    return float(wilcoxon(x, noise, alternative="greater", zero_method="wilcox").pvalue), int((d != 0).sum())


def auroc(s, pos):
    pos = np.asarray(pos, bool)
    r = rankdata(s)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def recall_at_false(s, pos, fa):
    s, pos = np.asarray(s), np.asarray(pos, bool)
    neg = s[~pos]
    for t in np.concatenate([[-np.inf], np.unique(neg)]):
        if np.mean(neg > t) <= fa:
            return float(np.mean(s[pos] > t)), float(np.mean(neg > t))
    return 0.0, 0.0


def save(name, data):
    df = pd.DataFrame(data)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n== {name}\n" + df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return df


o1 = []
for m in MULTI:
    for t in ("product", "issue"):
        b1, rep = load(m, f"e1_{t}_b1"), load(m, f"e1_{t}_b1rep")
        for bund in ("b4", "b8", "b8last"):
            bd = load(m, f"e1_{t}_{bund}")
            ids = common(b1, rep, bd)
            x, noise = tv(b1, bd, ids), tv(b1, rep, ids)
            p, nz = wil(x, noise)
            flips = np.mean(np.array(pred_label(b1, ids)) != np.array(pred_label(bd, ids)))
            flips_rep = np.mean(np.array(pred_label(b1, ids)) != np.array(pred_label(rep, ids)))
            o1.append({"model": m, "target": t, "bundle": bund, "n": len(ids), "tv": x.mean(), "tv_noise": noise.mean(),
                       "p_wilcoxon": p, "n_nonzero_diff": nz, "share_tv_above_noise": float(np.mean(x > noise)),
                       "share_tv_below_noise": float(np.mean(x < noise)), "flip": flips, "flip_repeat": flips_rep})
save("o1_o2_e1_wilcoxon_flips", o1)

o3 = []
for m in ALL7:
    lab, de, ru = load(m, "e3_label"), load(m, "e3_def"), load(m, "e3_rules")
    for name, a in (("label_minus_def", lab), ("rules_minus_def", ru)):
        ids = common(a, de)
        ca, cd = correct(a, ids), correct(de, ids)
        d, lo, hi = boot(ca, cd)
        _, lo90, hi90 = boot(ca, cd, 0.90)
        o3.append({"model": m, "contrast": name, "n": len(ids), "diff": d, "lo95": lo, "hi95": hi, "lo90": lo90, "hi90": hi90,
                   "equivalent_2pp": (lo90 > -MARGIN) and (hi90 < MARGIN), "p_mcnemar": mcnemar(ca, cd)})
save("o3_e3_tost", o3)


def e2_correct(m, merged=False):
    iss, sub, flat = load(m, "e2_issue"), load(m, "e2_sub_gold"), load(m, "e2_flat")
    ids = common(iss, sub, flat)
    c_iss_lab = pred_label(iss, ids)
    c_sub = correct(sub, ids)
    out = []
    for k, i in enumerate(ids):
        r_iss = iss["recs"][iss["pos"][i]]
        r_flat = flat["recs"][flat["pos"][i]]
        gold_iss, gold_leaf = r_iss["gold"], r_flat["gold"]
        leaf_p = pred_label(flat, [i])[0]
        leaf_issue = r_flat["meta"]["leaf_issue"]
        crit = r_flat["criteria"]
        sub_txt = lambda lf: crit[lf].split("Sub-issue:")[-1].strip()
        if merged:
            ci = CANON.get(c_iss_lab[k], c_iss_lab[k]) == CANON.get(gold_iss, gold_iss)
            cf = (CANON.get(leaf_issue[leaf_p], leaf_issue[leaf_p]) == CANON.get(leaf_issue[gold_leaf], leaf_issue[gold_leaf])
                  and sub_txt(leaf_p) == sub_txt(gold_leaf))
        else:
            ci = c_iss_lab[k] == gold_iss
            cf = leaf_p == gold_leaf
        out.append({"id": i, "product": r_iss["meta"]["product"], "issue_ok": ci, "hier_ok": ci and bool(c_sub[k]), "flat_ok": cf})
    return pd.DataFrame(out)


o4, o8 = [], []
for m in ALL7:
    df = e2_correct(m)
    for prod, g in [("All", df)] + list(df.groupby("product")):
        d, lo, hi = boot(g.flat_ok, g.hier_ok)
        o4.append({"model": m, "product": prod, "n": len(g), "hier": g.hier_ok.mean(), "flat": g.flat_ok.mean(), "diff": d,
                   "lo": lo, "hi": hi, "p_mcnemar": mcnemar(g.flat_ok, g.hier_ok)})
    dm = e2_correct(m, merged=True)
    d0, lo0, hi0 = boot(df.flat_ok, df.hier_ok)
    d1, lo1, hi1 = boot(dm.flat_ok, dm.hier_ok)
    b1 = load(m, "e1_issue_b1") if m in MULTI else None
    row = {"model": m, "e2_issue_acc": df.issue_ok.mean(), "e2_issue_acc_merged": dm.issue_ok.mean(),
           "e2_diff": d0, "e2_diff_lo": lo0, "e2_diff_hi": hi0, "e2_diff_merged": d1, "e2_diff_merged_lo": lo1, "e2_diff_merged_hi": hi1,
           "p_mcnemar_merged": mcnemar(dm.flat_ok, dm.hier_ok)}
    if b1 is not None:
        ids = sorted(b1["pos"])
        lab = pred_label(b1, ids)
        gold = [b1["recs"][b1["pos"][i]]["gold"] for i in ids]
        row["e1_issue_acc"] = float(np.mean([a == g for a, g in zip(lab, gold)]))
        row["e1_issue_acc_merged"] = float(np.mean([CANON.get(a, a) == CANON.get(g, g) for a, g in zip(lab, gold)]))
    o8.append(row)
save("o4_e2_by_product", o4)
o8 = save("o8_merge_near_synonyms", o8)
aff = {}
for c in ("e1_issue_b1", "e2_issue"):
    recs = jl(REC / f"{c}.jsonl.gz")
    aff[c] = int(sum(r["gold"] in CANON for r in recs)), len(recs)
print("   complaints whose gold issue is in a merged group:", aff)

o5, o5p = [], []
for m in ALL7 + ["modernbert"]:
    for cond in ("e3_def", "e4_other", "e4_none"):
        d = load(m, cond)
        if d is None:
            continue
        keep = [r["id"] for r in d["recs"] if not r["meta"].get("oot", False)]
        c = correct(d, keep)
        prods = np.array([d["recs"][d["pos"][i]]["meta"]["product"] for i in keep])
        per = {p: float(c[prods == p].mean()) for p in sorted(set(prods))}
        o5.append({"model": m, "condition": cond, "n": len(keep), "micro": float(c.mean()), "macro": float(np.mean(list(per.values()))),
                   "min_product": min(per, key=per.get), "min_acc": min(per.values())})
        if cond == "e3_def":
            for p, v in per.items():
                o5p.append({"model": m, "product": p, "n": int((prods == p).sum()), "acc": v})
save("o5_macro", o5)
save("o5_e3_by_product", o5p)

lens = {r["id"]: len(r["text"]) for r in jl(REC / "e3_def.jsonl.gz")}
cuts = np.quantile(list(lens.values()), [1 / 3, 2 / 3])
print("\n   tertile cuts (characters):", cuts)
alltext = {}
for c in ("e2_issue", "e4_other"):
    for r in jl(REC / f"{c}.jsonl.gz"):
        alltext[r["id"]] = len(r["text"])
alltext.update(lens)
tert = lambda i: int(np.searchsorted(cuts, alltext[i], side="right"))
o6 = []
for m in ALL7:
    de, lab = load(m, "e3_def"), load(m, "e3_label")
    ids = common(de, lab)
    df = e2_correct(m)
    oth = load(m, "e4_other")
    k = oth["opts"].index("other")
    for t in range(3):
        sel = [i for i in ids if tert(i) == t]
        g = df[[tert(i) == t for i in df.id]]
        oi = [i for i in oth["pos"] if tert(i) == t]
        pos = np.array([oth["recs"][oth["pos"][i]]["meta"]["oot"] for i in oi])
        o6.append({"model": m, "tertile": t + 1, "n_e3": len(sel), "e3_def_acc": correct(de, sel).mean(),
                   "e3_label_minus_def": float(correct(lab, sel).mean() - correct(de, sel).mean()),
                   "n_e2": len(g), "e2_flat_minus_hier": float(g.flat_ok.mean() - g.hier_ok.mean()),
                   "n_e4_oot": int(pos.sum()), "e4_other_auroc": auroc(oth["P"][rows(oth, oi), k], pos)})
save("o6_length_tertiles", o6)

o7 = []
AB = {"e4_none": None, "e4_other": "other", "e4_noinfo": "not_enough_info"}
for m in ALL7:
    for cond, key in AB.items():
        d = load(m, cond)
        oot = np.array([r["meta"]["oot"] for r in d["recs"]])
        score = d["P"][:, d["opts"].index(key)] if key else 1 - d["P"].max(1)
        row = {"model": m, "condition": cond, "n_in": int((~oot).sum()), "n_oot": int(oot.sum()), "auroc": auroc(score, oot)}
        for fa in (0.01, 0.05):
            row[f"recall_at_fa{int(fa * 100)}"], row[f"fa_realised_{int(fa * 100)}"] = recall_at_false(score, oot, fa)
        prods = np.array([r["meta"]["product"] for r in d["recs"]])
        for p, tag in (("Student loan", "student"), ("Vehicle loan or lease", "vehicle")):
            sel = (~oot) | (prods == p)
            row[f"auroc_{tag}"] = auroc(score[sel], oot[sel])
        o7.append(row)
save("o7_e4_holdout_thresholds", o7)
