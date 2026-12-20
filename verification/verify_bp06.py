import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
RAW, REC, TAB = ROOT / "results/main/raw", ROOT / "data/records/cfpb", ROOT / "results/main/tables"
MODELS = ["clef", "gemma_readout", "jev", "modernbert", "openai", "pplx", "pplx_api", "qwen_readout"]
E1 = [f"e1_{t}_{b}" for t in ("product", "issue") for b in ("b1", "b4", "b8", "b8last", "b1rep")]
CONDS = E1 + ["e2_issue", "e2_sub_gold", "e2_flat", "e2_both", "e3_label", "e3_def", "e3_rules", "e3_swap",
              "e4_none", "e4_other", "e4_noinfo"]
PRICE = {"jev": 0.042e-6, "pplx_api": 0.02e-6, "openai": 0.10e-6}
REPORT = []


def say(*a):
    s = " ".join(map(str, a))
    print(s)
    REPORT.append(s)


def jl(p):
    with open(p) as fh:
        return [json.loads(x) for x in fh if x.strip()]


RECORDS = {c: jl(REC / f"{c}.jsonl") for c in CONDS}
DATA, COV = {}, []
for m in MODELS:
    for c in CONDS:
        p = RAW / m / "cfpb" / f"{c}.jsonl"
        if not p.exists():
            continue
        rows = jl(p)
        ok = {}
        for r in rows:
            if not r.get("error"):
                ok[r["id"]] = r
        err_rows = [r for r in rows if r.get("error") and r["id"] not in ok]
        recs = [r for r in RECORDS[c] if r["id"] in ok]
        opts = list(dict.fromkeys(o for r in recs for o in r["options"]))
        P = np.array([[ok[r["id"]]["probs"].get(o, 0.0) for o in opts] for r in recs], float)
        P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
        y = np.array([opts.index(r["gold"]) if r["gold"] in opts else -1 for r in recs])
        DATA[(m, c)] = dict(recs=recs, ok=ok, opts=opts, P=P, y=y, ids=[r["id"] for r in recs],
                            pos={r["id"]: k for k, r in enumerate(recs)})
        COV.append({"model": m, "condition": c, "answered": len(recs), "unresolved_errors": len(err_rows),
                    "rows": len(rows), "unique_ids": len({r["id"] for r in rows}), "records": len(RECORDS[c]),
                    "refused_ids": len({r["id"] for r in err_rows})})
cov = pd.DataFrame(COV)
cov.to_csv(OUT / "coverage.csv", index=False)


def cmp(name, mine, keys, cols, tol=1e-9):
    frozen = pd.read_csv(TAB / f"{name}.csv")
    mg = frozen.merge(mine, on=keys, suffixes=("_o", "_v"), how="outer", indicator=True)
    bad_rows = mg[mg._merge != "both"]
    say(f"\n== {name}: frozen {len(frozen)} rows, recomputed {len(mine)}, unmatched {len(bad_rows)}")
    worst = {}
    for c in cols:
        a, b = mg[c + "_o"], mg[c + "_v"]
        if a.dtype == bool or b.dtype == bool:
            worst[c] = int((a.astype(str) != b.astype(str)).sum())
            continue
        a, b = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
        both_nan = a.isna() & b.isna()
        d = (a - b).abs()[~both_nan]
        worst[c] = float(d.max()) if len(d) else 0.0
        nan_mismatch = int((a.isna() ^ b.isna()).sum())
        if nan_mismatch:
            worst[c + "_nanmismatch"] = nan_mismatch
    say("   max |diff| per column:", {k: (round(v, 12) if isinstance(v, float) else v) for k, v in worst.items()})
    return mg


cmp("coverage", cov[["model", "condition", "answered", "unresolved_errors"]], ["model", "condition"], ["answered", "unresolved_errors"])
say("   refused ids per model:", cov.groupby("model").refused_ids.sum().to_dict(), "| duplicate rows (rows > unique):",
    int(((cov.rows > cov.unique_ids) & (cov.refused_ids == 0)).sum()))


def acc(P, y):
    return float(np.mean(P.argmax(1) == y))


def ece(P, y, order=None, nb=15):
    conf, cor = P.max(1), (P.argmax(1) == y).astype(float)
    o = np.argsort(conf) if order is None else order
    n = len(conf)
    sizes = [n // nb + (1 if i < n % nb else 0) for i in range(nb)]
    s, tot = 0, 0.0
    for z in sizes:
        b = o[s:s + z]
        s += z
        if z:
            tot += z / n * abs(cor[b].mean() - conf[b].mean())
    return tot


def macro_f1(P, y):
    K, yh = P.shape[1], P.argmax(1)
    f = []
    for k in range(K):
        tp, fp, fn = np.sum((yh == k) & (y == k)), np.sum((yh == k) & (y != k)), np.sum((yh != k) & (y == k))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def brier(P, y):
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1
    return float(np.mean(((P - Y) ** 2).sum(1)))


def nll(P, y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))))


def risk(P, y):
    o = np.argsort(-P.max(1), kind="stable")
    e = (P.argmax(1) != y).astype(float)[o]
    k = np.arange(1, len(y) + 1)
    return k / len(y), np.cumsum(e) / k


def auroc(scores, pos):
    pos = np.asarray(pos, bool)
    s1, s0 = scores[pos], scores[~pos]
    allv = np.concatenate([s1, s0])
    ranks = pd.Series(allv).rank(method="average").values
    return float((ranks[:len(s1)].sum() - len(s1) * (len(s1) + 1) / 2) / (len(s1) * len(s0)))


def boot_diff(a, b, n=10000, seed=0, level=0.95):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    q = (1 - level) / 2 * 100
    lo, hi = np.percentile(bs, [q, 100 - q])
    return float(d.mean()), float(lo), float(hi)


def align(a, b):
    ids = sorted(set(a["ids"]) & set(b["ids"]))
    ia, ib = [a["pos"][i] for i in ids], [b["pos"][i] for i in ids]
    return ids, a["P"][ia], b["P"][ib], a["y"][ia]


rows = []
for m in MODELS:
    for t in ("product", "issue"):
        base, rep = DATA.get((m, f"e1_{t}_b1")), DATA.get((m, f"e1_{t}_b1rep"))
        if base is None:
            continue
        _, Pa, Pb, _ = align(base, rep)
        tvn = 0.5 * np.abs(Pa - Pb).sum(1)
        for b in ("b4", "b8", "b8last", "b1rep"):
            d = DATA[(m, f"e1_{t}_{b}")]
            ids, P0, P1, y = align(base, d)
            tv = 0.5 * np.abs(P1 - P0).sum(1)
            c1, c0 = (P1.argmax(1) == y), (P0.argmax(1) == y)
            diff, lo, hi = boot_diff(c1, c0)
            _, lo90, hi90 = boot_diff(c1, c0, level=0.90)
            r = {"model": m, "target": t, "bundle": b, "n": len(ids), "acc_b1": c0.mean(), "acc": c1.mean(), "acc_diff": diff,
                 "lo": lo, "hi": hi, "equivalent_2pp": bool(lo90 > -0.02 and hi90 < 0.02), "flip_rate": float(np.mean(P1.argmax(1) != P0.argmax(1))),
                 "tv_mean": tv.mean(), "tv_p95": float(np.percentile(tv, 95)), "noise_tv_mean": tvn.mean()}
            if b != "b1rep":
                r["p_tv_above_noise"] = float(mannwhitneyu(tv, tvn, alternative="greater").pvalue)
            rows.append(r)
e1 = pd.DataFrame(rows)
e1.to_csv(OUT / "e1.csv", index=False)
cmp("e1", e1, ["model", "target", "bundle"], ["n", "acc_b1", "acc", "acc_diff", "lo", "hi", "equivalent_2pp", "flip_rate", "tv_mean", "tv_p95",
                                              "noise_tv_mean", "p_tv_above_noise"])

for m in ("pplx_api", "openai", "jev", "clef"):
    for t in ("product", "issue"):
        base = DATA[(m, f"e1_{t}_b1")]
        same, extra_missing, n = {}, 0, 0
        for b in ("b4", "b8", "b8last", "b1rep"):
            d = DATA[(m, f"e1_{t}_{b}")]
            same[b] = sum(d["ok"][i]["probs"] == base["ok"][i]["probs"] for i in base["ids"])
            if b in ("b4", "b8", "b8last"):
                for i in d["ids"]:
                    ex = (d["ok"][i].get("meta") or {}).get("extra") or {}
                    need = set(RECORDS[f"e1_{t}_{b}"][0]["extra_questions"])
                    extra_missing += sum(ex.get(q) is None for q in need)
                    n += len(need)
        say(f"   {m} {t}: target probabilities identical to b1 (of 1000): {same}; extra answers missing {extra_missing}/{n}")
tok = {}
for m in ("pplx_api", "openai", "jev"):
    for t in ("product", "issue"):
        tok[(m, t)] = {b: float(np.mean([DATA[(m, f'e1_{t}_{b}')]['ok'][i]['input_tokens'] for i in DATA[(m, f'e1_{t}_{b}')]['ids']]))
                       for b in ("b1", "b4", "b8")}
say("   mean input tokens per request (b1/b4/b8):", {f"{m}/{t}": {b: round(v, 1) for b, v in d.items()} for (m, t), d in tok.items()})

rows = []
for m in MODELS:
    iss = DATA.get((m, "e2_issue"))
    if iss is None:
        continue
    sub, flat, both = DATA.get((m, "e2_sub_gold")), DATA.get((m, "e2_flat")), DATA.get((m, "e2_both"))
    r = {"model": m, "n": len(iss["ids"]), "issue_acc": acc(iss["P"], iss["y"])}
    ids = sorted(set(iss["ids"]) & set(sub["ids"]))
    c1 = np.array([iss["P"][iss["pos"][i]].argmax() == iss["y"][iss["pos"][i]] for i in ids])
    c2 = np.array([sub["P"][sub["pos"][i]].argmax() == sub["y"][sub["pos"][i]] for i in ids])
    r.update(stage2_acc_given_true_issue=c2.mean(), hierarchical_acc=float(np.mean(c1 & c2)), hierarchical_requests=2,
             flat_acc=acc(flat["P"], flat["y"]), flat_requests=1)
    idf = sorted(set(iss["ids"]) & set(flat["ids"]))
    coh = [flat["recs"][flat["pos"][i]]["meta"]["leaf_issue"][flat["opts"][flat["P"][flat["pos"][i]].argmax()]] ==
           iss["opts"][iss["P"][iss["pos"][i]].argmax()] for i in idf]
    r["coherence_independent"] = float(np.mean(coh))
    tk = lambda d: float(np.mean([d["ok"][i]["input_tokens"] or 0 for i in d["ok"]]))
    r["tokens_hier_per_item"] = tk(iss) + tk(sub)
    r["tokens_flat_per_item"] = tk(flat)
    if both is not None:
        cc = []
        for i in both["ids"]:
            ex = ((both["ok"][i].get("meta") or {}).get("extra") or {}).get("leaf")
            if not isinstance(ex, dict) or not ex:
                continue
            leaf = max(ex, key=ex.get)
            cc.append(both["recs"][both["pos"][i]]["meta"]["leaf_issue"].get(leaf) == both["opts"][both["P"][both["pos"][i]].argmax()])
        r["coherence_same_request"] = float(np.mean(cc))
    rows.append(r)
e2 = pd.DataFrame(rows)
e2.to_csv(OUT / "e2.csv", index=False)
cmp("e2", e2, ["model"], ["n", "issue_acc", "stage2_acc_given_true_issue", "hierarchical_acc", "flat_acc", "coherence_independent",
                         "tokens_hier_per_item", "tokens_flat_per_item", "coherence_same_request"])

rng_t = np.random.default_rng(4242)


def ece_range(P, y, n=1000):
    conf = P.max(1)
    vals = [ece(P, y)] + [ece(P, y, order=np.lexsort((rng_t.random(len(conf)), conf))) for _ in range(n)]
    return min(vals), max(vals)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m, adj, run = len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


rows, swap, eceR = [], [], []
for m in MODELS:
    ref = DATA.get((m, "e3_def"))
    for style in ("label", "def", "rules"):
        d = DATA.get((m, f"e3_{style}"))
        if d is None:
            continue
        P, y = d["P"], d["y"]
        cv, rk = risk(P, y)
        okr = np.where(rk <= 0.02)[0]
        r = {"model": m, "wording": style, "n": len(y), "accuracy": acc(P, y), "macro_f1": macro_f1(P, y), "ece": ece(P, y),
             "brier": brier(P, y), "nll": nll(P, y), "aurc": float(rk.mean()), "cov_at_2pct_risk": float(cv[okr].max()) if len(okr) else 0.0}
        lo_, hi_ = ece_range(P, y)
        eceR.append({"model": m, "wording": style, "ece_min": lo_, "ece_max": hi_})
        if style != "def" and ref is not None:
            ids, Pa, Pb, yy = align(d, ref)
            a, b = Pa.argmax(1) == yy, Pb.argmax(1) == yy
            n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
            r["p_mcnemar_vs_def"] = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
        rows.append(r)
    sw, ref = DATA.get((m, "e3_swap")), DATA.get((m, "e3_def"))
    if sw is not None and ref is not None:
        ids, Ps, Pd, y = align(sw, ref)
        other = {"credit_card": "checking_or_savings_account", "checking_or_savings_account": "credit_card"}
        gold = [sw["opts"][k] for k in y]
        swap.append({"model": m, "n": len(ids), "acc_def": float(np.mean(Pd.argmax(1) == y)), "acc_swapped": float(np.mean(Ps.argmax(1) == y)),
                     "steered_to_swapped_label": float(np.mean([sw["opts"][p] == other[g] for p, g in zip(Ps.argmax(1), gold)]))})
e3 = pd.DataFrame(rows)
mask = e3.p_mcnemar_vs_def.notna()
e3.loc[mask, "p_holm"] = holm(e3.loc[mask, "p_mcnemar_vs_def"].values)
e3.to_csv(OUT / "e3.csv", index=False)
mg = cmp("e3", e3, ["model", "wording"], ["n", "accuracy", "macro_f1", "ece", "brier", "nll", "aurc", "cov_at_2pct_risk", "p_mcnemar_vs_def", "p_holm"])
er = pd.DataFrame(eceR).merge(pd.read_csv(TAB / "e3.csv")[["model", "wording", "ece"]], on=["model", "wording"])
er["inside"] = (er.ece >= er.ece_min - 1e-12) & (er.ece <= er.ece_max + 1e-12)
er["width"] = er.ece_max - er.ece_min
er.to_csv(OUT / "e3_ece_tie_range.csv", index=False)
say("   frozen ECE inside the random-tie range:", int(er.inside.sum()), "/", len(er), "| widest range per model:",
    er.groupby("model").width.max().round(4).to_dict())
pd.DataFrame(swap).to_csv(OUT / "e3_swap.csv", index=False)
cmp("e3_swap", pd.DataFrame(swap), ["model"], ["n", "acc_def", "acc_swapped", "steered_to_swapped_label"])

rows = []
AB = {"e4_other": "other", "e4_noinfo": "not_enough_info"}
for m in MODELS:
    for c in ("e4_none", "e4_other", "e4_noinfo"):
        d = DATA.get((m, c))
        if d is None:
            continue
        oot = np.array([r["meta"]["oot"] for r in d["recs"]])
        pred = d["P"].argmax(1)
        r = {"model": m, "condition": c, "n_in_taxonomy": int((~oot).sum()), "n_out_of_taxonomy": int(oot.sum()),
             "in_taxonomy_acc": float(np.mean(pred[~oot] == d["y"][~oot]))}
        if c in AB:
            k = d["opts"].index(AB[c])
            r.update(oot_auroc=auroc(d["P"][:, k], oot), false_abstain_rate=float(np.mean(pred[~oot] == k)), oot_recall=float(np.mean(pred[oot] == k)))
        else:
            r["oot_auroc"] = auroc(1 - d["P"].max(1), oot)
        rows.append(r)
e4 = pd.DataFrame(rows)
e4.to_csv(OUT / "e4.csv", index=False)
cmp("e4", e4, ["model", "condition"], ["n_in_taxonomy", "n_out_of_taxonomy", "in_taxonomy_acc", "oot_auroc", "false_abstain_rate", "oot_recall"])

rows = []
for (m, c), d in DATA.items():
    v = list(d["ok"].values())
    tk_ = np.mean([x["input_tokens"] or 0 for x in v])
    lat = np.mean([x["latency_s"] or 0 for x in v])
    usd = tk_ * PRICE[m] * 1000 if m in PRICE else lat * 2.5 / 3600 * 1000
    rows.append({"model": m, "condition": c, "input_tokens_mean": tk_, "latency_mean_s": lat, "usd_per_1k": usd})
eff = pd.DataFrame(rows)
eff.to_csv(OUT / "efficiency.csv", index=False)
cmp("efficiency", eff, ["model", "condition"], ["input_tokens_mean", "latency_mean_s", "usd_per_1k"])

say("\n== run facts ==")
for m in MODELS:
    c_ = cov[cov.model == m]
    say(f"   {m}: conditions {len(c_)}, records {int(c_.records.sum())}, answered {int(c_.answered.sum())}, refused {int(c_.refused_ids.sum())}")
ref_by = cov[(cov.model == "openai") & (cov.refused_ids > 0)][["condition", "refused_ids"]].values.tolist()
say("   OpenAI refusals by condition:", ref_by)
refused_ids = []
for c in CONDS:
    p = RAW / "openai" / "cfpb" / f"{c}.jsonl"
    rr = jl(p)
    okids = {r["id"] for r in rr if not r.get("error")}
    refused_ids += [(c, i) for i in {r["id"] for r in rr if r.get("error")} - okids]
from collections import Counter
say("   complaints refused in more than one condition:", sum(v > 1 for v in Counter(i for _, i in refused_ids).values()))
for m in ("jev", "pplx_api", "openai"):
    t = sum(sum(x["input_tokens"] or 0 for x in DATA[(m, c)]["ok"].values()) for c in CONDS if (m, c) in DATA)
    echo = {(x.get("meta") or {}).get("model_returned") for c in CONDS if (m, c) in DATA for x in DATA[(m, c)]["ok"].values()}
    say(f"   {m}: input tokens {t:,}, cost ${t * PRICE[m]:.2f}, models echoed {echo}")
gpu = {m: sum(sum(x["latency_s"] or 0 for x in DATA[(m, c)]["ok"].values()) for c in CONDS if (m, c) in DATA) / 3600
       for m in ("clef", "pplx", "qwen_readout", "gemma_readout", "modernbert")}
say("   GPU-h:", {k: round(v, 3) for k, v in gpu.items()}, "total", round(sum(gpu.values()), 3))
agree, series = [], []
for c in CONDS:
    if ("pplx", c) in DATA and ("pplx_api", c) in DATA:
        a, l = DATA[("pplx_api", c)], DATA[("pplx", c)]
        for r in jl(RAW / "pplx_api" / "cfpb" / f"{c}.jsonl"):
            if not r.get("error") and r["id"] in l["ok"]:
                pa = a["opts"][a["P"][a["pos"][r["id"]]].argmax()]
                pl = l["opts"][l["P"][l["pos"][r["id"]]].argmax()]
                series.append(pa == pl)
win = [np.mean(series[i:i + 300]) for i in range(0, len(series), 300)]
say(f"   hosted vs local Perplexity: {len(series)} shared decisions, agreement {np.mean(series):.4f}, min 300-window {min(win):.3f}, windows {len(win)}")

(OUT / "verify_report.txt").write_text("\n".join(REPORT) + "\n")
