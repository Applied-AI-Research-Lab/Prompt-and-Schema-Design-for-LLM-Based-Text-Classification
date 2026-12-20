import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RAW, REC, TD = ROOT / "results/main/raw", ROOT / "data/records/cfpb", ROOT / "data/tasks/cfpb"
OLD = ROOT / "data/without_deduplication/cfpb"
LINES = []


def say(*a):
    s = " ".join(map(str, a))
    print(s)
    LINES.append(s)


def jl(p):
    with open(p) as fh:
        return [json.loads(x) for x in fh if x.strip()]


norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()

say("== data ==")
log = (ROOT / "logs/prepare_data.log").read_text()
kept = [int(x) for x in re.findall(r"kept (\d+)", log)]
say("   shard counts (second build):", kept[11:], "sum", sum(kept[11:]), "| log:", re.findall(r"identical narratives removed: (\d+) of (\d+)", log))
test, train, ho = jl(TD / "test.jsonl"), jl(TD / "train.jsonl"), jl(TD / "heldout.jsonl")
say(f"   test {len(test)}, train {len(train)}, held-out extra {len(ho)}; test products:", dict(Counter(r["product"] for r in test).most_common()))
nt, ntr, nho = [norm(r["text"]) for r in test], {norm(r["text"]) for r in train}, {norm(r["text"]) for r in ho}
say("   text overlap test/train", sum(t in ntr for t in nt), "test/heldout", sum(t in nho for t in nt), "train/heldout", len(ntr & nho),
    "| duplicate texts within test", len(nt) - len(set(nt)), "| ids overlap", len({r['id'] for r in test} & {r['id'] for r in train}))
say("   window of test dates:", min(r["date"] for r in test), max(r["date"] for r in test), "| texts > 50 chars:", all(len(r["text"].strip()) > 50 for r in test),
    "| max text length", max(len(r["text"]) for r in test + train + ho))
say("   truncated at 8,000 characters:", sum(len(r["text"]) == 8000 for r in test), "test items")
otest, otrain = jl(OLD / "test.jsonl"), jl(OLD / "train.jsonl")
ont, ontr = [norm(r["text"]) for r in otest], {norm(r["text"]) for r in otrain}
in_train = sum(t in ontr for t in ont)
cnt = Counter(ont)
say(f"   FIRST BUILD (before de-duplication): test {len(otest)}; test narratives also in train {in_train} ({in_train / len(otest):.4f});"
    f" test narratives occurring more than once {sum(c for c in cnt.values() if c > 1)} (distinct {sum(1 for c in cnt.values() if c > 1)}, surplus copies {len(ont) - len(cnt)})")
tax = json.loads((TD / "taxonomy.json").read_text())
say("   taxonomy: products", len(tax), "| issues per product", {p[:25]: len(v) for p, v in tax.items()},
    "| all issues", len({i for p in tax for i in tax[p]}))

say("\n== experiment construction ==")
R = {c: jl(REC / f"{c}.jsonl") for c in ["e1_product_b1", "e1_issue_b1", "e1_product_b4", "e1_product_b8", "e2_issue", "e2_sub_gold", "e2_flat",
                                          "e3_def", "e3_swap", "e4_none", "e4_other"]}
say("   E1 items", len(R["e1_product_b1"]), "| product options", len(R["e1_product_b1"][0]["options"]), "| issue options", len(R["e1_issue_b1"][0]["options"]),
    "| b4 extra questions", list(R["e1_product_b4"][0]["extra_questions"]), "| b8 extra questions", list(R["e1_product_b8"][0]["extra_questions"]))
sp = R["e1_product_b4"][0]["extra_questions"]["sub_product"]
say("   sub-product question options:", len(sp["criteria"]))
e2p = Counter(r["meta"]["product"] for r in R["e2_issue"])
say("   E2 items by product", dict(e2p), "total", len(R["e2_issue"]))
for p in e2p:
    rr = [r for r in R["e2_flat"] if r["meta"]["product"] == p]
    ri = [r for r in R["e2_issue"] if r["meta"]["product"] == p]
    rs = [r for r in R["e2_sub_gold"] if r["meta"]["product"] == p]
    say(f"     {p[:30]}: issue options {len(ri[0]['options'])}, leaf options {len(rr[0]['options'])}, sub-issue options per item "
        f"{min(len(r['options']) for r in rs)}-{max(len(r['options']) for r in rs)}")
say("   max leaves in any E2 product:", max(len(r["options"]) for r in R["e2_flat"]))
say("   E3 items", len(R["e3_def"]), "| swap items", len(R["e3_swap"]), Counter(r["meta"]["product"] for r in R["e3_swap"]))
e4 = R["e4_none"]
oot = [r for r in e4 if r["meta"]["oot"]]
ho_ids = {r["id"] for r in ho}
say("   E4 items", len(e4), "in-taxonomy", len(e4) - len(oot), "out-of-taxonomy", len(oot), "(extra held-out", sum(r["id"] in ho_ids for r in oot),
    "+ test", sum(r["id"] not in ho_ids for r in oot), ")", "| options none/other", len(R["e4_none"][0]["options"]), len(R["e4_other"][0]["options"]))
say("   E4 out-of-taxonomy products:", dict(Counter(r["meta"]["product"] for r in oot)))


def load(m, c):
    p = RAW / m / "cfpb" / f"{c}.jsonl"
    if not p.exists():
        return None
    ok = {}
    for r in jl(p):
        if not r.get("error"):
            ok[r["id"]] = r
    recs = [r for r in jl(REC / f"{c}.jsonl") if r["id"] in ok]
    out = {}
    for r in recs:
        pr = ok[r["id"]]["probs"]
        best = max(r["options"], key=lambda o: (pr.get(o, 0.0), -r["options"].index(o)))
        out[r["id"]] = (best, r["gold"], ok[r["id"]])
    return out


MODELS = ["jev", "openai", "pplx_api", "pplx", "clef", "qwen_readout", "gemma_readout"]


def boot(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def mcnemar(a, b):
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m, adj, run = len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


say("\n== E2 paired: flat leaf vs hierarchical (both stages correct) ==")
rows = []
for m in MODELS:
    I, S, F = load(m, "e2_issue"), load(m, "e2_sub_gold"), load(m, "e2_flat")
    ids = sorted(set(I) & set(S) & set(F))
    hier = np.array([I[i][0] == I[i][1] and S[i][0] == S[i][1] for i in ids])
    flat = np.array([F[i][0] == F[i][1] for i in ids])
    d, lo, hi = boot(flat.astype(float) - hier.astype(float))
    rows.append({"model": m, "n_common": len(ids), "flat": flat.mean(), "hier": hier.mean(), "diff": d, "lo": lo, "hi": hi, "p": mcnemar(flat, hier)})
fv = pd.DataFrame(rows)
fv["p_holm"] = holm(fv.p)
fv.to_csv(OUT / "extras_e2_flat_vs_hier.csv", index=False)
say(fv.round(4).to_string(index=False))
F = load("openai", "e2_flat")
nf = len(R["e2_flat"])
say(f"   OpenAI flat accuracy answered {np.mean([v[0] == v[1] for v in F.values()]):.4f} (n={len(F)}); refusals as wrong {sum(v[0] == v[1] for v in F.values()) / nf:.4f} (n={nf})")

say("\n== E2 coherence: same request vs independently asked ==")
for m in ("jev", "openai", "pplx_api", "clef"):
    I, Fl, B = load(m, "e2_issue"), load(m, "e2_flat"), load(m, "e2_both")
    leaf_issue = {r["id"]: r["meta"]["leaf_issue"] for r in R["e2_flat"]}
    ind = {i: leaf_issue[i][Fl[i][0]] == I[i][0] for i in set(I) & set(Fl)}
    same = {}
    for i, (best, gold, raw) in B.items():
        ex = ((raw.get("meta") or {}).get("extra") or {}).get("leaf")
        if isinstance(ex, dict) and ex:
            same[i] = leaf_issue[i][max(ex, key=ex.get)] == best
    common = sorted(set(ind) & set(same))
    a, b = np.array([same[i] for i in common]), np.array([ind[i] for i in common])
    eq_issue = np.mean([B[i][0] == I[i][0] for i in set(B) & set(I)])
    say(f"   {m}: n {len(common)}, coherence independent {b.mean():.4f}, same request {a.mean():.4f}, McNemar p {mcnemar(a, b):.4g}, "
        f"issue answer equal to separate request {eq_issue:.4f}")

say("\n== E4 paired: in-taxonomy accuracy without vs with 'Other' ==")
rows = []
for m in MODELS:
    N, O, NI = load(m, "e4_none"), load(m, "e4_other"), load(m, "e4_noinfo")
    intax = [r["id"] for r in R["e4_none"] if not r["meta"]["oot"]]
    ids = [i for i in intax if i in N and i in O and i in NI]
    a = np.array([N[i][0] == N[i][1] for i in ids])
    b = np.array([O[i][0] == O[i][1] for i in ids])
    c = np.array([NI[i][0] == NI[i][1] for i in ids])
    d, lo, hi = boot(b.astype(float) - a.astype(float))
    rows.append({"model": m, "n": len(ids), "acc_none": a.mean(), "acc_other": b.mean(), "diff_other": d, "lo": lo, "hi": hi,
                 "p_other": mcnemar(b, a), "acc_noinfo": c.mean(), "p_noinfo": mcnemar(c, a)})
e4p = pd.DataFrame(rows)
e4p["p_holm_other"] = holm(e4p.p_other)
e4p["p_holm_noinfo"] = holm(e4p.p_noinfo)
e4p.to_csv(OUT / "extras_e4_paired.csv", index=False)
say(e4p.round(4).to_string(index=False))

say("\n== ModernBERT vs systems (E3 definition wording, same 1,000 items) ==")
MB = load("modernbert", "e3_def")
for m in MODELS:
    D = load(m, "e3_def")
    ids = sorted(set(MB) & set(D))
    a, b = np.array([MB[i][0] == MB[i][1] for i in ids]), np.array([D[i][0] == D[i][1] for i in ids])
    say(f"   {m}: ModernBERT {a.mean():.4f} vs {b.mean():.4f}, McNemar p {mcnemar(a, b):.4g}")
loss = re.findall(r"loss ([\d.]+)", (ROOT / "logs/full_gpu2_modernbert.log").read_text())
say("   ModernBERT logged losses:", loss)

say("\n== E1 Jev repeat noise ==")
for t in ("product", "issue"):
    b1, rep = load("jev", f"e1_{t}_b1"), load("jev", f"e1_{t}_b1rep")
    same_p = np.mean([b1[i][2]["probs"] == rep[i][2]["probs"] for i in b1])
    same_a = np.mean([b1[i][0] == rep[i][0] for i in b1])
    say(f"   {t}: identical probability vectors {same_p:.3f}, identical decisions {same_a:.3f}")

say("\n== E2 requests/tokens ==")
for m in ("jev", "openai", "pplx_api", "qwen_readout", "gemma_readout"):
    t = {c: (np.mean([v[2]["input_tokens"] or 0 for v in load(m, c).values()]) if load(m, c) else float("nan")) for c in ("e2_issue", "e2_sub_gold", "e2_flat", "e2_both")}
    say(f"   {m}: issue {t['e2_issue']:.1f}, sub {t['e2_sub_gold']:.1f}, hier total {t['e2_issue'] + t['e2_sub_gold']:.1f}, flat {t['e2_flat']:.1f}, both {t['e2_both']:.1f}")

(OUT / "extras_report.txt").write_text("\n".join(LINES) + "\n")

say("\n== E1 billed input tokens per request ==")
rows = []
for m in ("jev", "openai", "pplx_api"):
    t = {b: np.mean([v[2]["input_tokens"] for v in load(m, f"e1_product_{b}").values()]) for b in ("b1", "b4", "b8")}
    ti = np.mean([v[2]["input_tokens"] for v in load(m, "e1_issue_b1").values()])
    rows.append({"model": m, "b1_product": t["b1"], "b1_issue": ti, "b4": t["b4"], "b8": t["b8"], "per_added_filler": (t["b8"] - t["b4"]) / 4,
                 "two_separate_b1": t["b1"] + ti})
tk = pd.DataFrame(rows)
tk.to_csv(OUT / "extras_e1_tokens.csv", index=False)
say(tk.round(1).to_string(index=False))
(OUT / "extras_report.txt").write_text("\n".join(LINES) + "\n")

from scipy.stats import mannwhitneyu
say("\n== E1 TV above noise, tie-aware Mann-Whitney (TV rounded to 1e-9; Jev's 2-decimal probabilities create exact ties) ==")
rows = []
for m in ("jev", "pplx_api", "openai", "clef"):
    for t in ("product", "issue"):
        def P(c):
            recs = [r for r in jl(REC / f"{c}.jsonl")]
            ok = {}
            for r in jl(RAW / m / "cfpb" / f"{c}.jsonl"):
                if not r.get("error"):
                    ok[r["id"]] = r
            opts = recs[0]["options"]
            A = np.array([[ok[r["id"]]["probs"].get(o, 0.0) for o in opts] for r in recs], float)
            A = A / np.clip(A.sum(1, keepdims=True), 1e-12, None)
            return {r["id"]: A[k] for k, r in enumerate(recs)}
        b1, rep = P(f"e1_{t}_b1"), P(f"e1_{t}_b1rep")
        ids = sorted(b1)
        noise = np.round([0.5 * np.abs(b1[i] - rep[i]).sum() for i in ids], 9)
        for b in ("b4", "b8", "b8last"):
            d = P(f"e1_{t}_{b}")
            tv = np.round([0.5 * np.abs(d[i] - b1[i]).sum() for i in ids], 9)
            rows.append({"model": m, "target": t, "bundle": b, "p_tie_aware": float(mannwhitneyu(tv, noise, alternative="greater").pvalue)})
mw = pd.DataFrame(rows)
mw.to_csv(OUT / "extras_e1_mw.csv", index=False)
say(mw.round(4).to_string(index=False))
(OUT / "extras_report.txt").write_text("\n".join(LINES) + "\n")
