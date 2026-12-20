from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import stats as S
from .config import API_PROVIDERS, GPU_HOUR_USD, RECORDS_DIR, ROUND1_RECORDS_DIR, TOST_MARGIN, results_dir
from .config_round1 import CLINC, HOLDOUTS, SWAP_PAIRS, round1_conditions_for
from .records import slug
from .records_round1 import CLINC_ABSTAIN
from .utils import get_logger, iter_jsonl, latest_ok, read_jsonl

log = get_logger("analyze_round1")
SYSTEMS = ["jev", "pplx_api", "openai", "clef", "pplx", "qwen_readout", "gemma_readout"]
AB = {"none": None, "other": "other", "noinfo": "not_enough_info"}


def load(run, model, task, cond, records_dir=ROUND1_RECORDS_DIR):
    rp, pp = records_dir / task / f"{cond}.jsonl", results_dir(run) / "raw" / model / task / f"{cond}.jsonl"
    if not rp.exists() or not pp.exists():
        return None
    preds = latest_ok(pp)
    n_err = len({r["id"] for r in iter_jsonl(pp) if r.get("error")} - set(preds))
    recs = [r for r in read_jsonl(rp) if r["id"] in preds]
    if not recs:
        return None
    opts = list(dict.fromkeys(o for r in recs for o in r["options"]))
    P = np.array([[preds[r["id"]]["probs"].get(o, 0.0) for o in opts] for r in recs], float)
    P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    y = np.array([opts.index(r["gold"]) if r["gold"] in opts else -1 for r in recs])
    return {"recs": recs, "preds": preds, "opts": opts, "P": P, "y": y, "n_err": n_err, "ids": [r["id"] for r in recs],
            "pos": {r["id"]: k for k, r in enumerate(recs)}}


def correct(d, ids):
    return np.array([d["P"][d["pos"][i]].argmax() == d["y"][d["pos"][i]] for i in ids])


def pred_opt(d, i):
    return d["opts"][d["P"][d["pos"][i]].argmax()]


def common(*ds):
    s = set(ds[0]["ids"])
    for d in ds[1:]:
        s &= set(d["ids"])
    return sorted(s)


def tv(a, b, ids):
    return np.round([0.5 * np.abs(a["P"][a["pos"][i]] - b["P"][b["pos"][i]]).sum() for i in ids], 9)


def wilcoxon_greater(x, noise):
    from scipy.stats import wilcoxon
    d = np.asarray(x) - np.asarray(noise)
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(x, noise, alternative="greater", zero_method="wilcox").pvalue)


def auroc(scores, pos):
    from scipy.stats import rankdata
    pos = np.asarray(pos, bool)
    if pos.all() or not pos.any():
        return float("nan")
    r = rankdata(scores)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def recall_at_false(scores, pos, fa):
    s, pos = np.asarray(scores), np.asarray(pos, bool)
    neg = s[~pos]
    for t in np.concatenate([[-np.inf], np.unique(neg)]):
        if np.mean(neg > t) <= fa:
            return float(np.mean(s[pos] > t)), float(np.mean(neg > t))
    return 0.0, 0.0


def diff_row(ca, cb, n_boot):
    d, lo, hi = S.bootstrap_diff_ci(ca, cb, n_boot=n_boot)
    return {"diff": d, "lo": lo, "hi": hi, "p_mcnemar": S.mcnemar_exact(ca, cb)}


def drift_table(run):
    out = []
    for m in ("jev", "pplx_api", "openai", "clef"):
        for t in ("product", "issue"):
            a = load(run, m, "cfpb", f"e1_{t}_b1")
            b = load("main", m, "cfpb", f"e1_{t}_b1", RECORDS_DIR)
            if a is None or b is None:
                continue
            ids = common(a, b)
            same = np.mean([a["preds"][i]["probs"] == b["preds"][i]["probs"] for i in ids])
            agree = np.mean([pred_opt(a, i) == pred_opt(b, i) for i in ids])
            models = sorted({str((a["preds"][i].get("meta") or {}).get("model_returned")) for i in ids})
            out.append({"model": m, "target": t, "n": len(ids), "decision_agreement": agree, "identical_probs": same,
                        "acc_round1": correct(a, ids).mean(), "acc_main": correct(b, ids).mean(),
                        "tv_mean": tv(a, b, ids).mean(), "models_returned": ";".join(models)})
    return out


def perm_table(run, n_boot):
    out = []
    for m in ("jev", "pplx_api", "openai", "clef"):
        for t in ("product", "issue"):
            b1, rep = load(run, m, "cfpb", f"e1_{t}_b1"), load(run, m, "cfpb", f"e1_{t}_b1rep")
            if b1 is None:
                continue
            ds = {b: load(run, m, "cfpb", f"e1_{t}_{b}") for b in ("b8", "b8perm1", "b8perm2", "b1rep")}
            noise_ids = common(b1, rep) if rep is not None else []
            noise = dict(zip(noise_ids, tv(b1, rep, noise_ids))) if rep is not None else {}
            for b, d in ds.items():
                if d is None:
                    continue
                ids = common(b1, d)
                cb, cd = correct(b1, ids), correct(d, ids)
                diff, lo, hi = S.bootstrap_diff_ci(cd, cb, n_boot=n_boot)
                _, lo90, hi90 = S.bootstrap_diff_ci(cd, cb, n_boot=n_boot, level=0.90)
                x = tv(b1, d, ids)
                row = {"model": m, "target": t, "bundle": b, "n": len(ids), "acc_b1": cb.mean(), "acc": cd.mean(),
                       "acc_diff": diff, "lo": lo, "hi": hi, "equivalent_2pp": S.tost_equivalent(lo90, hi90, TOST_MARGIN),
                       "flip_rate": float(np.mean([pred_opt(b1, i) != pred_opt(d, i) for i in ids])),
                       "tv_mean": x.mean(), "noise_tv_mean": float(np.mean(list(noise.values()))) if noise else np.nan}
                if noise and b != "b1rep":
                    k = [j for j, i in enumerate(ids) if i in noise]
                    row["p_wilcoxon_tv_above_noise"] = wilcoxon_greater(x[k], [noise[ids[j]] for j in k])
                out.append(row)
            p1, p2 = ds.get("b8perm1"), ds.get("b8perm2")
            if p1 is not None and p2 is not None:
                ids = common(p1, p2)
                out.append({"model": m, "target": t, "bundle": "perm1_vs_perm2", "n": len(ids),
                            "flip_rate": float(np.mean([pred_opt(p1, i) != pred_opt(p2, i) for i in ids])),
                            "tv_mean": tv(p1, p2, ids).mean()})
    return out


def e4r_table(run):
    out = []
    for m in SYSTEMS:
        for h in HOLDOUTS:
            none = load(run, m, "cfpb", f"e4{h}_none")
            for c, key in AB.items():
                d = load(run, m, "cfpb", f"e4{h}_{c}")
                if d is None:
                    continue
                oot = np.array([r["meta"]["oot"] for r in d["recs"]])
                pred = d["P"].argmax(1)
                row = {"model": m, "holdout": h, "condition": c, "n_in": int((~oot).sum()), "n_oot": int(oot.sum()),
                       "in_taxonomy_acc": float(np.mean(pred[~oot] == d["y"][~oot]))}
                if key:
                    k = d["opts"].index(key)
                    score = d["P"][:, k]
                    row.update({"false_abstain": float(np.mean(pred[~oot] == k)), "oot_recall": float(np.mean(pred[oot] == k))})
                else:
                    score = 1 - d["P"].max(1)
                row["auroc"] = auroc(score, oot)
                for fa in (0.01, 0.05):
                    row[f"recall_at_fa{int(fa * 100)}"], row[f"fa_realised_{int(fa * 100)}"] = recall_at_false(score, oot, fa)
                if key and none is not None:
                    ids = [i for i in common(none, d) if not none["recs"][none["pos"][i]]["meta"]["oot"]]
                    row["p_mcnemar_intax_vs_none"] = S.mcnemar_exact(correct(d, ids), correct(none, ids))
                out.append(row)
    return out


def e3r_table(run):
    out = []
    for m in SYSTEMS:
        ref = load(run, m, "cfpb", "e3r_def")
        if ref is None:
            continue
        for key, (pa, pb) in SWAP_PAIRS.items():
            sw = load(run, m, "cfpb", f"e3r_swap_{key}")
            if sw is None:
                continue
            ids = common(sw, ref)
            other = {slug(pa): slug(pb), slug(pb): slug(pa)}
            gold = {i: sw["recs"][sw["pos"][i]]["gold"] for i in ids}
            out.append({"model": m, "pair": key, "n": len(ids), "acc_def": correct(ref, ids).mean(),
                        "acc_swapped": correct(sw, ids).mean(),
                        "steered_to_swapped_label": float(np.mean([pred_opt(sw, i) == other[gold[i]] for i in ids]))})
    return out


def e5_table(run, n_boot):
    out = []
    for m in SYSTEMS:
        pr, iss, sub, flat = (load(run, m, "cfpb", c) for c in ("e5_product", "e5_issue_gp", "e5_sub_gi", "e5_flat"))
        if pr is None or iss is None or flat is None:
            continue
        sub_ids = {r["id"] for r in read_jsonl(ROUND1_RECORDS_DIR / "cfpb" / "e5_sub_gi.jsonl")}
        ids = [i for i in common(pr, iss, flat) if i not in sub_ids or (sub is not None and i in sub["pos"])]
        c_sub = np.array([correct(sub, [i])[0] if i in sub_ids else True for i in ids])
        hier = correct(pr, ids) & correct(iss, ids) & c_sub
        fl = correct(flat, ids)
        leaf_meta = flat["recs"][0]["meta"]["leaf_meta"]
        coh = np.mean([leaf_meta[pred_opt(flat, i)][0] == pred_opt(pr, i) for i in ids])
        out.append({"model": m, "n": len(ids), "product_acc": correct(pr, ids).mean(), "issue_given_product_acc": correct(iss, ids).mean(),
                    "sub_given_issue_acc": float(np.mean([c for i, c in zip(ids, c_sub) if i in sub_ids])),
                    "hierarchical_acc": hier.mean(), "flat_acc": fl.mean(), "n_leaves": len(flat["opts"]),
                    "coherence_flat_product": coh, **diff_row(fl, hier, n_boot)})
    return out


def clinc_table(run, n_boot):
    out = []
    for m in SYSTEMS:
        dom, intent, none = (load(run, m, "clinc", c) for c in ("c2_domain", "c2_intent_gd", "c4_none"))
        row = {"model": m}
        if dom is not None and intent is not None and none is not None:
            ins = [i for i in common(dom, intent, none) if not none["recs"][none["pos"][i]]["meta"]["oot"]]
            hier, fl = correct(dom, ins) & correct(intent, ins), correct(none, ins)
            row.update({"n_in": len(ins), "domain_acc": correct(dom, ins).mean(), "intent_given_domain_acc": correct(intent, ins).mean(),
                        "hierarchical_acc": hier.mean(), "flat_acc": fl.mean(), **diff_row(fl, hier, n_boot)})
        for c, key in AB.items():
            d = load(run, m, "clinc", f"c4_{c}")
            if d is None:
                continue
            oot = np.array([r["meta"]["oot"] for r in d["recs"]])
            pred = d["P"].argmax(1)
            row[f"{c}_in_acc"] = float(np.mean(pred[~oot] == d["y"][~oot]))
            if key:
                k = d["opts"].index(key)
                score = d["P"][:, k]
                row[f"{c}_recall"], row[f"{c}_false"] = float(np.mean(pred[oot] == k)), float(np.mean(pred[~oot] == k))
            else:
                score = 1 - d["P"].max(1)
            row[f"{c}_auroc"] = auroc(score, oot)
            row[f"{c}_recall_at_fa5"], _ = recall_at_false(score, oot, 0.05)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="round1")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    run = a.run_name
    out_t = results_dir(run) / "tables"
    out_t.mkdir(parents=True, exist_ok=True)
    cov, eff = [], []
    for m in SYSTEMS:
        for task in ("cfpb", "clinc"):
            for c in round1_conditions_for(task, m):
                d = load(run, m, task, c)
                n_rec = len(read_jsonl(ROUND1_RECORDS_DIR / task / f"{c}.jsonl"))
                cov.append({"model": m, "task": task, "condition": c, "records": n_rec,
                            "answered": len(d["ids"]) if d else 0, "unresolved_errors": d["n_err"] if d else np.nan})
                if d:
                    rows = list(d["preds"].values())
                    tok = np.mean([r["input_tokens"] or 0 for r in rows])
                    lat = np.mean([r["latency_s"] or 0 for r in rows])
                    usd = tok * API_PROVIDERS[m]["usd_per_m_input"] / 1e6 if m in API_PROVIDERS else lat * GPU_HOUR_USD / 3600
                    eff.append({"model": m, "task": task, "condition": c, "input_tokens_mean": tok, "latency_mean_s": lat,
                                "usd_per_1k": usd * 1000})
    tables = {"coverage": cov, "efficiency": eff, "drift": drift_table(run), "perm": perm_table(run, a.n_boot),
              "e4r": e4r_table(run), "e3r": e3r_table(run), "e5": e5_table(run, a.n_boot), "clinc": clinc_table(run, a.n_boot)}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out_t / f"{name}.csv", index=False)
        log.info("%s: %d rows", name, len(rows))
    log.info("tables written to %s", out_t)


if __name__ == "__main__":
    main()
