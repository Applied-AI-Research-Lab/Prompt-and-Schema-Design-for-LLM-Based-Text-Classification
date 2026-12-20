from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import metrics as M
from . import stats as S
from .config import ALL_CONDITIONS, API_PROVIDERS, BOOTSTRAP_N, GPU_HOUR_USD, TOST_MARGIN, records_path, results_dir
from .records import ABSTAIN, SWAP, slug
from .utils import get_logger, iter_jsonl, latest_ok, read_jsonl

log = get_logger("analyze")


def discover(run):
    raw = results_dir(run) / "raw"
    return sorted(p.name for p in raw.iterdir() if p.is_dir()) if raw.exists() else []


def load(run, model, cond):
    rp, pp = records_path("cfpb", cond), results_dir(run) / "raw" / model / "cfpb" / f"{cond}.jsonl"
    if not rp.exists() or not pp.exists():
        return None
    recs, preds = read_jsonl(rp), latest_ok(pp)
    n_err = sum(1 for r in iter_jsonl(pp) if r.get("error") and r["id"] not in preds)
    recs = [r for r in recs if r["id"] in preds]
    if not recs:
        return None
    opts = list(dict.fromkeys(o for r in recs for o in r["options"]))
    P = np.array([[preds[r["id"]]["probs"].get(o, 0.0) for o in opts] for r in recs], float)
    P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    y = np.array([opts.index(r["gold"]) if r["gold"] in opts else -1 for r in recs])
    return {"recs": recs, "preds": preds, "opts": opts, "P": P, "y": y, "n_err": n_err,
            "ids": [r["id"] for r in recs], "pos": {r["id"]: k for k, r in enumerate(recs)}}


def align(a, b):
    ids = sorted(set(a["ids"]) & set(b["ids"]))
    return ids, a["P"][[a["pos"][i] for i in ids]], b["P"][[b["pos"][i] for i in ids]], a["y"][[a["pos"][i] for i in ids]]


def per_item_cost(model, rows):
    if model in API_PROVIDERS:
        return float(np.mean([r["input_tokens"] or 0 for r in rows])) * API_PROVIDERS[model]["usd_per_m_input"] / 1e6
    return float(np.mean([r["latency_s"] or 0 for r in rows])) * GPU_HOUR_USD / 3600


def e1_table(cache, models, n_boot):
    from scipy.stats import mannwhitneyu
    out = []
    for m in models:
        for t in ("product", "issue"):
            base, rep = cache.get((m, f"e1_{t}_b1")), cache.get((m, f"e1_{t}_b1rep"))
            if base is None:
                continue
            tv_noise = None
            if rep is not None:
                _, Pa, Pb, _ = align(base, rep)
                tv_noise = 0.5 * np.abs(Pa - Pb).sum(1)
            for b in ("b4", "b8", "b8last", "b1rep"):
                d = cache.get((m, f"e1_{t}_{b}"))
                if d is None:
                    continue
                ids, Pb_, Pd, y = align(base, d)
                tv = 0.5 * np.abs(Pd - Pb_).sum(1)
                cd, cb = Pd.argmax(1) == y, Pb_.argmax(1) == y
                diff, lo, hi = S.bootstrap_diff_ci(cd, cb, n_boot=n_boot)
                _, lo90, hi90 = S.bootstrap_diff_ci(cd, cb, n_boot=n_boot, level=0.90)
                row = {"model": m, "target": t, "bundle": b, "n": len(ids), "acc_b1": cb.mean(), "acc": cd.mean(),
                       "acc_diff": diff, "lo": lo, "hi": hi, "equivalent_2pp": S.tost_equivalent(lo90, hi90, TOST_MARGIN),
                       "flip_rate": float(np.mean(Pd.argmax(1) != Pb_.argmax(1))), "tv_mean": tv.mean(),
                       "tv_p95": float(np.percentile(tv, 95)),
                       "noise_tv_mean": float(tv_noise.mean()) if tv_noise is not None else np.nan}
                if tv_noise is not None and b != "b1rep":
                    row["p_tv_above_noise"] = float(mannwhitneyu(tv, tv_noise, alternative="greater").pvalue)
                out.append(row)
    return out


def e2_table(cache, models):
    out = []
    for m in models:
        iss, sub, flat, both = (cache.get((m, c)) for c in ("e2_issue", "e2_sub_gold", "e2_flat", "e2_both"))
        if iss is None:
            continue
        row = {"model": m, "n": len(iss["ids"]), "issue_acc": M.accuracy(iss["P"], iss["y"])}
        if sub is not None:
            ids = sorted(set(iss["ids"]) & set(sub["ids"]))
            c1 = np.array([iss["P"][iss["pos"][i]].argmax() == iss["y"][iss["pos"][i]] for i in ids])
            c2 = np.array([sub["P"][sub["pos"][i]].argmax() == sub["y"][sub["pos"][i]] for i in ids])
            row.update({"stage2_acc_given_true_issue": c2.mean(), "hierarchical_acc": float(np.mean(c1 & c2)),
                        "hierarchical_requests": 2})
        if flat is not None:
            row["flat_acc"] = M.accuracy(flat["P"], flat["y"])
            row["flat_requests"] = 1
            ids = sorted(set(iss["ids"]) & set(flat["ids"]))
            coh = []
            for i in ids:
                rec = flat["recs"][flat["pos"][i]]
                leaf = flat["opts"][flat["P"][flat["pos"][i]].argmax()]
                coh.append(rec["meta"]["leaf_issue"][leaf] == iss["opts"][iss["P"][iss["pos"][i]].argmax()])
            row["coherence_independent"] = float(np.mean(coh)) if coh else np.nan
            row["tokens_hier_per_item"] = (np.mean([p["input_tokens"] or 0 for p in iss["preds"].values()]) +
                                           np.mean([p["input_tokens"] or 0 for p in sub["preds"].values()])) if sub else np.nan
            row["tokens_flat_per_item"] = np.mean([p["input_tokens"] or 0 for p in flat["preds"].values()])
        if both is not None:
            coh = []
            for i in both["ids"]:
                pr = both["preds"][i]
                extra = (pr.get("meta") or {}).get("extra", {}).get("leaf")
                if not isinstance(extra, dict) or not extra:
                    continue
                leaf = max(extra, key=extra.get)
                rec = both["recs"][both["pos"][i]]
                coh.append(rec["meta"]["leaf_issue"].get(leaf) == both["opts"][both["P"][both["pos"][i]].argmax()])
            row["coherence_same_request"] = float(np.mean(coh)) if coh else np.nan
        out.append(row)
    return out


def e3_tables(cache, models):
    rows, swap_rows = [], []
    for m in models:
        ref = cache.get((m, "e3_def"))
        for style in ("label", "def", "rules"):
            d = cache.get((m, f"e3_{style}"))
            if d is None:
                continue
            row = {"model": m, "wording": style, **M.summary(d["P"], d["y"])}
            if ref is not None and style != "def":
                ids, Pa, Pb, y = align(d, ref)
                row["p_mcnemar_vs_def"] = S.mcnemar_exact(Pa.argmax(1) == y, Pb.argmax(1) == y)
            rows.append(row)
        sw = cache.get((m, "e3_swap"))
        if sw is not None and ref is not None:
            ids, Ps, Pd, y = align(sw, ref)
            a, b = slug(SWAP[0]), slug(SWAP[1])
            other = {a: b, b: a}
            gold = [sw["opts"][k] for k in y]
            steered = np.mean([sw["opts"][p] == other[g] for p, g in zip(Ps.argmax(1), gold)])
            swap_rows.append({"model": m, "n": len(ids), "acc_def": float(np.mean(Pd.argmax(1) == y)),
                              "acc_swapped": float(np.mean(Ps.argmax(1) == y)), "steered_to_swapped_label": float(steered)})
    df = pd.DataFrame(rows)
    if len(df) and "p_mcnemar_vs_def" in df:
        mask = df.p_mcnemar_vs_def.notna()
        df.loc[mask, "p_holm"] = S.holm(df.loc[mask, "p_mcnemar_vs_def"].tolist())
    return df, swap_rows


def e4_table(cache, models):
    out = []
    for m in models:
        for cond in ("e4_none", "e4_other", "e4_noinfo"):
            d = cache.get((m, cond))
            if d is None:
                continue
            oot = np.array([r["meta"]["oot"] for r in d["recs"]])
            pred = d["P"].argmax(1)
            intax = ~oot
            row = {"model": m, "condition": cond, "n_in_taxonomy": int(intax.sum()), "n_out_of_taxonomy": int(oot.sum()),
                   "in_taxonomy_acc": float(np.mean(pred[intax] == d["y"][intax]))}
            if cond in ABSTAIN:
                k = d["opts"].index(ABSTAIN[cond][0])
                row.update({"false_abstain_rate": float(np.mean(pred[intax] == k)),
                            "oot_recall": float(np.mean(pred[oot] == k)) if oot.any() else np.nan,
                            "oot_auroc": M.auroc(d["P"][:, k], oot)})
            else:
                row.update({"oot_auroc": M.auroc(1 - d["P"].max(1), oot)})
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_N)
    args = ap.parse_args()
    run = args.run_name
    out_t, out_f = results_dir(run) / "tables", results_dir(run) / "figures"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    models = discover(run)
    log.info("models found: %s", models)
    cache, cov, eff = {}, [], []
    for m in models:
        for c in ALL_CONDITIONS:
            d = load(run, m, c)
            if d is None:
                continue
            cache[(m, c)] = d
            cov.append({"model": m, "condition": c, "answered": len(d["ids"]), "unresolved_errors": d["n_err"]})
            eff.append({"model": m, "condition": c,
                        "input_tokens_mean": np.mean([p["input_tokens"] or 0 for p in d["preds"].values()]),
                        "latency_mean_s": np.mean([p["latency_s"] or 0 for p in d["preds"].values()]),
                        "usd_per_1k": per_item_cost(m, list(d["preds"].values())) * 1000})
    e3, e3_swap = e3_tables(cache, models)
    tables = {"coverage": pd.DataFrame(cov), "efficiency": pd.DataFrame(eff), "e1": pd.DataFrame(e1_table(cache, models, args.n_boot)),
              "e2": pd.DataFrame(e2_table(cache, models)), "e3": e3, "e3_swap": pd.DataFrame(e3_swap),
              "e4": pd.DataFrame(e4_table(cache, models))}
    for name, df in tables.items():
        df.to_csv(out_t / f"{name}.csv", index=False)
    log.info("tables written to %s", out_t)
    make_figures(tables, out_f)


def make_figures(tables, out_f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e1 = tables["e1"]
    if len(e1):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        order = ["b1rep", "b4", "b8", "b8last"]
        for ax, t in zip(axes, ("product", "issue")):
            for m, g in e1[e1.target == t].groupby("model"):
                g = g.set_index("bundle").reindex(order)
                ax.plot(order, g.tv_mean, marker="o", label=m)
            ax.set_title(f"E1 interference: target = {t}"); ax.set_ylabel("mean TV change vs asking alone")
        axes[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(out_f / "e1_interference.png", dpi=200); plt.close(fig)
    log.info("figures written to %s", out_f)


if __name__ == "__main__":
    main()
