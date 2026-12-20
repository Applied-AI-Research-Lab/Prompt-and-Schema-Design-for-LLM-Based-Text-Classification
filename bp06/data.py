from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict

from .config import (DATE_MAX, DATE_MIN, HELDOUT_PRODUCTS, MIRROR, N_E4_HELDOUT, N_TEST, NARRATIVE_CHARS, SEED,
                     TASKS_DIR, TRAIN_POOL)
from .utils import get_logger, write_jsonl

log = get_logger("data")

PRODUCTS_2023 = [
    "Checking or savings account", "Credit card", "Credit reporting or other personal consumer reports",
    "Debt collection", "Debt or credit management", "Money transfer, virtual currency, or money service",
    "Mortgage", "Payday loan, title loan, personal loan, or advance loan", "Prepaid card", "Student loan",
    "Vehicle loan or lease",
]
COLS = ["complaint_id", "date_received", "product", "sub_product", "issue", "sub_issue", "complaint_what_happened"]


def load(n_shards: int | None):
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    files = sorted(f for f in list_repo_files(MIRROR, repo_type="dataset") if f.endswith(".parquet"))
    files = files[-n_shards:] if n_shards else files
    parts = []
    for f in files:
        t = pq.read_table(hf_hub_download(MIRROR, f, repo_type="dataset"), columns=COLS).to_pandas()
        t = t[(t.date_received >= DATE_MIN) & (t.date_received <= DATE_MAX + "T23:59:59")]
        t = t[t.complaint_what_happened.fillna("").str.strip().str.len() > 50]
        parts.append(t[t["product"].isin(PRODUCTS_2023)])
        log.info("%s: kept %d", f, len(parts[-1]))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("complaint_id")
    norm = df.complaint_what_happened.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    n0 = len(df)
    df = df.assign(_norm=norm).sort_values(["date_received", "complaint_id"]).drop_duplicates("_norm").drop(columns="_norm")
    log.info("identical narratives removed: %d of %d", n0 - len(df), n0)
    for c in ["sub_product", "issue", "sub_issue"]:
        df[c] = df[c].fillna("").astype(str)
    return df


def stratified_sample(df, n, rng_seed):
    rng = random.Random(rng_seed)
    by = df.groupby("product").indices
    total = len(df)
    quota = {p: max(60, round(n * len(ix) / total)) for p, ix in by.items()}
    scale = n / sum(quota.values())
    out = []
    for p, ix in by.items():
        k = min(len(ix), max(60, round(quota[p] * scale)))
        out += rng.sample(list(ix), k)
    return df.iloc[sorted(out)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    args = ap.parse_args()
    df = load(args.shards)
    test = stratified_sample(df, args.n_test, SEED)
    rest = df.drop(test.index)
    ho = rest[rest["product"].isin(HELDOUT_PRODUCTS)]
    heldout = ho.sample(n=min(N_E4_HELDOUT, len(ho)), random_state=SEED)
    rest = rest.drop(heldout.index)
    train = rest.sample(n=min(TRAIN_POOL, len(rest)), random_state=SEED)

    def rows(d, part):
        return [{"id": f"cfpb-{r.complaint_id}", "date": r.date_received[:10], "product": r.product,
                 "sub_product": r.sub_product, "issue": r.issue, "sub_issue": r.sub_issue,
                 "text": r.complaint_what_happened[:NARRATIVE_CHARS], "split": part} for r in d.itertuples()]

    d = TASKS_DIR / "cfpb"
    write_jsonl(d / "test.jsonl", rows(test, "test"))
    write_jsonl(d / "train.jsonl", rows(train, "train"))
    write_jsonl(d / "heldout.jsonl", rows(heldout, "heldout"))
    tax = defaultdict(lambda: defaultdict(set))
    for r in df.itertuples():
        tax[r.product][r.issue].add(r.sub_issue)
    taxonomy = {p: {i: sorted(s for s in subs if s) for i, subs in issues.items()} for p, issues in tax.items()}
    (d / "taxonomy.json").write_text(json.dumps(taxonomy, indent=1))
    manifest = {"source": f"{MIRROR} (archived CFPB snapshot; CFPB data public domain)", "window": [DATE_MIN, DATE_MAX],
                "pool_after_filters": len(df), "n_test": len(test), "n_train": len(train), "n_heldout_extra": len(heldout),
                "test_products": Counter(test["product"]), "sha256_test": hashlib.sha256((d / "test.jsonl").read_bytes()).hexdigest()}
    (TASKS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, default=dict))
    log.info("pool %d -> test %d, train %d; products in test: %s", len(df), len(test), len(train),
             dict(Counter(test["product"]).most_common()))


if __name__ == "__main__":
    main()
