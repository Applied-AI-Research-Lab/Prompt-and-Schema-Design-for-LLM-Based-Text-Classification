from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter

from .config import EXTERNAL_DIR, ROUND1_TASKS_DIR, SEED, TASKS_DIR
from .config_round1 import HOLDOUTS, N_CLINC_OOS, N_CLINC_PER_DOMAIN, N_E4_OOT
from .utils import get_logger, read_jsonl, write_jsonl

log = get_logger("data_round1")


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def check_frozen() -> dict:
    man = json.loads((TASKS_DIR / "manifest.json").read_text())
    h = sha(TASKS_DIR / "cfpb" / "test.jsonl")
    if h != man["sha256_test"]:
        raise SystemExit(f"test.jsonl changed: {h} != {man['sha256_test']}")
    return {"sha256_test": h}


def cfpb_extra(skip_pool: bool) -> list[dict]:
    d = TASKS_DIR / "cfpb"
    test, train, held = read_jsonl(d / "test.jsonl"), read_jsonl(d / "train.jsonl"), read_jsonl(d / "heldout.jsonl")
    used_ids = {r["id"] for r in test + train + held}
    used_txt = {norm(r["text"]) for r in test + train + held}
    if skip_pool:
        log.warning("--skip-pool: no further out-of-taxonomy complaints (preflight only)")
        return []
    from .config import NARRATIVE_CHARS
    from .data import load
    df = load(None)
    out = []
    n_test = Counter(r["product"] for r in test)
    for h, prods in HOLDOUTS.items():
        for p in prods:
            need = max(0, N_E4_OOT - n_test[p])
            cand = [r for r in df[df["product"] == p].itertuples()
                    if f"cfpb-{r.complaint_id}" not in used_ids and norm(r.complaint_what_happened[:NARRATIVE_CHARS]) not in used_txt]
            cand.sort(key=lambda r: r.complaint_id)
            pick = random.Random(f"{SEED}-{h}-{p}").sample(cand, min(need, len(cand)))
            for r in sorted(pick, key=lambda r: r.complaint_id):
                out.append({"id": f"cfpb-{r.complaint_id}", "date": r.date_received[:10], "product": r.product,
                            "sub_product": r.sub_product, "issue": r.issue, "sub_issue": r.sub_issue,
                            "text": r.complaint_what_happened[:NARRATIVE_CHARS], "split": f"oot_extra_{h}"})
            log.info("%s %s: %d test + %d further (pool %d)", h, p, n_test[p], len(pick), len(cand))
    return out


def clinc() -> dict:
    src, dom = EXTERNAL_DIR / "clinc" / "data_full.json", EXTERNAL_DIR / "clinc" / "domains.json"
    data, domains = json.loads(src.read_text()), json.loads(dom.read_text())
    intent_domain = {i: d for d, ints in domains.items() for i in ints}
    test = [{"text": t, "intent": i} for t, i in data["test"]]
    if set(intent_domain) != {r["intent"] for r in test}:
        raise SystemExit("domains.json does not match the test intents")
    rng = random.Random(f"{SEED}-clinc")
    ins = []
    for d in sorted(domains):
        pool = [r for r in test if intent_domain[r["intent"]] == d]
        ins += [{**r, "domain": d} for r in rng.sample(pool, N_CLINC_PER_DOMAIN)]
    oos = rng.sample([{"text": t, "intent": "oos", "domain": "oos"} for t, _ in data["oos_test"]], N_CLINC_OOS)
    ins = [{"id": f"clinc-in-{k:04d}", **r} for k, r in enumerate(ins)]
    oos = [{"id": f"clinc-oos-{k:04d}", **r} for k, r in enumerate(oos)]
    out = ROUND1_TASKS_DIR / "clinc"
    write_jsonl(out / "inscope.jsonl", ins)
    write_jsonl(out / "oos.jsonl", oos)
    (out / "domains.json").write_text(json.dumps(domains, indent=1))
    log.info("CLINC150: %d in-scope (%d intents), %d out-of-scope", len(ins), len({r['intent'] for r in ins}), len(oos))
    return {"clinc_source_sha256": {"data_full.json": sha(src), "domains.json": sha(dom)},
            "clinc_inscope": len(ins), "clinc_oos": len(oos), "clinc_intents_in_sample": len({r["intent"] for r in ins})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pool", action="store_true")
    a = ap.parse_args()
    man = check_frozen()
    extra = cfpb_extra(a.skip_pool)
    write_jsonl(ROUND1_TASKS_DIR / "cfpb" / "oot_extra.jsonl", extra)
    man.update({"oot_extra": dict(Counter(r["split"] + " " + r["product"] for r in extra)), "skip_pool": a.skip_pool})
    man.update(clinc())
    man["sha256_oot_extra"] = sha(ROUND1_TASKS_DIR / "cfpb" / "oot_extra.jsonl")
    (ROUND1_TASKS_DIR / "manifest_round1.json").write_text(json.dumps(man, indent=1))
    log.info("manifest: %s", man)


if __name__ == "__main__":
    main()
