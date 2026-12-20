from __future__ import annotations

import argparse
import json

from .config import ROUND1_RECORDS_DIR, results_dir
from .config_round1 import API_SYSTEMS, GPU_SYSTEMS, round1_conditions_for
from .utils import iter_jsonl, read_jsonl


def state(path, need):
    ok, err = set(), {}
    if path.exists():
        for r in iter_jsonl(path):
            if r.get("error"):
                err[r["id"]] = r["error"]
            else:
                ok.add(r["id"])
    ok &= need
    err = {i: e for i, e in err.items() if i in need and i not in ok}
    return ok, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="round1")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    raw = results_dir(a.run_name) / "raw"
    bad, rejected, api = [], [], {}
    for m in GPU_SYSTEMS + API_SYSTEMS:
        n = n_ok = 0
        models = set()
        for task in ("cfpb", "clinc"):
            for c in round1_conditions_for(task, m):
                need = {r["id"] for r in read_jsonl(ROUND1_RECORDS_DIR / task / f"{c}.jsonl")[: a.limit]}
                ok, err = state(raw / m / task / f"{c}.jsonl", need)
                n, n_ok = n + len(need), n_ok + len(ok)
                if m in API_SYSTEMS:
                    p = raw / m / task / f"{c}.jsonl"
                    if p.exists():
                        models |= {str((r.get("meta") or {}).get("model_returned")) for r in iter_jsonl(p) if not r.get("error")}
                    continue
                missing = need - ok - set(err)
                if missing:
                    bad.append(f"{m}/{task}/{c}: {len(ok)}/{len(need)} answered, {len(missing)} without any row")
                if err:
                    rejected.append(f"{m}/{task}/{c}: {len(err)} rejected, e.g. {next(iter(err.values()))[:120]}")
        if m in API_SYSTEMS:
            api[m] = {"expected": n, "answered": n_ok, "complete": n == n_ok, "models_returned": sorted(models)}
    (results_dir(a.run_name) / "api_status.json").write_text(json.dumps(api, indent=1))
    print("API", json.dumps(api))
    for b in rejected[:40]:
        print("REJECTED", b)
    for b in bad[:40]:
        print("MISSING", b)
    print(f"CHECK {a.run_name}: {'COMPLETE' if not bad else str(len(bad)) + ' files incomplete'}")
    raise SystemExit(2 if bad else 0)


if __name__ == "__main__":
    main()
