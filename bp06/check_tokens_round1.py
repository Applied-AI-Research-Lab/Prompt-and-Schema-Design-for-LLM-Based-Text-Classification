from __future__ import annotations

import json

import numpy as np

from .config import HF_MODELS, ROUND1_RECORDS_DIR, VLLM_MAX_MODEL_LEN
from .config_round1 import CFPB_ALL, CLINC
from .prompts import READOUT_PREFILL, readout_user_prompt


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_MODELS["qwen"])
    rep, fail = {}, False
    for task, conds in (("cfpb", CFPB_ALL), ("clinc", CLINC)):
        for c in conds:
            recs = [json.loads(x) for x in open(ROUND1_RECORDS_DIR / task / f"{c}.jsonl")]
            ro = [len(tok.apply_chat_template([{"role": "user", "content": readout_user_prompt(r)}], tokenize=True,
                                              add_generation_prompt=True, enable_thinking=False)) +
                  len(tok.encode(READOUT_PREFILL, add_special_tokens=False)) + 4 for r in recs]
            dm = [len(tok.encode(r["state"] + "\n" + r["instructions"] + "\n" + "\n".join(f"{k}: {v}" for k, v in r["criteria"].items()),
                                 add_special_tokens=False)) for r in recs]
            rep[f"{task}/{c}"] = {"n": len(recs), "readout_max": int(max(ro)), "readout_p99": float(np.percentile(ro, 99)),
                                  "decision_input_max": int(max(dm)), "decision_input_over_8000": int(sum(x > 8000 for x in dm))}
            fail |= max(ro) > VLLM_MAX_MODEL_LEN
            print(c, rep[f"{task}/{c}"])
    (ROUND1_RECORDS_DIR / "tokens.json").write_text(json.dumps(rep, indent=1))
    print("TOKENS", "FAIL: a readout prompt exceeds VLLM_MAX_MODEL_LEN" if fail else "OK", VLLM_MAX_MODEL_LEN)
    raise SystemExit(1 if fail else 0)


if __name__ == "__main__":
    main()
