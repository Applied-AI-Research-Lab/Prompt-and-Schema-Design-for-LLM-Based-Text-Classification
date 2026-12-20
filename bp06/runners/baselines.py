from __future__ import annotations

import random

from ..config import HF_MODELS, SEED, TASKS_DIR
from ..records import slug
from ..utils import Timer, append_jsonl, get_logger, read_jsonl
from .common import base_parser, jobs, pred_row

log = get_logger("baselines")


def run_mock(task, recs, out):
    rng = random.Random(SEED)
    rows = []
    for r in recs:
        w = [rng.random() for _ in r["options"]]
        rows.append(pred_row(r, "mock", {o: x / sum(w) for o, x in zip(r["options"], w)}, 0.001))
    append_jsonl(out, rows)


def run_modernbert(task, recs, out, epochs=2, lr=5e-5, bs=16, max_len=512):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(SEED)
    train = read_jsonl(TASKS_DIR / "cfpb" / "train.jsonl")
    labels = sorted({slug(r["product"]) for r in train} | set(recs[0]["options"]))
    lab2id = {l: i for i, l in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(HF_MODELS["modernbert"])
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODELS["modernbert"], num_labels=len(labels)).cuda()
    data = [(r["text"], lab2id[slug(r["product"])]) for r in train]

    def collate(b):
        enc = tok([x for x, _ in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([y for _, y in b])
        return enc

    dl = DataLoader(data, batch_size=bs, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * len(dl) * epochs), len(dl) * epochs)
    model.train()
    for ep in range(epochs):
        for step, batch in enumerate(dl):
            batch = {k: v.cuda() for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward(); opt.step(); sched.step(); opt.zero_grad()
            if step % 200 == 0:
                log.info("epoch %d step %d/%d loss %.4f", ep, step, len(dl), loss.item())
    model.eval()
    rows = []
    for i in range(0, len(recs), 64):
        chunk = recs[i:i + 64]
        enc = tok([r["text"] for r in chunk], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
        with Timer() as t, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            P = model(**enc).logits.float().softmax(-1).cpu().tolist()
        rows += [pred_row(r, "modernbert", {o: p[lab2id[o]] for o in r["options"]}, t.seconds / len(chunk))
                 for r, p in zip(chunk, P)]
    append_jsonl(out, rows)


def main():
    ap = base_parser("Supervised product classifier / mock")
    ap.add_argument("--which", choices=["modernbert", "mock"], required=True)
    args = ap.parse_args()
    for task, cond, recs, out in jobs(args, args.which):
        (run_modernbert if args.which == "modernbert" else run_mock)(task, recs, out)
        log.info("done %s", out)


if __name__ == "__main__":
    main()
