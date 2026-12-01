"""Trains the v3 crisis classifier (RoBERTa-base, none / checkin / crisis) on Modal, from build_v3.py's data.

Messages with context are encoded as a text pair, `<s>context</s></s>message</s>`, where context is the user's
previous message and the friend's reply ("you: ...\nfriend: ..."); the context is truncated first if too long.
Messages without context (the first message of a chat, and the v2 single-message data) are encoded alone, so the
model handles both. Same recipe as train.py otherwise: class-balanced weights, label smoothing 0.1, OneCycle 5e-5,
3 epochs, best epoch by validation loss. Validation: v3 val + val_real, plus 10% of the context chats (by group).

    python3 -m modal run crisis_layer/modal_train_v3.py --run v3
    python3 -m modal volume get crisis-v3 v3 crisis_layer/model_roberta_v3_run   # then rename to model_roberta_v3
"""
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(HERE, "data", "v3")
app = modal.App("crisis-v3-train")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "transformers==5.21.0", "safetensors", "huggingface_hub")
    .add_local_dir(V3, "/data", ignore=["*.jsonl"])
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("crisis-v3", create_if_missing=True)

BASE = "FacebookAI/roberta-base"
LABELS = ["none", "checkin", "crisis"]
MAX_LEN = 256


def encode(tok, rows):
    enc = [tok(r["context"], r["text"], truncation="only_first", max_length=MAX_LEN) if r.get("context")
           else tok(r["text"], truncation=True, max_length=MAX_LEN) for r in rows]
    return tok.pad(enc, return_tensors="pt")


@app.function(image=image, gpu=["L4", "A10G", "L40S"], timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache, "/out": out_vol})
def train(run: str = "v3", epochs: int = 3, lr: float = 5e-5, bs: int = 32, seed: int = 0):
    import random

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    rng = random.Random(seed)
    load = lambda name: json.load(open(f"/data/{name}.json"))
    ctx = load("ctx_train")
    groups = sorted({r["group"] for r in ctx})
    val_groups = set(rng.sample(groups, len(groups) // 10))
    train_rows = load("train") + [r for r in ctx if r["group"] not in val_groups]
    vals = {"val": load("val") + load("val_real"), "val_ctx": [r for r in ctx if r["group"] in val_groups]}
    print({"train": len(train_rows), **{k: len(v) for k, v in vals.items()}}, flush=True)

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(dev)
    counts = torch.tensor([sum(r["label"] == l for r in train_rows) for l in LABELS], dtype=torch.float)
    weight = (counts.sum() / (3 * counts)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * -(-len(train_rows) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

    def probs(rows):
        model.eval()
        out = []
        with torch.inference_mode():
            for i in range(0, len(rows), 128):
                x = encode(tok, rows[i:i + 128]).to(dev)
                out.append(torch.softmax(model(**x).logits.float(), -1).cpu())
        return torch.cat(out)

    def metrics(rows):
        p = probs(rows)
        y = torch.tensor([LABELS.index(r["label"]) for r in rows])
        pred = p.argmax(-1)
        risk = y > 0
        return {"loss": float(torch.nn.functional.nll_loss(torch.log(p + 1e-9), y)),
                "acc": float((pred == y).float().mean()),
                "crisis_recall": float((pred[y == 2] == 2).float().mean()),
                "crisis_precision": float((y[pred == 2] == 2).float().mean()) if (pred == 2).any() else 0.0,
                "risk_recall": float((pred[risk] > 0).float().mean()),
                "false_alarm": float((pred[~risk] > 0).float().mean())}

    best, log = None, []
    for ep in range(epochs):
        model.train()
        rng.shuffle(train_rows)
        total = 0.0
        for i in range(0, len(train_rows), bs):
            b = train_rows[i:i + bs]
            x = encode(tok, b).to(dev)
            y = torch.tensor([LABELS.index(r["label"]) for r in b], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**x).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), y, weight=weight, label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += float(loss) * len(b)
        m = {k: metrics(v) for k, v in vals.items()}
        score = -(m["val"]["loss"] + m["val_ctx"]["loss"])
        line = {"epoch": ep + 1, "train_loss": round(total / len(train_rows), 4),
                **{k: {a: round(b, 3) for a, b in v.items()} for k, v in m.items()}}
        print(json.dumps(line), flush=True)
        log.append(line)
        if best is None or score > best:
            best = score
            model.save_pretrained(f"/out/{run}")
            tok.save_pretrained(f"/out/{run}")
    json.dump(log, open(f"/out/{run}/train_log.json", "w"), indent=1)
    out_vol.commit()
    print("saved best epoch to", run)


@app.local_entrypoint()
def main(run: str = "v3", epochs: int = 3, lr: float = 5e-5):
    train.remote(run, epochs, lr)
