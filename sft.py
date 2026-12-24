import argparse, json, math, os, random, time
import torch
from tokenizers import Tokenizer
from model import VoyagerLM

ap = argparse.ArgumentParser()
ap.add_argument("--init", default="runs/70m_final/ckpt.pt")
ap.add_argument("--data", default="data_sft/merged.jsonl")
ap.add_argument("--tok", default="tokenizer/tokenizer.json")
ap.add_argument("--out", default="runs/sft")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--micro", type=int, default=4, help="micro-batch size (grad accumulation); lower if out of memory")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--min-lr", type=float, default=1e-5)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--max-len", type=int, default=1024)
ap.add_argument("--val-frac", type=float, default=0.04)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
tok = Tokenizer.from_file(a.tok)
J = lambda o: json.dumps(o, separators=(",", ":"), ensure_ascii=False)


def segments(tools, messages):
    yield f"<|tools|>{J(tools)}<|end|>", False
    for m in messages:
        role, c = m["role"], m["content"]
        if role == "user":
            yield f"<|user|>{c}<|end|>", False
        elif role == "result":
            yield f"<|tool_result|>{J(c)}<|end|>", False
        else:
            yield "<|assistant|>", False
            yield (f"<|tool_call|>{J(c)}<|end|>" if role == "call" else f"{c}<|end|>"), True


def encode(ex):
    ids, labels = [], []
    for text, trained in segments(ex["tools"], ex["messages"]):
        p = tok.encode(text).ids
        ids += p
        labels += p if trained else [-100] * len(p)
    return ids, labels


# ---- data
rows = [json.loads(l) for l in open(a.data)]
enc = [encode(e) for e in rows]
keep = [(i, e) for i, e in zip(enc, rows) if len(i[0]) <= a.max_len]
print(f"{len(rows)} conversations, {len(rows) - len(keep)} dropped for length > {a.max_len}")
random.shuffle(keep)
nval = max(20, int(len(keep) * a.val_frac))
val, train = keep[:nval], keep[nval:]
if a.smoke: train = train[:a.bs * 15]
ntok = sum(len(i[0]) for i, _ in train); ntrain = sum(sum(l != -100 for l in i[1]) for i, _ in train)
print(f"train {len(train)} val {len(val)} | {ntok:,} tokens, {ntrain:,} trained ({ntrain / ntok:.0%}) | device {dev}")
END, PAD = tok.token_to_id("<|end|>"), 0


def batch(items):
    L = max(len(i[0]) for i, _ in items)
    x = torch.full((len(items), L - 1), PAD, dtype=torch.long)
    y = torch.full((len(items), L - 1), -100, dtype=torch.long)
    for r, ((ids, lab), _) in enumerate(items):
        n = len(ids) - 1
        x[r, :n] = torch.tensor(ids[:-1]); y[r, :n] = torch.tensor(lab[1:])
    return x.to(dev), y.to(dev)


# ---- model
ck = torch.load(a.init, map_location="cpu", weights_only=False)
model = VoyagerLM(ck["cfg"]); model.load_state_dict(ck["model"]); model.to(dev).train()
decay = [p for p in model.parameters() if p.dim() >= 2]
nodecay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}],
                        lr=a.lr, betas=(0.9, 0.95))
spe = len(train) // a.bs
total = spe * a.epochs; warm = max(5, total // 30)
lr_at = lambda s: a.lr * (s + 1) / warm if s < warm else a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda")


@torch.no_grad()
def evaluate():
    model.eval(); tot = n = 0
    for k in range(0, len(val), a.micro):
        x, y = batch(val[k:k + a.micro])
        with torch.autocast(**amp): _, loss = model(x, y)
        m = (y != -100).sum().item(); tot += loss.item() * m; n += m
    model.train(); return tot / n


os.makedirs(a.out, exist_ok=True)
json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
print(f"steps/epoch {spe}, total {total}, val loss before SFT: {evaluate():.4f}")
step, t0 = 0, time.time()
for ep in range(a.epochs):
    random.shuffle(train)
    for k in range(spe):
        items = sorted(train[k * a.bs:(k + 1) * a.bs], key=lambda e: len(e[0][0]))  # similar lengths per micro-batch = less padding
        for g in opt.param_groups: g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        ntr = sum(sum(l != -100 for l in i[1]) for i, _ in items); lsum = 0.0
        for j in range(0, len(items), a.micro):
            x, y = batch(items[j:j + a.micro])
            with torch.autocast(**amp): logits, _ = model(x)
            l = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1), reduction="sum") / ntr
            l.backward(); lsum += l.item()
        loss = torch.tensor(lsum)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        if step % 20 == 0 or step == 1:
            print(f"ep {ep + 1} step {step}/{total} loss {loss.item():.4f} gnorm {gn:.2f} lr {lr_at(step):.2e} {time.time() - t0:.0f}s", flush=True)
    vl = evaluate(); best = locals().get("best", 1e9)
    print(f"== epoch {ep + 1} val loss {vl:.4f}" + ("  (best, saved)" if vl < best else ""), flush=True)
    if vl < best:
        best = vl
        torch.save({"model": model.state_dict(), "cfg": ck["cfg"], "step": step, "model_name": ck.get("model_name"), "sft": True, "val": vl}, f"{a.out}/ckpt.pt")
print("done")
