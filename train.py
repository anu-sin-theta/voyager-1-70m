"""Pretraining loop. Each sequence is drawn from cyber / general / hindi / code / math with probabilities from --mix.

  python train.py --compile --out runs/70m              # the locked main run: 70m, data_v2, 4B tokens, ctx 4096
  python train.py --compile --out runs/70m --resume     # after a preemption / crash
  python train.py --compile --out runs/speed --stop-at 30 --micro-bs 8   # speed test: real schedule, stops early
"""
import argparse, csv, json, math, os, time
import numpy as np, torch

import config
from model import VoyagerLM


def parse_int(s):
    return int(s.replace("_", ""))


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="70m", choices=list(config.MODELS))
ap.add_argument("--data-dir", default="data_v2")
ap.add_argument("--out", default="runs/run")
ap.add_argument("--max-tokens", type=parse_int, default=4_000_000_000)
ap.add_argument("--batch-tokens", type=parse_int, default=524_288, help="tokens per optimizer step")
ap.add_argument("--micro-bs", type=int, default=16, help="sequences per forward pass (lower if OOM)")
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--min-lr-frac", type=float, default=0.1)
ap.add_argument("--warmup-frac", type=float, default=0.02)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--mix", default=",".join(f"{k}={v}" for k, v in config.DEFAULT_MIX.items()),
                help="share of training sequences per domain, e.g. cyber=0.3,general=0.4,hindi=0.12,code=0.1,math=0.08 (must sum to 1)")
ap.add_argument("--log-every", type=int, default=10)
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--eval-iters", type=int, default=40)
ap.add_argument("--ckpt-every", type=int, default=500)
ap.add_argument("--stop-at", type=int, default=None, help="save and exit at this step (the LR schedule is unchanged)")
ap.add_argument("--compile", action="store_true")
ap.add_argument("--device", default=None, help="default: cuda, else mps, else cpu")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--seed", type=int, default=1337)
a = ap.parse_args()

cfg = config.MODELS[a.model]
T = cfg.ctx_len
mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
assert set(mix) <= set(config.DOMAINS) and abs(sum(mix.values()) - 1) < 1e-6, "--mix must use known domains and sum to 1"
domains = [d for d, p in mix.items() if p > 0]
probs = np.array([mix[d] for d in domains])
lr = a.lr or {"70m": 1e-3, "50m": 1e-3, "100m": 6e-4, "150m": 6e-4, "tiny": 1e-3}[a.model]
dev = a.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else None
torch.manual_seed(a.seed)
if dev == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

accum = max(1, a.batch_tokens // (a.micro_bs * T))
tok_per_step = accum * a.micro_bs * T
max_steps = a.max_tokens // tok_per_step
warmup = max(1, int(a.warmup_frac * max_steps))
# everything a resume must not silently change
run_id = dict(model=a.model, mix=mix, seed=a.seed, tok_per_step=tok_per_step, max_steps=max_steps, lr=lr)

# ---- refuse to destroy an existing run, or to "resume" one that is not there ----
ck = os.path.join(a.out, "ckpt.pt")
if a.resume and not os.path.exists(ck):
    raise SystemExit(f"--resume given but {ck} does not exist")
if not a.resume and os.path.exists(ck):
    raise SystemExit(f"{ck} already exists. Add --resume to continue it, or choose another --out.")


# ---- data: memory-mapped uint16 token files ----
def mm(domain, split):
    return np.memmap(os.path.join(a.data_dir, domain, f"{split}.bin"), dtype=np.uint16, mode="r")


class Windows:
    """Shuffled, non-overlapping windows over one token file. A token repeats only after the whole file is used.
    The position is one integer (cursor), so a checkpoint can restore it exactly."""

    def __init__(self, arr, key):
        self.arr, self.key, self.cursor, self.epoch = arr, key, 0, None
        self.per_epoch = (len(arr) - T) // T
        assert self.per_epoch >= 1, "token file is shorter than two context windows"

    def next_start(self):
        epoch, i = divmod(self.cursor, self.per_epoch)
        if epoch != self.epoch:
            rng = np.random.default_rng((*self.key, epoch))
            self.order, self.offset, self.epoch = rng.permutation(self.per_epoch), int(rng.integers(T)), epoch
        self.cursor += 1
        return int(self.order[i]) * T + self.offset


data = {(d, s): mm(d, s) for d in domains for s in ("train", "val")}
for (d, s), v in data.items():
    print(f"{d:8s}{s:6s} {len(v)/1e6:8.1f}M tokens")
train_windows = {d: Windows(data[(d, "train")], (a.seed, config.DOMAINS.index(d))) for d in domains}
for d in domains:
    print(f"  {d:8s} this run reads {mix[d] * max_steps * tok_per_step / len(data[(d, 'train')]):.2f} passes of its pool")


def to_batch(arr_starts):
    x = np.stack([arr[i:i + T] for arr, i in arr_starts]).astype(np.int64)
    y = np.stack([arr[i + 1:i + 1 + T] for arr, i in arr_starts]).astype(np.int64)
    return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)


def train_batch(rng, n):
    """Each sequence picks its domain at random with probability = mix (unbiased even for small n)."""
    picks = []
    for d, c in zip(domains, rng.multinomial(n, probs)):
        picks += [(data[(d, "train")], train_windows[d].next_start()) for _ in range(c)]
    return to_batch(picks)


# ---- model / optimizer ----
model = VoyagerLM(cfg).to(dev)
print(f"model {a.model}: {model.n_params()/1e6:.1f}M params | device {dev} | lr {lr}")
decay = [p for p in model.parameters() if p.dim() >= 2]
nodecay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}],
                        lr=lr, betas=(0.9, 0.95), fused=(dev == "cuda"))
fwd = torch.compile(model) if a.compile else model
print(f"{tok_per_step:,} tokens/step ({accum} accum x {a.micro_bs} x {T}) | {max_steps:,} steps | warmup {warmup}")


def lr_at(s):
    if s < warmup:
        return lr * (s + 1) / warmup
    p = (s - warmup) / max(1, max_steps - warmup)
    return lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))


def forward(net, x, y):
    if amp:
        with torch.autocast(**amp):
            return net(x, y)[1]
    return net(x, y)[1]


@torch.no_grad()
def evaluate():
    """Same evenly spaced validation windows every time, so the curve is comparable between evals."""
    model.eval()
    out, bs = {}, min(a.micro_bs, 16)
    for d in domains:
        arr = data[(d, "val")]
        starts = np.linspace(0, len(arr) - T - 1, a.eval_iters * bs).astype(np.int64)
        ls = [forward(model, *to_batch([(arr, i) for i in starts[k:k + bs]])).item() for k in range(0, len(starts), bs)]
        out[d] = float(np.mean(ls))
    model.train()
    return out


os.makedirs(a.out, exist_ok=True)
step = 0
if a.resume:
    s = torch.load(ck, map_location="cpu", weights_only=False)  # our own checkpoint (contains the ModelConfig dataclass)
    diff = {k: (s["run_id"][k], v) for k, v in run_id.items() if s["run_id"][k] != v}
    if diff:
        raise SystemExit(f"cannot resume, settings differ (checkpoint, now): {diff}")
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]
    for d in domains:
        train_windows[d].cursor = s["cursors"][d]
    del s
    print(f"resumed from step {step}")
json.dump(dict(vars(a), **run_id), open(os.path.join(a.out, "args.json"), "w"), indent=2)

logf = open(os.path.join(a.out, "log.csv"), "a", newline="")
log = csv.writer(logf)
if step == 0:
    log.writerow(["step", "tokens", "lr", "train_loss", "grad_norm"] + [f"val_{d}" for d in domains] + ["tok_per_s"])


def save():
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg, "model_name": a.model,
                "run_id": run_id, "cursors": {d: w.cursor for d, w in train_windows.items()}}, ck + ".tmp")
    os.replace(ck + ".tmp", ck)  # atomic: a preemption mid-write can't corrupt the checkpoint


model.train()
last = min(max_steps, a.stop_at or max_steps)
t_mark, step_mark, rate = time.time(), step, 0.0
while step < last:
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    rng = np.random.default_rng((a.seed, 999, step))  # domain choices depend only on the step, so resume is exact
    loss_acc = 0.0
    for _ in range(accum):
        loss = forward(fwd, *train_batch(rng, a.micro_bs))
        (loss / accum).backward()
        loss_acc += loss.item() / accum
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    if not (math.isfinite(loss_acc) and math.isfinite(gnorm)):
        raise SystemExit(f"step {step}: loss {loss_acc} grad norm {gnorm}. Stopped; the last checkpoint is untouched.")
    opt.step(); opt.zero_grad(set_to_none=True)
    step += 1

    if step % a.log_every == 0 or step == 1:
        now = time.time()
        rate = (step - step_mark) * tok_per_step / (now - t_mark)  # speed since the previous log line, not since start
        t_mark, step_mark = now, step
        mem = f" | peak mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB" if dev == "cuda" else ""
        print(f"step {step}/{max_steps} loss {loss_acc:.4f} gnorm {gnorm:.2f} lr {lr_at(step - 1):.2e} "
              f"{rate:,.0f} tok/s | full run ~{max_steps * tok_per_step / rate / 3600:.1f} h{mem}", flush=True)
    if step % a.eval_every == 0 or step == last:
        v = evaluate()
        print(f"  EVAL step {step}: " + " | ".join(f"{d} {v[d]:.4f} (ppl {math.exp(v[d]):.1f})" for d in domains), flush=True)
        log.writerow([step, step * tok_per_step, f"{lr_at(step - 1):.3e}", f"{loss_acc:.4f}", f"{gnorm:.3f}"]
                     + [f"{v[d]:.4f}" for d in domains] + [f"{rate:.0f}"])
        logf.flush()
        t_mark, step_mark = time.time(), step  # keep eval time out of the speed figure
    if step % a.ckpt_every == 0 or step == last:
        save()
        t_mark, step_mark = time.time(), step
print("done" if step == max_steps else f"stopped at step {step} (resume with --resume)")
