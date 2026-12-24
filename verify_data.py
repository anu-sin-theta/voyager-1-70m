"""Sanity-check prepared token files and whether they cover a planned training run.

  python verify_data.py [--data-dir data] [--train-tokens 3_000_000_000] [--mix cyber=0.35,general=0.5,hindi=0.15]

Checks per domain: files exist, uint16 ids < vocab, doc-length stats, token-frequency sanity, a decoded sample,
and (with --train-tokens) how many times each domain would be repeated (epochs). >~4 epochs of the same text
usually starts to overfit; <1 means unused data.
"""
import argparse, json, os, sys
import numpy as np
from tokenizers import Tokenizer

import config


def parse_mix(s):
    mix = dict(kv.split("=") for kv in s.split(","))
    mix = {k: float(v) for k, v in mix.items()}
    assert set(mix) <= set(config.DOMAINS) and abs(sum(mix.values()) - 1) < 1e-6, "mix must use known domains and sum to 1"
    return mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data_v2")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--train-tokens", type=lambda s: int(s.replace("_", "")), default=None)
    ap.add_argument("--mix", default=",".join(f"{k}={v}" for k, v in config.DEFAULT_MIX.items()))
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer or os.path.join(a.data_dir, "tokenizer.json"))
    V, eot = tok.get_vocab_size(), tok.token_to_id("<|endoftext|>")
    mix, bad = parse_mix(a.mix), []

    print(f"tokenizer vocab {V}, eot id {eot}\n")
    avail = {}
    for d in config.DOMAINS:
        for split in ("train", "val"):
            p = os.path.join(a.data_dir, d, f"{split}.bin")
            if not os.path.exists(p):
                bad.append(f"missing {p}")
        p = os.path.join(a.data_dir, d, "train.bin")
        if not os.path.exists(p):
            continue
        tr = np.memmap(p, dtype=np.uint16, mode="r")
        va = np.memmap(os.path.join(a.data_dir, d, "val.bin"), dtype=np.uint16, mode="r")
        avail[d] = len(tr)
        head = np.asarray(tr[: min(len(tr), 20_000_000)])
        mx = int(head.max())
        eots = np.flatnonzero(head == eot)
        doc_len = np.diff(eots) if len(eots) > 1 else np.array([0])
        top = np.bincount(head.astype(np.int64), minlength=V).max() / len(head)
        ok = mx < V and len(tr) > 1000 and len(va) > 100
        if mx >= V: bad.append(f"{d}: token id {mx} >= vocab {V}")
        if len(va) < 100: bad.append(f"{d}: validation set too small ({len(va)} tokens)")
        if top > 0.2: bad.append(f"{d}: one token is {top:.0%} of the data (looks broken)")
        meta = json.load(open(os.path.join(a.data_dir, d, "meta.json"))) if os.path.exists(os.path.join(a.data_dir, d, "meta.json")) else {}
        print(f"[{d}] train {len(tr)/1e6:9.1f}M tok  val {len(va)/1e6:6.2f}M tok  max id {mx}  docs~{len(eots):,} in first 20M  "
              f"median doc {int(np.median(doc_len))} tok  top-token share {top:.1%}  {'ok' if ok else 'PROBLEM'}")
        if meta.get("tokens_per_source"):
            print("      sources:", {k: f"{v/1e6:.1f}M" for k, v in meta["tokens_per_source"].items()})
        mid = len(tr) // 2
        print("      sample:", repr(tok.decode(tr[mid: mid + 60].tolist()))[:170])

    if a.train_tokens:
        print(f"\nplanned run: {a.train_tokens/1e9:.2f}B tokens, mix {mix}")
        for d, share in mix.items():
            need = share * a.train_tokens
            have = avail.get(d, 0)
            ep = need / have if have else float("inf")
            flag = "" if ep <= 4 else "   <-- too much repetition: prepare more tokens or lower this share"
            print(f"  {d:8s} need {need/1e6:9.0f}M  have {have/1e6:9.0f}M  -> {ep:5.2f} epochs{flag}")
            if ep > 4: bad.append(f"{d}: {ep:.1f} epochs planned")
    print("\n" + ("ALL CHECKS PASSED" if not bad else "PROBLEMS:\n  " + "\n  ".join(bad)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
