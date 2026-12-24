"""Stream a domain's sources, filter + dedup, tokenize, and write uint16 token files.

  python prep_data.py --domain general --tokens 1_500_000_000
  python prep_data.py --domain hindi   --tokens   450_000_000
  python prep_data.py --domain cyber   --tokens 1_050_000_000   # public sources first, then Primus (gated)

Output: data/<domain>/train.bin, val.bin  (raw uint16, docs separated by <|endoftext|>) + meta.json.

* Sources come from config.SOURCES[domain], read in order until --tokens is reached.
* A gated source you have no access to is SKIPPED with instructions (see DATA.md), not a crash.
* Validation docs are chosen by a hash of the text (val-frac of all docs), so val is spread evenly over every
  source and is never seen in training. The same hash drops exact duplicates.
* If all sources run out before --tokens, it stops and reports the SHORTFALL.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
from tokenizers import Tokenizer

import config


def hf_stream(src):
    from datasets import load_dataset
    if "splits" in src:  # several splits (e.g. one per language) interleaved: {"py": 2, "js": 1} = 2 docs py, 1 doc js, repeat
        its = {s: iter(load_dataset(src["path"], src.get("config"), split=s, streaming=True)) for s in src["splits"]}
        while its:
            for s, w in src["splits"].items():
                for _ in range(w if s in its else 0):
                    try:
                        ex = next(its[s])
                    except StopIteration:
                        del its[s]
                        break
                    k = next((f for f in (src["text_field"], "text", "content", "code") if f in ex), None)
                    if k is None:
                        raise KeyError(f"{src['name']}: no text field among {list(ex)[:8]}")
                    yield ex[k]
        return
    if "data_files" in src:  # parquet shards picked by glob (for repos that load via a script)
        ds = load_dataset("parquet", data_files=src["data_files"], split="train", streaming=True)
    else:
        ds = load_dataset(src["path"], src.get("config"), split=src["split"], streaming=True)
    flt = src.get("filter") or {}  # e.g. {"language": [...], "license": [...]}: keep rows whose field is in the list
    for ex in ds:
        if flt and any(ex.get(f) not in allowed for f, allowed in flt.items()):
            continue
        k = next((f for f in (src["text_field"], "text", "content", "body") if f in ex), None)
        if k is None:
            raise KeyError(f"{src['name']}: no text field among {list(ex)[:8]}; set text_field in config.SOURCES")
        yield ex[k]


def local_stream(src):
    with open(src["local"], encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def doc_stream(src):
    """Yield texts of one source. Raises on access problems (caller decides what to do)."""
    return local_stream(src) if "local" in src else hf_stream(src)


GATED_HELP = """
  !! Cannot open gated source '{name}' ({path}).
     1. Open https://huggingface.co/datasets/{path} while logged in and accept the terms.
     2. In your own terminal run:  .venv/bin/hf auth login   (paste a read token THERE, never into chat)
     3. Re-run this command. Continuing without it for now.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=config.DOMAINS, required=True)
    ap.add_argument("--tokens", type=lambda s: int(s.replace("_", "")), required=True, help="train-token target")
    ap.add_argument("--val-frac", type=float, default=0.005, help="fraction of docs held out for validation")
    ap.add_argument("--min-chars", type=int, default=100)
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--sources", help="comma-separated source names to use (default: all in config)")
    ap.add_argument("--local-text", help="override: plain text file, one doc per line (offline tests)")
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    assert tok.get_vocab_size() <= 65535, "uint16 storage needs vocab < 65536"
    sources = config.SOURCES[a.domain]
    if a.sources:
        want = set(a.sources.split(","))
        sources = [s for s in sources if s["name"] in want]
    if a.local_text:
        sources = [dict(name="local-text", local=a.local_text)]

    out = os.path.join(a.out_dir, a.domain)
    os.makedirs(out, exist_ok=True)
    fval, ftrain = open(f"{out}/val.bin.tmp", "wb"), open(f"{out}/train.bin.tmp", "wb")
    st = dict(n_val=0, n_train=0, docs=0, dups=0, short=0, per_source={})
    seen, buf, t0 = set(), [], time.time()
    is_val_cut = int(a.val_frac * 1_000_000)

    def flush(name):
        for text, enc in zip(buf, tok.encode_batch([t for t in buf])):
            arr = np.array(enc.ids + [eot], dtype=np.uint16)
            h = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")
            if h % 1_000_000 < is_val_cut:
                arr.tofile(fval); st["n_val"] += len(arr)
            else:
                arr.tofile(ftrain); st["n_train"] += len(arr); st["per_source"][name] = st["per_source"].get(name, 0) + len(arr)
        buf.clear()
        rate = st["n_train"] / max(1e-9, time.time() - t0)
        print(f"\r{a.domain}/{name}: train {st['n_train']/1e6:8.1f}M / {a.tokens/1e6:.0f}M tok | val {st['n_val']/1e6:.2f}M | "
              f"{rate/1e3:.0f}K tok/s | dups {st['dups']}", end="", flush=True)

    done = False
    for src in sources:
        name = src["name"]
        try:
            stream = doc_stream(src)
            first = next(iter(stream))  # force the connection so gating errors show up here
            import itertools
            stream = itertools.chain([first], stream)
        except Exception as ex:
            if src.get("gated"):
                print(GATED_HELP.format(**src), f"  ({type(ex).__name__})")
                continue
            raise
        print(f"source {name} ...")
        try:
            for text in stream:
                if not text or len(text) < a.min_chars:
                    st["short"] += 1
                    continue
                key = hash(text)
                if key in seen:
                    st["dups"] += 1
                    continue
                seen.add(key)
                st["docs"] += 1
                buf.append(text)
                if len(buf) >= a.batch:
                    flush(name)
                    if st["n_train"] >= a.tokens:
                        done = True
                        break
        except Exception as ex:
            if src.get("gated"):
                print(GATED_HELP.format(**src), f"  ({type(ex).__name__})")
                buf.clear()
                continue
            raise
        if buf:
            flush(name)
            if st["n_train"] >= a.tokens:
                done = True
        print()
        if done:
            break
    fval.close(); ftrain.close()
    os.replace(f"{out}/val.bin.tmp", f"{out}/val.bin"); os.replace(f"{out}/train.bin.tmp", f"{out}/train.bin")
    meta = dict(domain=a.domain, target_tokens=a.tokens, train_tokens=st["n_train"], val_tokens=st["n_val"], docs=st["docs"],
                exact_duplicates_dropped=st["dups"], too_short_dropped=st["short"], tokens_per_source=st["per_source"],
                tokenizer=a.tokenizer, vocab_size=tok.get_vocab_size(), made=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=2)
    short = st["n_train"] < a.tokens
    print(f"done. train={st['n_train']:,} val={st['n_val']:,} docs={st['docs']:,}" + ("  (SHORTFALL vs target)" if short else ""))


if __name__ == "__main__":
    main()
    # HF streaming threads can keep the process alive on Python 3.14 after all work is saved: exit hard.
    import sys; sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
