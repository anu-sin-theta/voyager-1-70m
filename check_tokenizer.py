"""Report tokenizer quality per domain: chars/token and tokens/word (lower tokens/word = more efficient),
compared with GPT-2's tokenizer, plus an exact round-trip test.

  python check_tokenizer.py [--tokenizer data/tokenizer.json] [--docs 300]
"""
import os, argparse, itertools, json
from tokenizers import Tokenizer

import config
from prep_data import doc_stream


def sample(domain, n):
    for src in config.SOURCES[domain]:
        try:
            docs = list(itertools.islice(doc_stream(src), n * 40))  # skip the start; take every 40th
            return docs[::40][:n] or docs[:n]
        except Exception:
            if src.get("gated"):
                continue
            raise
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data_v2/tokenizer.json")
    ap.add_argument("--docs", type=int, default=200)
    a = ap.parse_args()
    ours = Tokenizer.from_file(a.tokenizer)
    try:
        gpt2 = Tokenizer.from_pretrained("gpt2")
    except Exception:
        gpt2 = None
    print(f"{'domain':9s} {'chars':>10s} {'words':>9s} | {'ours t/word':>11s} {'chars/tok':>9s} | {'gpt2 t/word':>11s} {'gpt2 chars/tok':>14s} | round-trip")
    for d in config.DOMAINS:
        docs = sample(d, a.docs)
        if not docs:
            print(f"{d:9s} (no data)")
            continue
        chars = sum(map(len, docs)); words = sum(len(x.split()) for x in docs)
        n_o = sum(len(e.ids) for e in ours.encode_batch(docs))
        ok = all(ours.decode(e.ids) == x for x, e in zip(docs[:50], ours.encode_batch(docs[:50])))
        g = ""
        if gpt2:
            n_g = sum(len(e.ids) for e in gpt2.encode_batch(docs))
            g = f"{n_g/words:11.2f} {chars/n_g:14.2f}"
        print(f"{d:9s} {chars:10,d} {words:9,d} | {n_o/words:11.2f} {chars/n_o:9.2f} | {g} | {'OK' if ok else 'FAIL'}")
    vocab = ours.get_vocab()
    deva = sum(any("ऀ" <= ch <= "ॿ" for ch in t.encode("latin1", "ignore").decode("utf-8", "ignore")) for t in vocab)
    print(f"vocab {len(vocab)} | tokens containing Devanagari: {deva} ({100*deva/len(vocab):.1f}%)")


if __name__ == "__main__":
    main()
    # HF streaming threads can keep the process alive on Python 3.14 after all work is saved: exit hard.
    import sys; sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
