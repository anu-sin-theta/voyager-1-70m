"""Train one byte-level BPE tokenizer on English + Hindi + cyber text (shares in config.TOKENIZER_MIX).

  python train_tokenizer.py --chars 300_000_000 --out data/tokenizer.json
  python train_tokenizer.py --local-text sample.txt --vocab-size 4096 --out data/tokenizer.json   # offline test

Why a custom pre-tokenizer: GPT-2's regex splits on \\p{L}+, but Hindi vowel signs (matras) are \\p{M}
(combining marks), so Hindi words would be cut at every matra. Here letters AND marks stay together.
Digits are chunked in groups of up to 3 (like modern tokenizers) so CVE ids / IPs don't create junk merges.
"""
import argparse, os
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

import config
from prep_data import doc_stream

EOT = "<|endoftext|>"
SPLIT = (r"'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+")


def build_tokenizer_shell():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def sample_domain(domain, char_budget, stats):
    """Yield docs from ALL of a domain's sources, always pulling from the source with the fewest characters so far,
    so one large source (e.g. NVD) cannot crowd out the others. Unavailable (gated) sources are dropped."""
    gens, got = {}, {}
    for src in config.SOURCES[domain]:
        gens[src["name"]] = (src, iter(doc_stream(src)))
        got[src["name"]] = 0
    total = 0
    while gens and total < char_budget:
        name = min(gens, key=lambda n: got[n])
        src, it = gens[name]
        try:
            text = next(it)
        except StopIteration:
            del gens[name]
            continue
        except Exception as ex:
            if src.get("gated"):
                print(f"  (skipping gated source {name}: {type(ex).__name__}; see DATA.md)")
                del gens[name]
                continue
            raise
        if len(text) < 100:
            continue
        got[name] += len(text); total += len(text)
        stats[domain] = total
        yield text
    stats[domain + "_by_source"] = {k: f"{v/1e6:.0f}M" for k, v in got.items()}


def interleave(gens):
    """Round-robin across domain generators so training sees all domains mixed."""
    gens = list(gens)
    while gens:
        for g in list(gens):
            try:
                yield next(g)
            except StopIteration:
                gens.remove(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=lambda s: int(s.replace("_", "")), default=300_000_000, help="total characters of training text")
    ap.add_argument("--vocab-size", type=int, default=config.VOCAB_SIZE)
    ap.add_argument("--out", default="data/tokenizer.json")
    ap.add_argument("--local-text", help="plain text file (one doc per line) instead of the configured sources")
    a = ap.parse_args()

    stats = {}
    if a.local_text:
        it = (l for l in open(a.local_text, encoding="utf-8"))
    else:
        it = interleave(sample_domain(d, int(a.chars * share), stats) for d, share in config.TOKENIZER_MIX.items())

    tok = build_tokenizer_shell()
    trainer = trainers.BpeTrainer(vocab_size=a.vocab_size, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(it, trainer)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    tok.save(a.out)
    print("chars used per domain:", {k: (f"{v/1e6:.0f}M" if isinstance(v, int) else v) for k, v in stats.items()})
    print("saved", a.out, "vocab", tok.get_vocab_size(), "eot id", tok.token_to_id(EOT))


if __name__ == "__main__":
    main()
    # HF streaming threads can keep the process alive on Python 3.14 after all work is saved: exit hard.
    import sys; sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
