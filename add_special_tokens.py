"""Append chat / tool-calling special tokens to a trained tokenizer, filling up to config.N_RESERVED slots.

  python add_special_tokens.py --tokenizer data_v2/tokenizer.json            # in place
  python add_special_tokens.py --tokenizer data_v2/tokenizer.json --out /tmp/t.json   # write a copy

Existing ids never change (new tokens are APPENDED at ids VOCAB_SIZE, VOCAB_SIZE+1, ...), so token files that were
built earlier stay valid. Run it once; running it again is a no-op. Remember: tok.decode(ids) skips special tokens
by default, use decode(ids, skip_special_tokens=False) when you need to see them (chat transcripts).
"""
import argparse
from tokenizers import Tokenizer

import config

NAMED = ["<|system|>", "<|user|>", "<|assistant|>", "<|tools|>", "<|tool_call|>", "<|tool_result|>", "<|end|>"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out", default=None, help="default: overwrite --tokenizer")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    n = tok.get_vocab_size()
    if tok.token_to_id(NAMED[0]) is not None:
        print("special tokens already present; nothing to do (vocab", n, ")")
        return
    assert n == config.VOCAB_SIZE, f"expected the plain BPE vocab of {config.VOCAB_SIZE}, found {n}"
    names = NAMED + [f"<|reserved_{i}|>" for i in range(config.N_RESERVED - len(NAMED))]
    assert tok.add_special_tokens(names) == config.N_RESERVED
    out = a.out or a.tokenizer
    tok.save(out)
    print("saved", out, "| vocab", tok.get_vocab_size(), "| ids:", {t: tok.token_to_id(t) for t in NAMED})
    assert tok.get_vocab_size() == config.MODEL_VOCAB_SIZE


if __name__ == "__main__":
    main()
