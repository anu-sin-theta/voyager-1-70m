"""Quality report for a built dataset (data/<domain>/train.bin).

Samples random positions in each domain's train.bin (this is how train.py reads the data, so the sample is
weighted the way the model will see it), decodes the documents and measures common problems:
  - too short / low letter ratio / wrong script (e.g. English docs full of Devanagari, Hindi docs in Latin)
  - repetition inside a document (repeated lines, repeated word 3-grams)
  - menu / navigation junk (mostly tiny lines)
  - web boilerplate (cookie banners, "all rights reserved", "subscribe" ...)
  - emails (privacy) and the most frequent repeated lines across the sample
  - cyber only: share of documents with no security vocabulary at all (off-topic pages)
It prints percentages plus a few examples per problem, and writes a JSON copy next to the data.

  .venv/bin/python quality_report.py --data-dir data5b --docs 3000
"""
import argparse, collections, json, os, re, sys, unicodedata
import numpy as np
from tokenizers import Tokenizer

import config

CYBER_WORDS = set("""malware ransomware phishing vulnerability vulnerabilities exploit exploits exploited attack attacks attacker
attackers threat threats cve security cyber cybersecurity botnet backdoor trojan payload encryption authentication firewall
intrusion apt credential credentials breach mitre exfiltration injection xss privilege zero-day adversary adversaries incident
forensic forensics detection patch patched ioc iocs c2 spyware rootkit ddos cryptographic cipher password passwords hacker
hackers hacking compromise compromised obfuscation sandbox siem soc""".split())
BOILER = [r"\bcookies?\b", r"all rights reserved", r"\bsubscribe\b", r"click here", r"privacy policy", r"terms of (use|service)",
          r"sign up for", r"enable javascript", r"skip to (main )?content", r"\bshare this\b", r"follow us on"]
BOILER = [re.compile(p, re.I) for p in BOILER]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
WORD = re.compile(r"\w+", re.U)


def sample_docs(path, eot, n, rng, window=100_000):
    a = np.memmap(path, dtype=np.uint16, mode="r")
    docs, tries = [], 0
    while len(docs) < n and tries < n * 6:
        tries += 1
        off = int(rng.integers(0, len(a) - window))
        w = np.asarray(a[off:off + window])
        e = np.flatnonzero(w == eot)
        if len(e) < 2:
            continue
        docs.append(w[e[0] + 1:e[1]].tolist())  # first complete doc after a random position
    return docs


def analyse(text, domain):
    # letters AND combining marks: Devanagari vowel signs (matras) are marks, not letters, for str.isalpha()
    letters = [c for c in text if unicodedata.category(c)[0] in "LM"]
    nl = max(len(letters), 1)
    dev = sum("ऀ" <= c <= "ॿ" for c in letters) / nl
    cjk = sum("぀" <= c <= "ヿ" or "一" <= c <= "鿿" or "가" <= c <= "힯" for c in letters) / nl
    lat = sum(c.isascii() for c in letters) / nl
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    words = WORD.findall(text.lower())
    rep_lines = 1 - len(set(lines)) / len(lines) if len(lines) >= 5 else 0.0
    tri = list(zip(words, words[1:], words[2:]))
    rep_tri = 1 - len(set(tri)) / len(tri) if len(tri) >= 50 else 0.0
    short_lines = sum(len(l.split()) < 4 for l in lines) / max(len(lines), 1) if len(lines) >= 8 else 0.0
    boiler = sum(bool(b.search(text)) for b in BOILER)
    flags = {
        "low_letter_ratio": len(letters) / max(len(text), 1) < 0.55,
        "repetitive": rep_lines > 0.3 or rep_tri > 0.5,
        "menu_like": short_lines > 0.6,
        "boilerplate_2plus": boiler >= 2,
        "has_email": bool(EMAIL.search(text)),
    }
    if domain in ("code", "math"):  # symbols/indentation/LaTeX are normal here
        flags.pop("low_letter_ratio"); flags.pop("menu_like")
    if domain != "hindi":
        flags["cjk_heavy"] = cjk > 0.1  # Chinese/Japanese/Korean pages (not wanted; byte-level tokens are costly)
    if domain == "hindi":
        flags["wrong_script"] = dev < 0.5
    elif domain == "general":
        flags["wrong_script"] = dev > 0.1
    else:
        flags["wrong_script"] = dev > 0.1
        if domain == "cyber":
            hits = sum(w in CYBER_WORDS for w in words)
            flags["off_topic_cyber"] = hits < 2 and hits * 1000 / max(len(words), 1) < 1
    return flags, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data_v2")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--docs", type=int, default=3000, help="documents sampled per domain")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer or os.path.join(a.data_dir, "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    rng = np.random.default_rng(a.seed)
    report = {}
    for domain in config.DOMAINS:
        path = os.path.join(a.data_dir, domain, "train.bin")
        if not os.path.exists(path):
            print(f"[{domain}] missing, skipped"); continue
        docs = sample_docs(path, eot, a.docs, rng)
        ntok = np.array([len(d) for d in docs])
        counts, examples = collections.Counter(), collections.defaultdict(list)
        line_counter = collections.Counter()
        chars_per_tok = []
        for ids in docs:
            text = tok.decode(ids)
            chars_per_tok.append(len(text) / max(len(ids), 1))
            flags, lines = analyse(text, domain)
            line_counter.update(set(l for l in lines if 20 <= len(l) <= 200))
            for k, v in flags.items():
                if v:
                    counts[k] += 1
                    if len(examples[k]) < 3:
                        examples[k].append(text[:160].replace("\n", " \\n "))
        n = len(docs)
        print(f"\n===== {domain}: {n} sampled docs from {path}")
        print(f"tokens/doc  p10 {np.percentile(ntok,10):.0f} | median {np.median(ntok):.0f} | p90 {np.percentile(ntok,90):.0f} | max {ntok.max()}  "
              f"| chars/token {np.mean(chars_per_tok):.2f}")
        print("flag                 % of docs")
        for k in sorted(counts, key=lambda k: -counts[k]):
            print(f"  {k:<20} {100*counts[k]/n:5.1f}%")
            for ex in examples[k][:2]:
                print(f"      e.g. {ex}")
        top = [(l, c) for l, c in line_counter.most_common(8) if c >= 5]
        if top:
            print("most repeated lines (appear in many sampled docs = boilerplate):")
            for l, c in top:
                print(f"  {c:>4} docs: {l[:110]}")
        report[domain] = {"docs": n, "median_tokens": float(np.median(ntok)),
                          "flags_pct": {k: round(100 * v / n, 2) for k, v in counts.items()},
                          "repeated_lines": top}
    out = os.path.join(a.data_dir, "quality_report.json")
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)
    print("\nwrote", out)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
