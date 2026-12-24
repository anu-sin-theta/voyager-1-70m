# Training data pipeline

A full illustrated walkthrough of the whole pipeline (data, tokenizer, transformer, training, SFT) is in [learn/index.html](learn/index.html).

Five domains, each tokenized once into `data_v2/<domain>/{train,val}.bin` (raw `uint16`, documents separated by `<|endoftext|>`).
The **mix is chosen at training time** (`train.py --data-dir data_v2 --mix cyber=0.30,general=0.40,hindi=0.12,code=0.10,math=0.08`), so changing it never needs a re-prep.
Pools are bigger than one run needs: the locked 4B-token run at the default mix uses 0.21-0.55 of each pool.

`data/` is the older 3-domain / 3B build with its own tokenizer (cyber, general, hindi). It is still valid but is not compatible with `data_v2/` (different token ids).

## Current build: `data_v2/` (19 GB, all checks in `verify_data.py` passed)

| Domain | Sources (config.py `SOURCES`) | Train tokens | Val tokens | Default mix | Share used by the 4B run |
|---|---|---|---|---|---|
| `cyber` | `cyber-public` (59M), Primus-Seed (64M, gated), Primus-FineWeb (2,078M, gated) | 2,200.6M | 11.3M | 0.30 | 0.55 |
| `general` | FineWeb-Edu `sample-10BT` | 3,501M | 16.9M | 0.40 | 0.46 |
| `hindi` | FineWeb-2 `hin_Deva` | 1,200M | 6.0M | 0.12 | 0.40 |
| `code` | OpenBMB UltraData-Code `L2`, Python and JavaScript only (py:js = 2:1) | 1,500.5M | 7.6M | 0.10 | 0.27 |
| `math` | OpenBMB UltraData-Math `L2-preview` | 1,500.5M | 7.7M | 0.08 | 0.21 |

Total about 9.9B training tokens. Exact duplicates dropped: 17.6k (cyber), 333k (code), 743k (math).
`cyber-public` = MITRE ATT&CK, CWE, CAPEC, CISA KEV, Sigma rules, NVD CVEs (built by `fetch_cyber_public.py`, cached in `data/raw/`).

## Tokenizer (`data_v2/tokenizer.json`)
- Byte-level BPE, **32,768 learned tokens + 64 reserved special slots = model vocab 32,832** (`config.MODEL_VOCAB_SIZE`, multiple of 64).
- Trained on a character mix of cyber 25 / general 28 / hindi 20 / code 17 / math 10 (`TOKENIZER_MIX`).
- Special tokens (appended by `add_special_tokens.py`, ids unchanged for everything else): `<|endoftext|>`=0, `<|system|>`=32768, `<|user|>`=32769, `<|assistant|>`=32770, `<|tools|>`=32771, `<|tool_call|>`=32772, `<|tool_result|>`=32773, `<|end|>`=32774, then `<|reserved_0..56|>`. They are reserved for later SFT / function calling; pretraining never emits them. `decode` hides them unless `skip_special_tokens=False`.
- `tokenizer_plain_32768.json` is a backup of the tokenizer before the specials were added.
- Tokens per word (ours vs GPT-2): cyber 1.97 vs 2.38, general 1.44 vs 1.34, hindi 1.39 vs 7.41, code 3.07 vs 4.79, math 1.79 vs 2.06. About 26% of the vocab contains Devanagari.
- Digits are split into chunks of 3. Never retrain it once token files exist: `make_data.sh` reuses an existing `tokenizer.json` for that reason.
- Decision: kept at 32,768 (a bigger vocab such as 49K/65K would grow the embedding share from 17% to 23-28% of a 150M model).

## Model and context
**Locked main run: `70m`** (68.2M params: 16 layers, 8 heads, d_model 512) on **4B tokens** (7,629 steps of 524,288 tokens); these are the `train.py` defaults. Other configs: `50m` (48.9M), `100m` (110.2M), `150m` (152.6M), `tiny`. Default `ctx_len` is **4096** (documents are short, so most windows pack several of them). Longer context costs compute: roughly +18% at 2048, +55% at 4096, +128% at 8192 versus 1024.

## Quality (`quality_report.py --data-dir data_v2 --docs 3000`, report in `data_v2/quality_report.json`)
- English clean. Cyber: ~29% of pages contain no security vocabulary (kept on purpose, Primus-FineWeb is not filtered further); ~0.5% mostly CJK; some "Skip to Main Content"-style boilerplate.
- Hindi mostly clean (~1% share repeated news sidebar sentences, 0.6% wrong script).
- Code: real Python/JS; ~2% have CJK comments. The "repetitive" flag is not meaningful for code.
- Math: weakest. ~3-5% of docs carry forum/patent boilerplate ("OpenStud", "GMAT Club Tests", "BRIEF DESCRIPTION OF THE DRAWINGS"); documents are long (median ~1,400 tokens).
- Nothing serious enough to rebuild. An optional cleanup would strip those known lines and need a re-prep (~1 h per domain).

## One-time step for the cyber domain (done)
Primus is gated PER DATASET: accept the terms on the Hugging Face pages of Primus-FineWeb and Primus-Seed, then `hf auth login` with a read token in your own terminal (never in chat or in this repo).

## Build everything
```bash
OUT=data_v2 ./make_data.sh            # pools: cyber 2.2B, general 3.5B, hindi 1.2B, code 1.5B, math 1.5B
OUT=data_small POOL_CYBER=60_000_000 POOL_GENERAL=80_000_000 POOL_HINDI=24_000_000 POOL_CODE=20_000_000 POOL_MATH=16_000_000 TRAIN=200_000_000 ./make_data.sh   # small trial build
```
Steps: fetch public cyber corpus -> train tokenizer (skipped if it exists) -> check tokenizer -> five parallel `prep_data.py` jobs (logs in `$OUT/prep_*.log`) -> verify. Then `python add_special_tokens.py` if building a fresh tokenizer.
NVD (445k CVEs) is rate-limited by the NVD API (~25 min the first time, resumable).

## The scripts
| Script | Does |
|---|---|
| `fetch_cyber_public.py [--nvd]` | Converts public cyber standards/feeds to text docs in `data/raw/cyber_public.jsonl` |
| `train_tokenizer.py` | Byte-level BPE, 32,768 vocab, mix from `TOKENIZER_MIX` |
| `add_special_tokens.py` | Appends the named + reserved special tokens up to `N_RESERVED`; no-op if already applied |
| `check_tokenizer.py` | tokens/word per domain vs GPT-2, exact round-trip test |
| `prep_data.py --domain D --tokens N` | Streams sources (several splits round-robin, e.g. py/js), drops short/duplicate docs, holds out ~0.5% of docs for validation by hash, tokenizes, writes `.bin` + `meta.json` |
| `verify_data.py --train-tokens N` | Checks ids/vocab/doc lengths/sample text and **epochs per domain** for the planned run |
| `quality_report.py` | Samples docs per domain and flags low letter ratio, repetition, boilerplate, wrong script, off-topic cyber |
| `train.py --mix ...` | Picks each sequence's domain with probability = mix, then takes that domain's next window from a shuffled, non-overlapping order |

## Design decisions (so you can change them knowingly)
- **Hindi-aware word splitting.** GPT-2's regex cuts Hindi at every vowel sign; our pre-tokenizer keeps letters+marks together.
- **Cost of that:** English is slightly less efficient than GPT-2 (1.44 vs 1.34 tokens/word); a 32K vocab shared across five domains is a compromise.
- **Validation is held out per document by hash**, never from the start of a source.
- **Only exact duplicates are removed**, plus a 100-character minimum. No near-duplicate (MinHash) filtering. Sources are filtered upstream (FineWeb-Edu, FineWeb-2, Primus, UltraData L2).
- **Default mix 30/40/12/10/8** (cyber/general/hindi/code/math) is a starting point, not a tested optimum.
- **Code is Python and JavaScript only** (other UltraData-Code languages exist: cpp, java, go, rust, sh, ...). Shell/PowerShell for security work is not included.
- **Possible extra sources, not added:** NVIDIA `Nemotron-Pretraining-Indic-Specialized-v1` (Hindi, see discussions/2026-12-11_nemotron-datasets.md), UltraData L3 synthetic, Kaggle text datasets, vx-underground documents (the site is behind a Cloudflare challenge; manual downloads of documents only, never malware samples).
- **Hindi cyber data does not exist yet** (translation idea not implemented).
- **Evaluation sets** (CTIBench, AthenaBench, CTIArena) are NOT in training data. Primus-Reasoning and Primus-Instruct are kept out of pretraining (SFT stage only; Primus-Reasoning is built from CTI-Bench tasks and would contaminate scores).
- **Tokenizer sampling is balanced across a domain's sources** (by characters), so the large NVD set cannot crowd out Primus.

## Licenses / terms
FineWeb-Edu, FineWeb-2, Primus: ODC-By. MITRE ATT&CK/CWE/CAPEC: free with MITRE's copyright notice. CISA KEV and NVD: US-government public data. Sigma rules: Detection Rule License 1.1. OpenBMB UltraData-Code/Math: check the dataset cards for their licenses and for the licenses of the underlying sources before redistributing a trained model or the data.

## Known quirk
Python 3.14 + Hugging Face streaming can leave the process hanging after it finishes; the scripts call `os._exit(0)` at the end once everything is saved.
