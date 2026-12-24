# Tokenizer deep dive: how the hextech BPE tokenizer was built

Everything here comes from `train_tokenizer.py`, `add_special_tokens.py`, `data_v2/tokenizer.json` and the build log. Checked 2026-12-23; an earlier version of this file contained invented values.

---

## 0. The big picture

```mermaid
flowchart LR
    A["400M characters<br/>sampled from 5 domains"] --> B["Split into chunks"]
    B --> C["BPE training<br/>count, merge, repeat"]
    C --> D["Append 64 special tokens"]
    D --> E["Check round-trip<br/>and tokens per word"]
    E --> F["tokenizer.json, frozen"]
    F --> G["Tokenize the corpus<br/>into uint16 .bin files"]
    G --> H["Train the model"]
```

Once tokens are written and a model is trained, the tokenizer cannot change: the embedding table has one row per ID.

---

## Step 1: the corpus sample

400M characters (`--chars 400_000_000` in `make_data.sh`), split by `config.TOKENIZER_MIX`:

```mermaid
pie title Tokenizer training text by characters
    "general" : 28
    "cyber" : 25
    "hindi" : 20
    "code" : 17
    "math" : 10
```

This is deliberately **not** the training mix (cyber 30, general 40, hindi 12, code 10, math 8). Hindi gets a larger share because Devanagari is 3 bytes per character and needs more merges.

---

## Step 2: design choices

| Choice | Value |
|---|---|
| Model | byte-level BPE |
| Vocabulary | 32,768, plus 64 special tokens = 32,832 |
| Normalizer | none (text is encoded exactly as written) |
| Pre-tokenizer | custom split regex, then byte mapping |
| Digits | groups of up to 3 |

The split regex:

```
's|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+
```

It differs from GPT-2's regex in one important way: `\p{M}` (combining marks) is grouped with letters. Hindi vowel signs are combining marks, so GPT-2's regex would cut Hindi words at every vowel sign.

Merges happen only inside one chunk.

---

## Step 3: the base alphabet

The vocabulary starts with `<|endoftext|>` at ID 0 and the 256 byte symbols. Bytes that are not printable are shown as stand-in characters: space appears as `Ġ`, newline as `Ċ`.

Because every byte has an entry, any UTF-8 text can be encoded. There is no unknown token.

---

## Step 4: the training loop

```mermaid
flowchart TD
    A["Each chunk as a list of byte symbols"] --> B["Count all adjacent pairs"]
    B --> C["Take the most frequent pair"]
    C --> D["Add the merged symbol to the vocabulary<br/>record the rule"]
    D --> E["Replace the pair everywhere"]
    E --> F{"32,768 entries?"}
    F -- no --> B
    F -- yes --> G["Ordered list of 32,511 merges"]
```

32,768 = 1 (end of text) + 256 (bytes) + 32,511 (merges).

```python
while len(vocab) < 32_768:
    counts = count_adjacent_pairs(chunks)
    a, b = max(counts, key=counts.get)
    merges.append((a, b))
    vocab[a + b] = len(vocab)
    chunks = merge_everywhere(chunks, a, b)
```

### The first real merges

| Rank | Merge (as bytes) | Text | Meaning |
|---|---|---|---|
| 0 | e0 + a4 | (partial) | first two bytes of most Devanagari characters |
| 1 | space + e0a4 | (partial) | Devanagari at the start of a word |
| 2 | e0 + a5 | (partial) | the other Devanagari block |
| 3 | space + space | two spaces | code indentation |
| 4 | e0a4 + be | `ा` | Hindi vowel sign aa |
| 5 | space + t | ` t` | English word start |
| 6 | 2 spaces + 2 spaces | four spaces | code indentation |
| 7 | space + a | ` a` | |
| 8 | i + n | `in` | |
| 9 | e0a5 + 87 | `े` | Hindi vowel sign e |

Later examples: ` the` is rank 20, ` है` rank 84, ` return` 472, `CVE` 625, ` security` 847, ` vulnerability` 1,205.

The merge list reflects the data: Devanagari, code indentation and English all show up in the first ten rules.

---

## Step 5: special tokens

`add_special_tokens.py` appends 64 tokens after the BPE vocabulary, so existing IDs never change.

| ID | Token |
|---|---|
| 0 | `<\|endoftext\|>` (part of the base vocabulary) |
| 32768 | `<\|system\|>` |
| 32769 | `<\|user\|>` |
| 32770 | `<\|assistant\|>` |
| 32771 | `<\|tools\|>` |
| 32772 | `<\|tool_call\|>` |
| 32773 | `<\|tool_result\|>` |
| 32774 | `<\|end\|>` |
| 32775 to 32831 | `<\|reserved_0\|>` to `<\|reserved_56\|>` |

A special token is matched as a whole and never split by BPE. `decode()` hides special tokens unless you pass `skip_special_tokens=False`.

---

## Step 6: validation

`check_tokenizer.py` checks round-trip on samples and compares with GPT-2's tokenizer. From the build log:

| Domain | Ours, tokens/word | Ours, chars/token | GPT-2, tokens/word | GPT-2, chars/token |
|---|---|---|---|---|
| cyber | 1.97 | 4.25 | 2.38 | 3.51 |
| general | 1.44 | 4.26 | 1.34 | 4.57 |
| **hindi** | **1.39** | 3.64 | **7.41** | 0.68 |
| code | 3.07 | 3.40 | 4.79 | 2.18 |
| math | 1.79 | 3.51 | 2.06 | 3.04 |

Lower tokens per word is better. Training our own tokenizer makes Hindi about 5x cheaper than GPT-2's would. GPT-2 is slightly better only on general English.

Measured again on 1M tokens of each validation file:

| Domain | Tokens/word | Words that fit in 4096 tokens |
|---|---|---|
| general | 1.43 | about 2,860 |
| hindi | 1.38 | about 2,970 |
| cyber | 1.70 | about 2,410 |
| math | 1.71 | about 2,390 |
| code | 3.02 | about 1,360 |

A "word" here means text separated by spaces, so code scores high because `add(a,` counts as one word.

### Real examples

| Text | Tokens | Pieces |
|---|---|---|
| `नमस्ते दुनिया` | 4 | `नम` `स्त` `े` ` दुनिया` |
| `The vulnerability allows remote code execution.` | 7 | `The` ` vulnerability` ` allows` ` remote` ` code` ` execution` `.` |
| `CVE-2024-1234 affects the Linux kernel` | 11 | `CVE` `-` `202` `4` `-` `123` `4` ` affects` ` the` ` Linux` ` kernel` |

---

## Step 7: freeze

```mermaid
flowchart TD
    A["ID 1234 in tokenizer"] --> B["Row 1234 of the embedding table"]
    B --> C["Training shapes that row"]
    D["Retrain the tokenizer"] --> E["ID 1234 now means another piece"]
    E --> F["Row and token no longer match"]
```

The reserved special tokens are the one safe way to add meaning later, because their rows already exist.

---

## The real code

```python
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(SPLIT), behavior="isolated", invert=False),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
])
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=32_768, special_tokens=["<|endoftext|>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(documents, trainer)
tok.save("data_v2/tokenizer.json")
```

---

## Common questions

**Can I use Llama 3's tokenizer?** Yes. With about 128,000 entries at width 512 the embedding table alone would be about 65M parameters, nearly the whole 68M model.

**Why not train the tokenizer on everything?** Pair frequencies settle long before billions of tokens, so more text mostly costs time.

**Why is the first merge Devanagari?** Most Hindi characters start with the same two bytes, so that pair appears once per character. An English pair has to compete with all the other English pairs.

---

*See also [`index.html`](index.html), [`tokenizer_algorithms.md`](tokenizer_algorithms.md) and [`training.md`](training.md).*
