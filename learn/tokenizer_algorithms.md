# Tokenizer Algorithms — Four Families Compared

There are four fundamentally different families of tokenizer algorithms. They differ in how the vocabulary is built, what objective they optimize, and how robust they are to unseen input. The hextech tokenizer uses **Byte-level BPE**, the same algorithm as GPT-2, GPT-4, and Llama 3.

---

## 1. The Four Families at a Glance

```mermaid
flowchart TD
    ROOT[Tokenizer algorithm families] --> BPE[Byte-Pair Encoding<br/>BPE]
    ROOT --> WP[WordPiece]
    ROOT --> UNI[Unigram<br/>Language Model]
    ROOT --> NAIVE[Naive extremes]

    BPE --> BPE_EX[GPT-2, GPT-4<br/>Llama 2/3, hextech]
    WP --> WP_EX[BERT, DistilBERT<br/>Electra]
    UNI --> UNI_EX[T5, XLNet<br/>Albert]
    NAIVE --> NAIVE_EX[Word-level: early NLP<br/>Char/byte-level: fallback]

    style BPE fill:#ff4f00,color:#fff
    style BPE_EX fill:#ff4f00,color:#fff
```

---

## 2. Byte-Pair Encoding (BPE) — What hextech uses

**Direction:** bottom-up. Start small, merge up.

**Core idea:** initialize with the smallest possible units (bytes or characters), then repeatedly merge the most frequent adjacent pair into one new symbol.

```mermaid
flowchart LR
    A[Base alphabet<br/>256 byte symbols] --> B[Count all adjacent pairs<br/>in entire corpus]
    B --> C[Merge most frequent pair<br/>add to vocabulary]
    C --> D{vocab_size<br/>reached?}
    D -- No --> B
    D -- Yes --> E[Frozen vocabulary<br/>+ ordered merge list]

    style E fill:#ff4f00,color:#fff
```

**Objective:** maximize compression of corpus — most frequent patterns become single tokens, minimizing average sequence length.

**Deterministic:** yes. One string has exactly one segmentation. The merge list is applied in fixed rank order.

**Variants:**

| Variant | Base units | Used by |
|---------|-----------|---------|
| Char-level BPE | Unicode characters | GPT-2 original design intention |
| Byte-level BPE | All 256 bytes | GPT-2 (actual), GPT-4, Llama 2/3, hextech |
| Tiktoken | Bytes, regex pre-split | GPT-4, Llama 3, o1 |

**Zero OOV guarantee:** byte-level BPE only. Because every byte is in the base alphabet, any UTF-8 input is encodable — no unknown-token fallback needed.

**When to use:** building a model from scratch where multilingual coverage and no OOV are requirements. This is why hextech uses it.

---

## 3. WordPiece — BERT's algorithm

**Direction:** bottom-up. Start small, merge up.

**Core idea:** like BPE, but the merge selection criterion is different. Instead of picking the pair that appears most often, it picks the pair whose merge **most increases the likelihood of the training data** under a unigram language model.

```mermaid
flowchart LR
    A[Initialize with characters] --> B[For every adjacent pair AB:<br/>compute score = freq_AB / freq_A × freq_B]
    B --> C[Merge the pair with highest score<br/>not just highest frequency]
    C --> D{vocab_size reached?}
    D -- No --> B
    D -- Yes --> E[Frozen vocabulary]
```

**Scoring formula:** `score(A, B) = freq(AB) / (freq(A) × freq(B))`

This penalizes merging two very common pieces just because they appear together — it prefers merges that are informationally surprising (i.e., the pair occurs together much more than chance would predict). It tends to produce a vocabulary where common morphological units (prefixes, suffixes) are preserved.

**Marks continuation pieces** with a `##` prefix: `playing` → `play` + `##ing`. The `##` signals "this piece is not a word start."

**Key difference from BPE:**
- BPE: greedy frequency maximization
- WordPiece: greedy likelihood maximization

**OOV handling:** WordPiece operates on characters, not bytes. Characters outside the base alphabet (which is not guaranteed to be all bytes) produce `[UNK]`. This is why BERT models occasionally output `[UNK]` on unusual input.

**Used by:** BERT, DistilBERT, Electra, most Google encoder-only models.

---

## 4. Unigram Language Model — SentencePiece's approach

**Direction:** top-down. Start big, prune down.

**Core idea:** the opposite of BPE and WordPiece. Begin with a large candidate vocabulary (all substrings up to some length, or a BPE-initialized set), then repeatedly **remove** the token whose deletion causes the smallest increase in training data loss. Repeat until the target size is reached.

```mermaid
flowchart LR
    A[Huge initial vocabulary<br/>all substrings up to length L] --> B[Compute: for each token,<br/>how much does removing it hurt<br/>corpus log-likelihood?]
    B --> C[Remove the least useful 10–20%<br/>of vocabulary entries]
    C --> D{vocab_size reached?}
    D -- No --> B
    D -- Yes --> E[Probabilistic vocabulary<br/>+ per-token log-probabilities]

    style E fill:#9b6dff,color:#fff
```

**Probabilistic segmentation:** a string can be segmented in multiple valid ways, each with a probability. At encode time, the Viterbi algorithm finds the maximum-probability segmentation. As a regularization trick during training, you can **sample** a segmentation probabilistically — the same word gets tokenized differently each epoch, reducing overfit on specific tokenizations.

**No pre-tokenizer needed:** SentencePiece (which implements Unigram) treats the input as a raw byte stream, with whitespace as a normal character (prefix `▁` marks space). It doesn't need a word-boundary regex.

**OOV handling:** like byte-level BPE, the base units include all bytes, so there is a fallback, but the probabilistic framing handles it differently.

**Used by:** T5, XLNet, Albert and many multilingual models. (Llama 1 and 2 also use SentencePiece, but in BPE mode, not Unigram.)

---

## 5. Naive Extremes — Word-level and Char/Byte-level

```mermaid
flowchart LR
    subgraph WORD["Word-level (too big)"]
        W1[Vocabulary entry<br/>per unique word]
        W2[vocab_size: 50K–500K]
        W3[OOV: frequent and fatal]
        W4[Embedding table: huge]
    end
    subgraph CHAR["Char or byte-level (too small)"]
        C1[Vocabulary entry<br/>per character or byte]
        C2[vocab_size: 128–256]
        C3[OOV: impossible]
        C4[Sequences: very long<br/>10–20× longer than BPE]
    end
    subgraph BPE2["BPE sweet spot"]
        B1[vocab_size: 32K–128K]
        B2[No OOV with byte base]
        B3[Sequence length: moderate]
    end

    WORD --> BPE2
    CHAR --> BPE2

    style BPE2 fill:#1a2a1a,stroke:#3dba74
```

**Word-level problems:**
- Vocabulary explodes with morphological variation (`run`, `running`, `runner`, `ran`, `runs` = 5 entries)
- Any word not seen in training → `[UNK]`
- Languages with rich inflection (Hindi, Turkish, Finnish) are especially broken
- For 70M params, a 500K-word vocabulary would use more parameters than the entire transformer

**Char/byte-level problems:**
- Sequences are 4–10× longer than BPE equivalents
- The model must attend over vastly more tokens to learn the same relationships
- 4,096 tokens = ~400 English words, far less useful context
- Training compute cost scales with sequence length squared in attention

---

## 6. Side-by-Side Comparison

```mermaid
quadrantChart
    title Tokenizer algorithms — robustness vs compression
    x-axis Low vocabulary efficiency --> High vocabulary efficiency
    y-axis Brittle on unseen input --> Robust to unseen input
    quadrant-1 Robust + Efficient
    quadrant-2 Robust + Inefficient
    quadrant-3 Brittle + Inefficient
    quadrant-4 Brittle + Efficient

    "Byte-level BPE (hextech)": [0.85, 0.95]
    "WordPiece (BERT)": [0.75, 0.6]
    "Unigram (SentencePiece)": [0.8, 0.85]
    "Char-level": [0.1, 0.9]
    "Word-level": [0.95, 0.05]
    "Tiktoken (GPT-4)": [0.9, 0.95]
```

| Property | Byte-BPE | WordPiece | Unigram | Char/byte | Word-level |
|----------|----------|-----------|---------|-----------|------------|
| Direction | Bottom-up | Bottom-up | Top-down | — | — |
| Merge criterion | Max frequency | Max likelihood gain | Min loss on removal | No merges | No merges |
| OOV tokens | Never (byte base) | Possible | Rare (byte base) | Never | Very common |
| Segmentation | Deterministic | Deterministic | Probabilistic | Deterministic | Deterministic |
| Continuation marker | None (implicit space `Ġ`) | `##prefix` | `▁ space` | None | N/A |
| Pre-tokenizer needed | Yes (regex) | Yes (whitespace) | No | No | Yes (whitespace) |
| Used by | GPT-*, Llama 3, hextech | BERT family | T5, Llama 1/2 | Fallback only | Legacy NLP |
| Good for from-scratch | ✓ Best choice | ✗ Encoder models only | ✓ Alternative | ✗ Too long | ✗ Too fragile |

---

## 7. Why hextech chose byte-level BPE

```mermaid
flowchart TD
    REQ1[Requirement:<br/>Multilingual — Hindi + English + code + math] --> BYTE[Byte-level base<br/>Handles Devanagari, emoji,<br/>shellcode, LaTeX — all as bytes]

    REQ2[Requirement:<br/>Decoder-only generative model] --> DET[Deterministic segmentation<br/>One tokenization per input<br/>Consistent during generation]

    REQ3[Requirement:<br/>Cyber domain — CVE IDs,<br/>IP addresses, hex bytes] --> DOM[Domain-specific vocabulary<br/>Frequent patterns trained into merges<br/>CVE-, 0x, exploit, etc.]

    REQ4[Requirement:<br/>Small model 70M params] --> SIZE[32,768 vocab size<br/>Embedding table: 32768×512×2bytes = 32 MB<br/>Fit in parameter budget]

    BYTE --> BPE_CHOICE[Byte-level BPE<br/>tokenizer.json]
    DET --> BPE_CHOICE
    DOM --> BPE_CHOICE
    SIZE --> BPE_CHOICE

    style BPE_CHOICE fill:#ff4f00,color:#fff
```

WordPiece works over characters and can emit `[UNK]` on unusual input, which byte-level BPE avoids. Unigram would also have been workable. Byte-level BPE is the common choice for decoder-only models, and the HuggingFace implementation is fast.

---

## 8. SentencePiece vs HuggingFace Tokenizers — The Toolkit Distinction

Both SentencePiece and the HuggingFace tokenizers library are **toolkits**, not algorithms. They can run different algorithms internally.

```mermaid
flowchart LR
    SP["SentencePiece (Google)"] --> SP_BPE[BPE mode]
    SP --> SP_UNI[Unigram mode]
    SP --> SP_NOTE["No pre-tokenizer needed<br/>Whitespace = regular character<br/>Outputs ▁ prefix"]

    HF["HuggingFace tokenizers (Rust)"] --> HF_BPE[BPE mode ← hextech uses this]
    HF --> HF_WP[WordPiece mode]
    HF --> HF_UNI[Unigram mode]
    HF --> HF_NOTE["Pre-tokenizer required for BPE<br/>Outputs Ġ for space<br/>Faster training (Rust)"]

    style HF_BPE fill:#ff4f00,color:#fff
```

**Key difference:** SentencePiece treats whitespace as a normal character and outputs `▁` (U+2581) as the space marker. HuggingFace byte-level BPE maps the space byte (0x20) to `Ġ` (U+0120) in the byte encoder. The models that use SentencePiece (Llama 1/2, T5) and those that use tiktoken/HF BPE (GPT-*, Llama 3, hextech) are **not tokenizer-compatible** even when their vocabulary sizes are similar.

---

*Part of the hextech learning guide. See [`learn/tokenizer.md`](tokenizer.md) for how the hextech tokenizer was built step by step.*
