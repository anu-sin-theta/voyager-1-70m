# Prefill, Decode, and the KV Cache — LLM Inference Deep Dive

Inference is what happens after training is complete — when a user sends a prompt and the model generates a response. It has two structurally different phases: **prefill** and **decode**. Understanding them explains why large models feel fast to start but slow per token, and why memory is the bottleneck, not compute.

---

## 1. Where Prefill and Decode Sit in the Pipeline

```mermaid
flowchart LR
    subgraph "Tokenizer layer"
        ENC[Encode<br/>Prompt text → token ID sequence]
        DEC[Decode<br/>Token ID → text piece<br/>× N times]
    end

    subgraph "Neural network"
        PRE[PREFILL<br/>All prompt tokens in parallel<br/>Compute + populate KV cache]
        GEN[DECODE LOOP<br/>One token per step<br/>Read KV cache + append]
    end

    ENC --> PRE
    PRE --> |"First new token ID"| GEN
    GEN --> |"Append → re-enter loop"| GEN
    GEN --> |"Each token ID"| DEC
    GEN --> |"&lt;|endoftext|&gt; or max_tokens"| STOP[Stop]

    style PRE fill:#3b8beb,color:#fff
    style GEN fill:#ff4f00,color:#fff
    style STOP fill:#3dba74,color:#fff
```

Neither phase exists during **pretraining**. Training always processes full sequences of 4,096 tokens in parallel with teacher-forcing (the correct next token is always fed in, not the model's own prediction). Prefill and decode are inference-only concepts.

---

## 2. Prefill Phase

The model receives all prompt token IDs at once and processes them in a single forward pass through all 16 transformer layers.

```mermaid
sequenceDiagram
    participant U as User prompt
    participant E as Embedding table
    participant L as 16 × Transformer layers
    participant K as KV Cache (GPU memory)
    participant S as Softmax + sampling

    U->>E: Token ID sequence [t₁, t₂, ..., tₙ]
    E->>L: Input embeddings<br/>shape: [1, n, 512]
    Note over L: All n positions processed in PARALLEL<br/>(batched matrix multiplications)
    L->>K: Store K, V vectors for every position<br/>16 layers × 2 × n × 64 floats
    L->>S: Logits for position n (last token)<br/>shape: [1, 32832]
    S->>U: First new token ID tₙ₊₁
```

**Key property:** Because all prompt tokens are processed together, attention is computed as a single matrix multiply — this is compute-bound, saturating the GPU's Tensor Cores. The bottleneck is FLOP throughput, not memory bandwidth.

**Time to first token (TTFT)** is determined by prefill length. A 2,000-token prompt takes ~2× longer prefill than a 1,000-token prompt.

### KV Cache populated during prefill

For each of the 16 transformer layers, the model computes a key vector K and value vector V for every prompt token position. These are stored in the KV cache:

```
KV cache size after prefill of n tokens:
  = 16 layers × 2 tensors (K, V) × n positions × 8 heads × 64 head_dim × 2 bytes (bf16)
  = 16 × 2 × n × 8 × 64 × 2
  = 32,768 × n bytes
  ≈ 32 KB per token

For a full 4,096-token context:
  = 32,768 × 4,096 ≈ 128 MB
```

This is why long contexts are expensive: the KV cache grows linearly with context length and must stay in GPU HBM throughout generation.

---

## 3. Decode Phase

After prefill, the model enters the decode loop. Each step generates exactly one new token.

```mermaid
flowchart TD
    A[New token ID tₙ₊₁<br/>from previous step] --> B[Embedding lookup<br/>shape: 1 × 1 × 512]
    B --> C[Layer 1: Self-Attention]
    C --> D{KV Cache hit}
    D --> |"Read all K, V from positions 1..n"| E[Attention over full context<br/>Q is 1×64, K/V are n×64]
    E --> F[Append new K, V to cache<br/>Cache grows by 1 position]
    F --> G[MLP + residual]
    G --> H[... × 16 layers]
    H --> I[Final projection<br/>512 → 32,832 logits]
    I --> J[Sample next token ID tₙ₊₂]
    J --> |"Loop back"| A
    J --> |"ID == &lt;|endoftext|&gt;"| K[End generation]

    style D fill:#9b6dff,color:#fff
    style K fill:#3dba74,color:#fff
```

**Key property:** Each decode step processes only 1 token, but must read the full KV cache (all previous positions) and all 16 layers of model weights from HBM. This is **memory-bandwidth-bound** — the bottleneck is how fast bytes can be moved from GPU memory to compute units, not how many FLOPs are available.

---

## 4. Compute-Bound vs Memory-Bound — The Core Distinction

```mermaid
quadrantChart
    title GPU bottleneck by operation type
    x-axis Low arithmetic intensity --> High arithmetic intensity
    y-axis Memory bandwidth limited --> Compute limited
    quadrant-1 Compute-bound + High intensity
    quadrant-2 Memory-bound + High intensity
    quadrant-3 Memory-bound + Low intensity
    quadrant-4 Compute-bound + Low intensity

    Prefill large batch: [0.85, 0.85]
    Prefill single prompt: [0.6, 0.6]
    Decode single token: [0.1, 0.15]
    Embedding lookup: [0.05, 0.05]
    Flash Attention tiled: [0.75, 0.8]
    Softmax alone: [0.2, 0.2]
```

| Phase | Bottleneck | What limits speed | What you can do |
|-------|-----------|-------------------|-----------------|
| Prefill | Compute (FLOP) | Matrix multiply throughput | Batch multiple prompts; use bf16/TF32 |
| Decode | Memory bandwidth | HBM read speed (weights + KV cache) | Quantize weights; speculative decoding |

On an A100 80GB: about 312 TFLOP/s of bf16 compute and about 2 TB/s of memory bandwidth. One decode step reads about 140 MB of weights, roughly 0.07 ms, so the bandwidth ceiling for a single request is in the thousands of tokens per second. A model this small will run well below that because of per-step software overhead. Memory bandwidth is the real limit for large models, whose weights are tens or hundreds of GB.

---

## 5. KV Cache — Memory Layout and Size

The KV cache is the central data structure of inference. It trades memory for compute: once a K/V is computed, it is never recomputed, only read.

```mermaid
flowchart LR
    L1["Layer 1<br/>K and V, 8 x n x 64"] --- L2["Layer 2<br/>K and V"] --- D["..."] --- L16["Layer 16<br/>K and V"] --- T["about 32 KB<br/>per token in bf16"]
```

For hextech (70M, 8 heads, head_dim=64, 16 layers):

| Context tokens | KV cache size |
|---------------|--------------|
| 512 | 16 MB |
| 1,024 | 32 MB |
| 2,048 | 64 MB |
| 4,096 (max) | 128 MB |

On a 24 GB GPU, the 70M model weights take ~140 MB (bf16). KV cache at max context is 128 MB. Total headroom is ~23.7 GB — meaning you can run ~180 parallel inference requests at max context before running out of VRAM. This is what production serving frameworks like vLLM manage automatically.

---

## 6. Prefill vs Decode — Side-by-Side Comparison

```mermaid
flowchart LR
    subgraph PREFILL["PREFILL — parallel, compute-bound"]
        direction TB
        P1[All n prompt tokens enter simultaneously]
        P2[Attention: n × n matrix — full context]
        P3[KV cache written for all n positions]
        P4[Output: logits for position n only]
        P5[Bottleneck: Tensor Core FLOP throughput]
    end
    subgraph DECODE["DECODE — sequential, memory-bound"]
        direction TB
        D1[One new token enters per step]
        D2[Attention: 1 × n — query vs all cached K/V]
        D3[KV cache: one new row appended per step]
        D4[Output: logits for new position]
        D5[Bottleneck: HBM read bandwidth]
    end

    PREFILL --> DECODE

    style PREFILL fill:#1c2d4a,stroke:#3b8beb
    style DECODE fill:#2d1c1c,stroke:#ff4f00
```

---

## 7. Why This Matters for hextech

The current `generate()` in `model.py` **has no KV cache**. It re-runs the full forward pass for every new token. At sequence length n each step costs O(n²) in attention instead of O(n), so generating n tokens costs O(n³) instead of O(n²). This affects only generation, not training. The speedup from adding a cache has not been measured.

```mermaid
flowchart LR
    subgraph NOW["Without cache: current generate()"]
        B["step 100<br/>100 x 100 attention"] --> C["step 200<br/>200 x 200"] --> D["step 500<br/>500 x 500"]
    end
    subgraph CACHE["With KV cache"]
        G["step 100<br/>1 x 100 attention"] --> H["step 200<br/>1 x 200"] --> I["step 500<br/>1 x 500"]
    end
```

The RunPod speed test measures training speed, not inference.

---

## 8. Speculative Decoding (Advanced — 2026)

A technique that partially breaks the memory-bandwidth bottleneck of decode. A small draft model generates 4–8 tokens per step cheaply, then the large model verifies all of them in a single (parallelizable) forward pass. If the large model agrees with the draft, all tokens are accepted; if not, the first disagreement is taken and drafting restarts. Net result: 2–4× decode speedup with zero quality loss.

It is simplest with a draft model that shares the tokenizer. For hextech this would mean training a small 10M or 20M model on the same tokenizer, then pairing it with the 70M model at inference time.

---

*Part of the hextech learning guide. See [`learn/index.html`](index.html) for the full pipeline, [`learn/tokenizer.md`](tokenizer.md) for the tokenizer deep dive, and [`learn/frameworks.md`](frameworks.md) for the GPU software stack.*
