# ML Frameworks & Flash Attention — Where They Sit in the LLM Stack

This document answers one question: *what does the software stack look like, and where do Flash Attention, PyTorch, CUDA, and the other popular ML tools fit?*

The key distinction throughout: **the tokenizer and transformer layers describe what the model computes. The frameworks describe how that computation runs on hardware.**

---

## 1. The Full Inference Pipeline (user → model → user)

```mermaid
flowchart TD
    U[User text input] --> T1[Tokenizer — ENCODE<br/>Text → token ID sequence]
    T1 --> E[Embedding lookup<br/>token ID → 512-dim float vector]
    E --> L1[Transformer Layer 1<br/>Attention + MLP]
    L1 --> L2[Transformer Layer 2<br/>Attention + MLP]
    L2 --> LN[... × 16 layers total]
    LN --> P[Final linear projection<br/>512-dim → 32,832 logits]
    P --> S[Softmax → probability distribution<br/>over 32,832 vocabulary entries]
    S --> Sample[Sampling / argmax<br/>pick next token ID]
    Sample --> T2[Tokenizer — DECODE<br/>token ID → text piece]
    T2 --> OUT[Append to output text]
    OUT --> |"Loop until &lt;|endoftext|&gt; or max tokens"| E

    style T1 fill:#ff4f00,color:#fff
    style T2 fill:#ff4f00,color:#fff
    style E fill:#3b8beb,color:#fff
    style S fill:#3dba74,color:#fff
```

The tokenizer runs **twice per generation**: once at the start (encode the prompt) and once per output step (decode each new token ID). The neural network — embeddings, 16 transformer layers, final projection — lives entirely between those two tokenizer calls.

---

## 2. The Pretraining Pipeline (offline, no user)

During pretraining the tokenizer runs even earlier — once, over the entire raw corpus, before training begins:

```mermaid
flowchart LR
    A[Raw text corpus<br/>~hundreds of GB] --> B[Clean + dedup<br/>MinHash, heuristics]
    B --> C[Tokenizer — offline<br/>encode everything to uint16 IDs]
    C --> D[.bin shard files<br/>data_v2/cyber/00001.bin ...]
    D --> E[DataLoader<br/>reads shuffled 4096-token windows]
    E --> F[Forward pass<br/>embedding → 16 layers → logits]
    F --> G["Cross-entropy loss<br/>on the correct next token"]
    G --> H[Backward pass<br/>gradients → AdamW update]
    H --> |"7,629 steps"| E

    style C fill:#ff4f00,color:#fff
    style F fill:#3b8beb,color:#fff
```

The model never reads raw text. It reads token IDs, 4,096 at a time, from the binary shard files produced by the tokenizer offline pass.

---

## 3. Inside a Transformer Layer — Where Flash Attention Lives

Each of the 16 transformer layers has two sub-modules: **Multi-Head Self-Attention** and **MLP (SwiGLU)**. Flash Attention is an optimized implementation of the attention sub-module.

```mermaid
flowchart TD
    IN[Input: residual stream<br/>shape: batch × 4096 × 512] --> LN1[RMSNorm — fp32, eps 1e-5]
    LN1 --> QKV[Linear projections<br/>Q, K, V — no bias]
    QKV --> ATTN{Attention computation}

    ATTN --> STD[Standard attention<br/>Materialize full 4096×4096 matrix<br/>in HBM — slow, memory hungry]
    ATTN --> FA[Flash Attention<br/>Tiled computation in SRAM<br/>Same result, faster]

    STD -.->|"not used"| skip
    FA --> O[Output projection]
    O --> ADD1[Residual add]
    ADD1 --> LN2[RMSNorm]
    LN2 --> MLP[SwiGLU MLP<br/>512 → 1408 → 512]
    MLP --> ADD2[Residual add]
    ADD2 --> OUT[Output: residual stream<br/>shape: batch × 4096 × 512]

    style FA fill:#3dba74,color:#fff
    style STD fill:#e05263,color:#fff
```

### What Flash Attention actually does differently

Standard attention computes: `Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V`

For a 4,096-token sequence with 8 heads, that `QKᵀ` matrix is `4096 × 4096 × 8 = 134 million` float values — about **512 MB** per layer, per batch item. This has to be written to and read from GPU High Bandwidth Memory (HBM) repeatedly during the softmax and V multiplication.

Flash Attention computes **exactly the same result** using a blocked (tiled) algorithm that keeps the intermediate matrix in fast SRAM (on-chip cache, ~192 KB on A100), never materializing the full matrix in HBM. The result:

| | Standard Attention | Flash Attention |
|---|---|---|
| HBM reads/writes | O(n²) | O(n) |
| Peak memory per layer | ~512 MB at ctx 4096 | ~O(n) — much less |
| Throughput | baseline | higher, depends on GPU and length |
| Mathematical result | identical | identical |

Your model uses Flash Attention via PyTorch's `F.scaled_dot_product_attention`, which automatically dispatches to the Flash Attention kernel when running on CUDA with the right input shapes.

---

## 4. The Full GPU Software Stack

```mermaid
flowchart BT
    GPU["GPU Hardware<br/>A100 / H100 / RTX<br/>(CUDA cores + Tensor Cores + HBM)"]
    CUDA["CUDA + cuDNN + cuBLAS<br/>NVIDIA kernel libraries<br/>(matrix multiply, convolution, etc.)"]
    PT["PyTorch<br/>Tensor ops, autograd,<br/>optimizers, DataLoader"]
    TC["torch.compile<br/>Fuses ops into single CUDA kernels<br/>(removes Python overhead)"]
    FA["Flash Attention kernel<br/>(inside F.scaled_dot_product_attention)"]
    MODEL["Your model code<br/>model.py — GPT class<br/>RMSNorm, RoPE, SwiGLU, CausalSA"]
    TRAIN["train.py<br/>training loop, checkpoint,<br/>eval, grad clip, AdamW"]

    GPU --> CUDA --> PT --> TC
    PT --> FA
    TC --> MODEL
    FA --> MODEL
    MODEL --> TRAIN
```

For hextech (single GPU, 70M params), **you use only the stack above**: PyTorch, CUDA, Flash Attention and torch.compile. The distributed training tools below are only needed once you scale to multi-GPU or multi-node runs.

---

## 5. Framework Landscape — What's Used at What Scale

```mermaid
quadrantChart
    title ML frameworks by scale and role
    x-axis Small model / Single GPU --> Large model / Multi-GPU cluster
    y-axis Low-level kernel --> High-level abstraction
    quadrant-1 High-level + Large scale
    quadrant-2 High-level + Small scale
    quadrant-3 Low-level + Small scale
    quadrant-4 Low-level + Large scale

    CUDA: [0.05, 0.05]
    Flash Attention: [0.1, 0.2]
    PyTorch: [0.3, 0.45]
    torch.compile: [0.35, 0.35]
    HF Tokenizers: [0.2, 0.75]
    HF Transformers: [0.45, 0.8]
    DeepSpeed ZeRO: [0.75, 0.55]
    FSDP: [0.8, 0.5]
    Megatron-LM: [0.9, 0.3]
    hextech target: [0.3, 0.6]
```

| Framework | What it does | Used in hextech? |
|-----------|-------------|-----------------|
| **CUDA** | GPU kernel execution layer | Yes — via PyTorch |
| **cuBLAS / cuDNN** | Optimized matmul and conv kernels | Yes — via PyTorch |
| **PyTorch** | Tensors, autograd, optimizers | Yes — `train.py`, `model.py` |
| **Flash Attention** | Fast attention kernel in SRAM | Yes — `F.scaled_dot_product_attention` |
| **torch.compile** | Fuses Python ops → single CUDA kernel | Yes — `--compile` flag in `train.py` |
| **HF tokenizers** | Train and run BPE tokenizer | Yes — `data_v2/tokenizer.json` |
| **HF Transformers** | Pre-built model + training code | No — hextech is from scratch |
| **FSDP** | Shards model params across GPUs | No — single GPU |
| **DeepSpeed ZeRO** | ZeRO optimizer + sharding | No — single GPU |
| **Megatron-LM** | Tensor/pipeline parallelism | No — 70M fits on one GPU |
| **vLLM / TGI** | Optimized inference serving | Not yet — post-training |
| **TRL** | SFT / DPO / GRPO training | Future — SFT phase |

---

## 6. What torch.compile Actually Does

`--compile` in `train.py` calls `torch.compile(model)`. It traces the model's computation graph using TorchDynamo and then:

1. **Identifies fusion opportunities** — sequences of ops like `RMSNorm → dropout → add` that can be merged into one CUDA kernel, eliminating intermediate HBM reads/writes.
2. **Emits optimized Triton kernels** — JIT-compiled GPU kernels specifically shaped for your model's dimensions (batch=16, seq=4096, d_model=512).
3. **Removes Python interpreter overhead** — the graph runs entirely on the GPU without Python dispatching each op.

The speedup for hextech is unmeasured; the speed test will show it. The first step takes 30–60 seconds for compilation; every subsequent step runs the compiled version.

```mermaid
sequenceDiagram
    participant P as Python / train.py
    participant D as TorchDynamo
    participant T as Triton compiler
    participant G as GPU

    P->>D: forward(x) — first call
    D->>D: Trace computation graph
    D->>T: Compile graph to Triton kernel
    T->>G: JIT kernel for A100 / H100
    G-->>P: Output + timing

    P->>G: forward(x) — all subsequent calls
    G-->>P: Runs compiled kernel directly
    Note over P,G: Python overhead eliminated
```

---

## 7. Precision in `train.py`

The forward pass runs under `torch.autocast` in bf16, while weights and AdamW state stay in fp32. The script also sets:

```python
torch.backends.cuda.matmul.allow_tf32 = True
```

TF32 is a faster, lower-precision mode for **fp32** matrix multiplies on A100 and later GPUs. Under bf16 autocast the large matmuls are already bf16, so this line has little effect.

```mermaid
flowchart LR
    W["fp32 weights"] --> F["bf16 forward and backward<br/>via autocast"]
    F --> L["fp32 loss"]
    L --> O["fp32 AdamW state and update"]
    O --> W
```

---

*Part of the hextech learning guide. See [`learn/index.html`](index.html) for the full pipeline and [`learn/tokenizer.md`](tokenizer.md) for the tokenizer deep dive.*
