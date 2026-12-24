# Training: loss, gradients, optimizers, and what replaced the vanilla transformer

Written 2026-12-23. Part A describes what `train.py` and `model.py` do today. Parts B and C describe newer methods, with sources, and say which ones hextech uses (most of them, it does not).

---

## Part A: the training loop

### A1. Where each piece sits

```mermaid
flowchart TD
    D["data_v2/*/train.bin<br/>uint16 token IDs"] --> B["train_batch<br/>x: 16 x 4096, y: x shifted by one"]
    B --> E["Embedding lookup<br/>16 x 4096 x 512"]
    E --> T["16 decoder blocks"]
    T --> H["RMSNorm + output head<br/>16 x 4096 x 32,832 logits"]
    H --> L["Cross-entropy loss<br/>one scalar"]
    L --> G["loss.backward()<br/>gradient for every weight"]
    G --> A{"8 micro-batches<br/>accumulated?"}
    A -- no --> B
    A -- yes --> C["Clip gradient norm to 1.0"]
    C --> O["AdamW step<br/>weights change here"]
    O --> Z["zero_grad, next step"]
    Z --> B
```

Loss, backward pass and optimizer exist only in training. Inference stops at the logits.

| Quantity | Value in the locked run |
|---|---|
| Tokens per optimizer step | 524,288 (8 x 16 x 4096) |
| Optimizer steps | 7,629 |
| Total tokens | 4B |
| Warmup | 152 steps |
| Peak / final learning rate | 1e-3 / 1e-4 |

There are no "epochs" here. `train.py` reads shuffled, non-overlapping 4096-token windows, and the locked run uses less than one pass of every pool.

### A2. Cross-entropy loss

At every position the model outputs 32,832 raw scores (logits) `z`. Softmax turns them into probabilities, and the loss is the negative log of the probability given to the token that actually came next.

```
p_i  = exp(z_i) / sum_j exp(z_j)
loss = -ln p_target                 (averaged over all 16 x 4096 positions)
```

| Probability given to the correct token | Loss (nats) | Perplexity = e^loss |
|---|---|---|
| 1/32,832 (uniform guess) | 10.40 | 32,832 |
| 0.01 | 4.61 | 100 |
| 0.10 | 2.30 | 10 |
| 0.50 | 0.69 | 2 |
| 0.99 | 0.01 | 1.01 |

A fresh model should print a loss near 10.4. Something far from that at step 0 points to a bug.

The gradient of this loss with respect to each logit is simply `p_i - y_i`, where `y_i` is 1 for the correct token and 0 otherwise. The correct token's logit is pushed up, every other logit is pushed down in proportion to how much probability it took.

In `model.py` the logits are cast to fp32 before `F.cross_entropy`, because bf16 is too coarse for the softmax and log.

### A3. Backpropagation

Backpropagation is the chain rule applied from the loss back to the first layer. PyTorch records each operation in the forward pass and replays it in reverse.

```mermaid
flowchart RL
    L["loss"] -->|"p - y"| H["output head"]
    H --> B16["block 16"]
    B16 --> B15["block ..."]
    B15 --> B1["block 1"]
    B1 --> E["embedding rows<br/>of tokens in the batch"]
```

Two details matter:

- **Residual connections** (`x = x + f(norm(x))`) give the gradient a direct path to early layers. Without them a 16-layer model would train badly.
- **Tied embeddings**: `head.weight` is `emb.weight`, so that one matrix collects gradient from both ends of the network.

### A4. Gradient accumulation and clipping

524,288 tokens do not fit in GPU memory at once. The loop runs 8 forward and backward passes of 65,536 tokens, adds the gradients (`loss / accum`), then updates once. The result matches one large batch.

`clip_grad_norm_(..., 1.0)` rescales the whole gradient if its length exceeds 1.0, so one strange batch cannot throw the weights far off. The script does not log the norm; adding that would be a cheap health signal.

### A5. AdamW, the optimizer in `train.py`

Plain gradient descent is `w = w - lr * g`. AdamW keeps two running averages per weight:

```
m = 0.9  * m + 0.1  * g          momentum: smoothed direction
v = 0.95 * v + 0.05 * g^2        smoothed squared size
m_hat = m / (1 - 0.9^t)          correction for starting at zero
v_hat = v / (1 - 0.95^t)

w = w - lr * 0.1 * w                          weight decay (separate from the gradient)
w = w - lr * m_hat / (sqrt(v_hat) + 1e-8)     update
```

```mermaid
flowchart LR
    G["gradient g"] --> M["m: average direction"]
    G --> V["v: average size squared"]
    M --> U["step = m_hat / sqrt(v_hat)"]
    V --> U
    U --> W["w = w - lr x step"]
    D["weight decay<br/>2-D weights only"] --> W
```

Dividing by `sqrt(v_hat)` gives each weight its own effective step size. Weight decay (0.1) applies to matrices, including the embedding, and not to the 1-D RMSNorm weights.

Cost: `m` and `v` add two extra numbers per parameter, about 0.55 GB for 68.2M parameters in fp32.

### A6. Learning-rate schedule

`lr_at(step)` rises linearly for 152 steps, then follows a cosine from 1e-3 down to 1e-4. Warmup exists because `m` and `v` are unreliable in the first steps.

### A7. Precision

The forward pass runs under `torch.autocast` in bf16. Weights and AdamW state stay in fp32. bf16 keeps fp32's exponent range, so no gradient scaler is needed. `train.py` also sets `allow_tf32`, which only affects fp32 matrix multiplies and so does little here.

---

## Part B: newer optimizers and training tricks

### B1. The families

```mermaid
flowchart TD
    SGD["SGD: one global step size"] --> ADAM["Adam / AdamW<br/>per-weight step size"]
    SGD --> MAT["Matrix-aware optimizers<br/>treat a weight matrix as one object"]
    MAT --> SOAP["SOAP / Shampoo<br/>precondition with row and column statistics"]
    MAT --> MUON["Muon<br/>orthogonalize the momentum matrix"]
    MUON --> NOR["NorMuon<br/>plus per-neuron normalization"]
    MUON --> VAR["HTMuon, Muown, MONA<br/>2026 variants"]
```

### B2. Muon

AdamW scales each weight on its own. Muon looks at the whole update matrix:

```
M  = momentum of the gradient matrix
M' = approximately orthogonalized M   (a few Newton-Schulz iterations)
W  = W - lr * M'
```

Orthogonalizing evens out the singular values, so directions that were weak in the gradient still get a real update. Muon is applied to the 2-D hidden matrices; embeddings, the output head and norm weights usually stay on AdamW. DeepSeek V4 is reported to use Muon at over a trillion parameters ([model card discussion](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/discussions/129)).

### B3. How much better?

Read these as each paper's own result:

| Finding | Source |
|---|---|
| Muon and SOAP give about 1.3x speedup over AdamW at 0.1B parameters, about 1.1x at 1.2B; SOAP overtakes Muon when training many tokens per parameter | [Fantastic Pretraining Optimizers, ICLR 2026](https://arxiv.org/pdf/2509.02046) |
| NorMuon reports 21.7% better training efficiency than Adam and 11.3% over Muon at 1.1B | [NorMuon](https://arxiv.org/pdf/2510.05491) (authors' own result) |
| A 430M small-model recipe combines NorMuon, cautious weight decay and muP | [IMU-1](https://arxiv.org/html/2602.02522v1) |
| Variants that claim further gains on small models | [HTMuon](https://arxiv.org/pdf/2603.10067), [Muown](https://arxiv.org/pdf/2605.10797), [MONA](https://arxiv.org/pdf/2605.26842) |

hextech trains about 59 tokens per parameter, roughly 3x the Chinchilla ratio of 20. The ICLR study found Muon best at low ratios and overtaken at 8x and above, so hextech falls in the range that favors Muon. The expected gain is modest, and only a side-by-side run would confirm it.

### B4. Smaller techniques

| Technique | Idea |
|---|---|
| Cautious weight decay | Decay a weight only when the decay agrees in sign with the update |
| muP | Scale learning rate and init with width, so settings transfer from a small model to a large one |
| Multi-token prediction | Extra loss for predicting tokens further ahead (used in DeepSeek V3) |
| Schedule-free optimizers | Remove the need to fix the total step count in advance |

---

## Part C: beyond the vanilla transformer

### C1. What hextech already changes

"Vanilla" means the 2017 design. `model.py` is already the modern Llama-style baseline:

| 2017 transformer | hextech |
|---|---|
| Encoder and decoder | Decoder only |
| Sinusoidal position added to input | RoPE rotating Q and K |
| LayerNorm after each sublayer | RMSNorm before each sublayer |
| ReLU MLP | SwiGLU MLP |
| Separate output matrix | Tied with embedding |
| Biases, dropout | Neither |

### C2. One block today, with the newer options

```mermaid
flowchart TD
    X["residual stream"] --> N1["RMSNorm"]
    N1 --> QKV["Q, K, V"]
    QKV --> QK["option: QK-norm<br/>normalize Q and K per head"]
    QK --> R["RoPE"]
    R --> S["causal attention (SDPA)"]
    S --> GATE["option: gated attention<br/>sigmoid gate on each head's output"]
    GATE --> P["output projection + residual"]
    P --> N2["RMSNorm"]
    N2 --> F["SwiGLU<br/>option: replace with mixture of experts"]
    F --> OUT["add to residual stream<br/>option: AttnRes or mHC change this"]
```

### C3. Attention changes

| Change | What it does | Notes |
|---|---|---|
| **GQA / MLA** | Heads share K and V, or compress them | Shrinks the KV cache |
| **QK-norm** | Normalizes Q and K before the dot product | Stability; used in [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) |
| **Gated attention** | `output * sigmoid(gate(x))` per head | [NeurIPS 2025](https://arxiv.org/abs/2505.06708): better quality, attention on the first token fell from 46.7% to 4.8% in their 1.7B model |
| **Sparse attention** | Each query attends to a selected subset of keys | The most common 2026 change in large open models ([survey](https://arxiv.org/pdf/2609.39661)) |
| **Hybrid linear attention** | Most layers use a fixed-size recurrent state, a few keep full attention | Qwen3.5 and Kimi Linear use about 3 linear to 1 full |
| **Mamba hybrids** | State-space layers instead of most attention layers | NVIDIA Nemotron line |

```mermaid
flowchart LR
    subgraph FULL["Full attention: hextech"]
        F1["every layer attends<br/>to all earlier tokens"]
    end
    subgraph HYB["Hybrid: long-context models"]
        H1["linear layer"] --> H2["linear layer"] --> H3["linear layer"] --> H4["full attention layer"]
    end
```

Sparse and linear attention pay off at contexts of hundreds of thousands of tokens. At 4096, full attention with SDPA is the reasonable choice.

### C4. Feed-forward and residual changes

```mermaid
flowchart LR
    T["token"] --> R["router"]
    R -->|"selected"| E1["expert 3"]
    R -->|"selected"| E2["expert 7"]
    R -.->|"skipped"| E3["other experts"]
    E1 --> SUM["weighted sum"]
    E2 --> SUM
```

- **Mixture of experts (MoE):** many MLPs, only a few run per token. Standard in large open models; rarely worth its complexity at 70M.
- **Attention Residuals:** instead of adding all earlier layer outputs equally, each layer attends over them, so attention across depth ([Kimi, 2026](https://arxiv.org/pdf/2603.15031)).
- **mHC (manifold-constrained hyper-connections):** several residual streams with a constrained learned mixing between layers. Reported in DeepSeek V4.
- **Engram (conditional memory):** a lookup memory for frequent patterns beside the network. Reports disagree on whether the first V4 release had it; a [V4.1 paper](https://arxiv.org/pdf/2609.19969) says it does.

```mermaid
flowchart TD
    subgraph STD["Standard residual"]
        A["x0"] --> B["x0 + f1"] --> C["x0 + f1 + f2"]
    end
    subgraph RES["Attention Residuals"]
        D["x0"] --> G["layer 3 input =<br/>learned weights over x0, f1, f2"]
        E["f1"] --> G
        F["f2"] --> G
    end
```

---

## What this means for the locked run

| Option | Code change | Changes parameter count | Suggestion |
|---|---|---|---|
| Muon for hidden matrices | Small (`torch.optim.Muon` exists in the installed PyTorch 2.15) | No | Worth a short A/B at the training step |
| QK-norm | A few lines | Barely | Reasonable to A/B alongside |
| Gated attention | A few lines | Yes: about +4.2M with an element-wise gate, about +65K with one scalar per head | Element-wise breaks the 70M lock; the scalar form nearly keeps it |
| MoE, hybrid, sparse attention | Large | Yes | Skip at this size |

Nothing in the code has been changed. The locked plan is still AdamW on the Llama-style model. Comparing optimizers means running training, so it waits until you reach that step.
