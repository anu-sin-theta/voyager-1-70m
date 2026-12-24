<div align="center">

<img src="assets/banner.svg" alt="Voyager 1 - 70M" width="100%">

**A tiny language model, built completely from scratch, to learn how LLMs really work.**

![Parameters](https://img.shields.io/badge/parameters-68.2M-blue)
![Pretraining](https://img.shields.io/badge/pretraining-4B%20tokens-informational)
![Languages](https://img.shields.io/badge/languages-English%20%2B%20Hindi-orange)
![Format](https://img.shields.io/badge/format-PyTorch%20%7C%20GGUF-green)
![Status](https://img.shields.io/badge/status-experimental-red)

</div>

> [!WARNING]
> **Voyager 1 is an experimental learning model. Do not use it for anything that matters, anywhere.**
> It makes mistakes, invents facts and gives no guarantee of accuracy. It exists purely for learning and fun.

---

## What is this?

Voyager 1 is a **68-million-parameter** decoder-only language model. Every step was done by hand, from random weights: collecting and cleaning data, training the tokenizer, pretraining, teaching it to chat and call simple tools, and exporting it to GGUF so it runs in [llama.cpp](https://github.com/ggml-org/llama.cpp).

It is small enough to train on one rented GPU in about two hours (roughly **$11**) and to run on a laptop or phone. It is *not* meant to be smart. It is meant to be understood.

Made by **Anubhav Singh** as a personal learning experiment.

## Why "Voyager"?

The name comes from NASA's Voyager probes, launched in 1977 to explore the outer planets and still travelling through interstellar space today. They were built to go and find out. This project is the same idea on a much smaller scale: an exploration of the universe of building language models, one stage at a time, from raw data to a working model. The robot-helmet logo is a small nod to Optimus Prime, in a purple, blue and black palette.

| | |
|---|---|
| **Architecture** | Llama-style decoder: RMSNorm, RoPE, SwiGLU, tied embeddings |
| **Size** | 16 layers, 8 heads, width 512, 68.2M parameters |
| **Context window** | 4,096 tokens |
| **Vocabulary** | 32,832 (own byte-level BPE, built for English + Hindi + code) |
| **Pretraining** | 4.0B tokens, 7,629 steps, one H100 for ~2.2 hours |
| **Post-training** | Supervised fine-tuning on ~4.8k short conversations |
| **Framework** | Plain PyTorch. No Trainer, no DeepSpeed, no FSDP |

---

## How it was built

```mermaid
flowchart LR
    A["Collect &<br/>clean data"] --> B["Train<br/>tokenizer"]
    B --> C["Pretrain<br/>4B tokens"]
    C --> D["Chat & tool<br/>fine-tuning (SFT)"]
    D --> E["Export<br/>to GGUF"]
```

### 1. Data
Pretraining text comes from public datasets, cleaned and de-duplicated, then mixed across five areas:

| Area | Share | What it is |
|---|---:|---|
|  General | 40% | Educational web text (English) |
|  Cybersecurity | 30% | Security standards, advisories and security web text |
|  Hindi | 12% | Hindi web text (Devanagari) |
|  Code | 10% | Python and JavaScript |
|  Math | 8% | Math text |

About 9.9B tokens were prepared; the final run trained on 4B of them. The prepared training data is not part of this repository (it is large); it may be shared separately on Hugging Face later. See [DATA.md](DATA.md) for how it is built.

### 2. Tokenizer
A custom byte-level BPE tokenizer with 32,768 tokens plus 64 reserved special tokens (chat roles, tool calls and spare slots). Its splitting rules keep Hindi vowel signs attached to their letters, so Hindi costs far fewer tokens than with the GPT-2 tokenizer.

### 3. Pretraining
Next-token prediction from random weights with AdamW, a cosine learning-rate schedule, bf16 and `torch.compile`, in about 2.2 hours on a single H100. The run had no loss spikes and needed no restarts.

| Validation | Loss | Perplexity |
|---|---:|---:|
| Cybersecurity | 2.89 | 18.0 |
| General | 3.12 | 22.6 |
| Hindi | 3.17 | 23.9 |
| Code | 1.49 | 4.4 |
| Math | 2.30 | 10.0 |

### 4. Chat and tool fine-tuning (SFT)
A pretrained model only continues text. To make it chat, it was fine-tuned on about **4.8k short conversations**, created by simulating chats with a bigger AI model:

- everyday chat and small talk
- short questions and explanations, including multi-turn follow-ups
- tool use, with the tools actually run in a sandbox so results are real
- its own identity (it is Voyager, by Anubhav Singh, and it is tiny)

Only the assistant's replies are trained on. Fine-tuning took about 30 minutes on a laptop, and the best of three epochs (by validation loss) was kept.

### 5. Export
The model is exported to **GGUF** (f16 and a smaller Q8_0) and checked against PyTorch: with the same input, the f16 file produces the same tokens.

---

## What to expect

Real outputs from the final model:

```text
You:      Hello!
Voyager:  Hello! How can I help you today?

You:      Are you ChatGPT?
Voyager:  No, I am not ChatGPT and I was not made by OpenAI or Google. My name is Voyager,
          a very small language model created by Anubhav Singh as a personal project.

You:      What is a firewall?
Voyager:  A firewall is a security measure that monitors and restricts incoming or outgoing
          network traffic. It helps to prevent unauthorized access, malware distribution...

You:      what is 345 * 12?
Voyager:  (calls calculator with "(12 + 12) * 12" -> 288)  "345 * 12 equals 8."   <- wrong
```

That last one is real too, and a good picture of the model: it often picks the right tool but fills in the wrong numbers.

| Works reasonably | Weak or unreliable |
|---|---|
| Greetings and small talk | Facts (often wrong or made up) |
| Short English explanations of common topics | Arithmetic and tool arguments |
| Knowing its own name and creator | Multi-step tool chains (can loop or ramble) |
| Choosing a sensible tool (first tool right in 6 of 7 test prompts) | Hindi and Hinglish (Hinglish in Roman letters was never in pretraining) |
| Not calling tools for plain questions (0 of 8 wrong calls) | Long conversations |

---

## Try it

> The model files (GGUF and PyTorch weights) are attached to the **[latest GitHub release](https://github.com/anu-sin-theta/voyager-1-70m/releases/latest)** and also hosted on Hugging Face: **[Anubhav00/voyager-1-70m](https://huggingface.co/Anubhav00/voyager-1-70m)**. They are not stored in the git history because of their size.

### With llama.cpp (GGUF)

```bash
llama-cli -m voyager-70m-v1-f16.gguf --jinja -cnv
```

### With PyTorch

```bash
pip install -r requirements.txt
python chat_test.py voyager-70m-v1.pt -i      # multi-turn chat with a small tool sandbox
python sample.py voyager-70m-v1.pt "The CVE-2024"   # plain text continuation
```

### Chat format

```text
<|tools|>[tool schemas]<|end|><|user|>What is a firewall?<|end|><|assistant|>...<|end|>
```

Tool calls look like `<|tool_call|>{"name":"calculator","arguments":{"expression":"2+2"}}<|end|>` and results come back as `<|tool_result|>...<|end|>`. Generation should stop at `<|end|>`.

> [!NOTE]
> **Tokenizer caveat for GGUF.** llama.cpp has its own tokenizer code and cannot express this model's exact splitting rules. English text tokenizes almost identically (150 of 164 test conversations), but **Hindi text does not**. For exact results, tokenize with `tokenizer/tokenizer.json` and send token ids to `llama-server` (`/completion` accepts a list of ids).

---

## Repository map

| Path | What it does |
|---|---|
| `model.py`, `config.py` | The model and its sizes |
| `train.py` | Pretraining (resumable, atomic checkpoints) |
| `sft.py` | Chat / tool fine-tuning, loss on assistant tokens only |
| `chat_test.py`, `play.py`, `sample.py` | Talk to the model |
| `tools_sandbox.py` | Safe toy tools used to test tool calling |
| `export_gguf.py` | PyTorch to GGUF |
| `train_tokenizer.py`, `prep_data.py`, `make_data.sh` | Data and tokenizer pipeline ([DATA.md](DATA.md)) |
| `tokenizer/` | The trained tokenizer |
| `assets/` | Logo and banner |
| `cloud/` | Scripts and notes for the rented-GPU run |
| `learn/` | Plain-language write-ups of tokenizers, training and tool calling |

**Fine-tuning data format** (`sft.py` expects JSON lines): `{"tools": [...], "messages": [{"role": "user" | "call" | "result" | "answer", "content": ...}]}`. The conversations used for Voyager 1 are not included.

---

## Credits and data

Built with open datasets and tools. Thanks to the teams behind FineWeb-Edu and FineWeb-2 (Hugging Face), Primus (Trend Micro), UltraData Math and Code (OpenBMB), MITRE ATT&CK / CWE / CAPEC, CISA KEV, NVD and Sigma rules, and to PyTorch and llama.cpp.

Several of these datasets carry their own licenses (for example ODC-By); check them before reusing the data or the weights.

## License

Code: MIT (see [LICENSE](LICENSE)). Weights are shared as-is for learning and research; the training data's own licenses apply.

---

<div align="center">

**Voyager 1 is an experimental learning model. Please don't use it anywhere. There is no guarantee of accuracy, and it is just for learning and fun.**

</div>
