<div align="center">

<img src="assets/banner.svg" alt="Voyager 1 - 70M" width="100%">

**A tiny language model I built from scratch, just to learn how it all works.**

![Parameters](https://img.shields.io/badge/parameters-68.2M-blue)
![Training](https://img.shields.io/badge/trained%20on-4B%20tokens-informational)
![Languages](https://img.shields.io/badge/languages-English%20%2B%20Hindi-orange)
![Format](https://img.shields.io/badge/format-PyTorch%20%7C%20GGUF-green)
![Status](https://img.shields.io/badge/status-experimental-red)

</div>

> [!WARNING]
> **Voyager 1 is an experimental learning model. Please don't use it for anything real.**
> It gets things wrong, it makes up facts, and there is no guarantee that anything it says is accurate. It's here for learning and fun, nothing more.

---

## Hi, I'm Anubhav

I wanted to understand how a language model really works, so instead of just reading about it, I built one. Every step is mine: gathering the data, making the tokenizer, training the model from random numbers, and teaching it to chat.

The result is Voyager 1. It has about 68 million parameters, which is tiny. Models like ChatGPT are thousands of times bigger. So Voyager is not smart, and that's fine. The point was to learn, and this repo shows what I did so you can learn from it too.

### Why the name "Voyager"?

It comes from NASA's Voyager space probes. They were launched in 1977 to explore the planets, and they are still travelling through space today. I liked the idea of setting out to explore something new. For me that "something" is the world of building language models. The robot-helmet logo is my small nod to Optimus Prime, in purple, blue and black.

---

## Voyager at a glance

| | |
|---|---|
| Size | 68.2 million parameters (16 layers, width 512) |
| Type | Llama-style transformer, written in plain PyTorch |
| Memory of a chat | 4,096 tokens (roughly 3,000 words) |
| Languages | English, and a little Hindi |
| Training | 4 billion tokens, about 2.2 hours on one rented H100 GPU, around $11 |
| Chat lessons | About 4.8k short example conversations |

---

## How I built it

```mermaid
flowchart LR
    A["Collect and<br/>clean data"] --> B["Make the<br/>tokenizer"]
    B --> C["Train from<br/>scratch"]
    C --> D["Teach it<br/>to chat"]
    D --> E["Export<br/>to GGUF"]
```

**1. The data.** I used public datasets, cleaned them, removed duplicates, and mixed them like this:

| Topic | Share |
|---|---:|
| General knowledge (English) | 40% |
| Cybersecurity | 30% |
| Hindi | 12% |
| Code (Python and JavaScript) | 10% |
| Math | 8% |

I prepared about 9.9 billion tokens and trained on 4 billion of them. The training data is not in this repo because it is huge. I may share it on Hugging Face later. [DATA.md](DATA.md) explains how it is built.

**2. The tokenizer.** A tokenizer cuts text into small pieces the model can read. I trained my own, with 32,768 pieces plus a few special ones for chat and tools. It treats Hindi letters and their vowel signs as one unit, so Hindi text needs far fewer tokens than it would with the GPT-2 tokenizer.

**3. Training from scratch.** The model starts with random numbers and learns by guessing the next word, billions of times. That took about 2.2 hours on a single GPU, with no crashes and no loss spikes. Here is how well it predicts on text it has never seen (lower is better):

| Topic | Loss | Perplexity |
|---|---:|---:|
| Cybersecurity | 2.89 | 18.0 |
| General | 3.12 | 22.6 |
| Hindi | 3.17 | 23.9 |
| Code | 1.49 | 4.4 |
| Math | 2.30 | 10.0 |

**4. Teaching it to chat.** After this step the model could only continue text, not hold a conversation. So I fine-tuned it on about 4.8k short conversations, made by simulating chats with a bigger AI model. They cover everyday chat, short questions, follow-ups, simple tool use (the tools really run in a small sandbox), and the model knowing who it is. It only learns from the assistant's side of each chat. This took around 30 minutes on my laptop.

**5. Exporting.** I converted it to GGUF so it runs in [llama.cpp](https://github.com/ggml-org/llama.cpp). I checked that it gives the same words as the PyTorch version.

---

## What to expect

Here are real answers from the final model:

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
Voyager:  (calls the calculator with "(12 + 12) * 12", gets 288)  "345 * 12 equals 8."   <- wrong!
```

The last one is real too. It sums up the model well: it often picks the right tool, then fills in the wrong numbers.

| What works okay | What doesn't |
|---|---|
| Greetings and small talk | Facts (often wrong or made up) |
| Short English explanations of common topics | Math and tool inputs |
| Knowing its own name | Tasks with several tool steps (it can loop or ramble) |
| Picking a sensible tool (right first tool in 6 of 7 test prompts) | Hindi and Hinglish (Hinglish in Roman letters was never in its training) |
| Not using tools when it doesn't need to (0 wrong calls in 8 tests) | Long conversations |

---

## Try it yourself

The model files (GGUF and PyTorch weights) are on the **[latest GitHub release](https://github.com/anu-sin-theta/voyager-1-70m/releases/latest)**. The small Q8_0 GGUF is also on Hugging Face (**[Anubhav00/voyager-1-70m](https://huggingface.co/Anubhav00/voyager-1-70m)**), and I'll add more files there later. They are too big to keep in the git history.

**With llama.cpp:**

```bash
llama-cli -m voyager-70m-v1-f16.gguf --jinja -cnv
```

**With PyTorch:**

```bash
pip install -r requirements.txt
python chat_test.py voyager-70m-v1.pt -i              # chat, with a small tool sandbox
python sample.py voyager-70m-v1.pt "The CVE-2024"     # just continue some text
```

**The chat format**, if you want to build on it:

```text
<|tools|>[tool list]<|end|><|user|>What is a firewall?<|end|><|assistant|>...<|end|>
```

Tool calls look like `<|tool_call|>{"name":"calculator","arguments":{"expression":"2+2"}}<|end|>`, and results come back as `<|tool_result|>...<|end|>`. Stop generating at `<|end|>`.

> [!NOTE]
> **One thing about the GGUF file.** llama.cpp has its own tokenizer code and can't copy my tokenizer's exact rules. English text comes out almost the same (150 of 164 test chats), but **Hindi does not**. For exact results, cut the text with `tokenizer/tokenizer.json` yourself and send the token ids to `llama-server` (its `/completion` endpoint accepts a list of ids).

---

## What's in this repo

| Path | What it is |
|---|---|
| `model.py`, `config.py` | The model and its sizes |
| `train.py` | Training from scratch (can resume after a stop) |
| `sft.py` | The chat and tool fine-tuning |
| `chat_test.py`, `play.py`, `sample.py` | Ways to talk to the model |
| `tools_sandbox.py` | Safe toy tools used to test tool calling |
| `export_gguf.py` | Converts PyTorch to GGUF |
| `train_tokenizer.py`, `prep_data.py`, `make_data.sh` | Data and tokenizer pipeline |
| `tokenizer/` | The trained tokenizer |
| `learn/` | My plain-language notes on tokenizers, training and tool calling |
| `cloud/` | Notes and scripts from the rented-GPU run |
| `assets/` | Logo and banner |

If you want to fine-tune it on your own chats, `sft.py` reads JSON lines like this: `{"tools": [...], "messages": [{"role": "user" | "call" | "result" | "answer", "content": ...}]}`. The conversations I used are not included.

---

## Thanks

This only exists because of open datasets and tools. Thank you to the teams behind FineWeb-Edu and FineWeb-2 (Hugging Face), Primus (Trend Micro), UltraData Math and Code (OpenBMB), MITRE ATT&CK, CWE and CAPEC, CISA KEV, NVD, and Sigma rules, and to PyTorch and llama.cpp.

Some of these datasets have their own licenses (for example ODC-By), so please check them before reusing the data or the weights.

## License

The code is MIT licensed, see [LICENSE](LICENSE). The weights are shared as they are, for learning and research. The licenses of the training data still apply.

---

<div align="center">

**Voyager 1 is an experimental learning model. Please don't use it anywhere real. There's no guarantee of accuracy. It's just for learning and fun.**

</div>
