# Tool calling: how to produce the training data

The goal: the model can use about five tools. This is **SFT data**, used after pretraining. Nothing here has been built or trained yet; this is the plan and the format.

The model never runs a tool. It writes text that looks like a call, your program runs it, and the result goes back in as text.

---

## 1. The pipeline

```mermaid
flowchart TD
    A["1. Define tool schemas"] --> B["2. Hand-write seed requests<br/>a few dozen per tool"]
    B --> C["3. A stronger model expands them<br/>into many varied requests and calls"]
    C --> D["4. Run each call for real<br/>in a sandbox"]
    D --> E["5. Stronger model writes the answer<br/>from the real result"]
    E --> F{"6. Code validator"}
    F -- fail --> X["discard"]
    F -- pass --> G["7. Remove near-duplicates<br/>hold out a test set"]
    G --> H["Render with the chat template,<br/>tokenize, mask the loss"]
    H --> I["SFT"]
```

---

## 2. Step 1: the tools

| Tool | Arguments | Returns | Where it runs |
|---|---|---|---|
| `web_search` | `query` (string) | list of title and snippet | a fixed local set of fake results, or a search API |
| `change_directory` | `path` (string) | new working directory | a throwaway sandbox folder |
| `list_files` | none | names in the current directory | same sandbox |
| `read_file` | `path` (string) | file text, truncated | same sandbox |
| `calculator` | `expression` (string) | number | an arithmetic parser, never `eval` |

**Safety:** your program must reject any path outside the sandbox. Do not add a tool that runs whatever shell command the model writes.

Keep schemas flat: strings and numbers, few arguments. A small model handles nesting badly.

---

## 3. One full example

These special tokens already exist in your tokenizer.

```
<|tools|>[{"name":"change_directory","parameters":{"path":"string"}},{"name":"list_files","parameters":{}}]<|end|>
<|user|>What is inside the logs folder?<|end|>
<|assistant|><|tool_call|>{"name":"change_directory","arguments":{"path":"logs"}}<|end|>
<|tool_result|>{"cwd":"/sandbox/logs"}<|end|>
<|assistant|><|tool_call|>{"name":"list_files","arguments":{}}<|end|>
<|tool_result|>["auth.log","nginx.log"]<|end|>
<|assistant|>The logs folder has two files: auth.log and nginx.log.<|end|>
```

(Line breaks are for reading only. The training string has none between turns.)

```mermaid
sequenceDiagram
    participant U as User
    participant M as Model
    participant A as Your program
    U->>A: What is inside the logs folder?
    A->>M: tools + question
    M->>A: tool_call change_directory
    A->>M: tool_result cwd
    M->>A: tool_call list_files
    A->>M: tool_result names
    M->>A: final answer
    A->>U: answer
```

### What the model is graded on

| Part | Trained? | Why |
|---|---|---|
| tool list, user turn, tool result | No (label -100) | The program supplies these |
| `<\|assistant\|>` | No | The program adds it to start the turn |
| `<\|tool_call\|>`, the JSON, `<\|end\|>` | **Yes** | The model must decide to call, and stop |
| final answer and `<\|end\|>` | **Yes** | |

---

## 4. How many, and what mix

A starting point, not a proven requirement. Measure and add more where the model fails.

| Kind | Examples | Why |
|---|---|---|
| Single call, per tool | about 1,500 x 5 = 7,500 | The basic skill |
| **No tool needed** | about 2,500 | Otherwise it calls a tool for everything |
| Two or more calls in a row | about 1,500 | cd, then list, then read |
| Tool returns an error | about 500 | So it reports the failure instead of inventing a result |

About 12,000 conversations, on the order of a few million tokens. That is tiny next to the 4B pretraining tokens.

You also need ordinary chat data mixed in, or the model learns only to call tools.

---

## 5. Step 3: generating variety

Ask the generator for one dimension of variety at a time, or it repeats itself:

- **Phrasing:** question, order, fragment, typos, Hindi or Hinglish
- **Argument values:** new folder names, file names, queries, numbers
- **Implicit requests:** "how big is 17% of 2,400?" without the word "calculate"
- **Traps:** "what does `cd` do?" needs an explanation, not a call

The generator can be an API model or a local open-weight model. **Check its terms first:** some providers restrict training other models on their output.

Public datasets to compare against (check licence and format): Glaive function-calling, Salesforce xLAM function-calling, ToolACE.

---

## 6. Step 6: render, validate, mask

```python
import json
from tokenizers import Tokenizer

TOOLS = {"web_search": {"query"}, "change_directory": {"path"}, "list_files": set(),
         "read_file": {"path"}, "calculator": {"expression"}}

def validate(messages):
    """messages: [{"role": "user"|"call"|"result"|"answer", "content": ...}]"""
    expect = {"user": {"call", "answer"}, "call": {"result"}, "result": {"call", "answer"}, "answer": {"user"}}
    prev = "answer"
    for m in messages:
        role, c = m["role"], m["content"]
        if role not in expect[prev]:
            return False
        if role == "call":
            if set(c) != {"name", "arguments"} or c["name"] not in TOOLS:
                return False
            args = c["arguments"]
            if set(args) != TOOLS[c["name"]] or not all(isinstance(v, str) for v in args.values()):
                return False
        prev = role
    return prev == "answer"

def segments(tool_list, messages):
    """Yield (text, trained)."""
    j = lambda o: json.dumps(o, separators=(",", ":"), ensure_ascii=False)
    yield f"<|tools|>{j(tool_list)}<|end|>", False
    for m in messages:
        role, c = m["role"], m["content"]
        if role == "user":
            yield f"<|user|>{c}<|end|>", False
        elif role == "result":
            yield f"<|tool_result|>{j(c)}<|end|>", False
        else:
            yield "<|assistant|>", False
            yield (f"<|tool_call|>{j(c)}<|end|>" if role == "call" else f"{c}<|end|>"), True

def encode(tok, tool_list, messages):
    ids, labels = [], []
    for text, trained in segments(tool_list, messages):
        piece = tok.encode(text).ids
        ids += piece
        labels += piece if trained else [-100] * len(piece)
    return ids, labels
```

In training, feed `ids[:-1]` and use `labels[1:]` as targets.

The validator only checks the shape. Also read a few hundred samples yourself: a call can be valid and still be the wrong one.

---

## 7. Testing whether it worked

Hold out examples with phrasings and argument values that never appear in training, then measure:

| Measure | Question |
|---|---|
| Call or no call | Did it use a tool only when needed? |
| Right tool | Correct name? |
| Right arguments | Does the JSON parse and match? |
| Uses the result | Does the answer repeat the real result, or invent one? |

---

## 8. What hextech still needs

- A data generation script and the sandbox tools
- An SFT training script (`train.py` only does pretraining)
- `generate()` must stop at `<|end|>`; today it runs to `max_new`
- Expect weak results at 70M parameters. Constrained decoding (allowing only tokens that keep the JSON valid) helps a lot

---

*See also chapter 12 of [`index.html`](index.html), [`tokenizer.md`](tokenizer.md) and [`training.md`](training.md).*
