"""Chat with the SFT model, running tool calls in the sandbox.
  python chat_test.py [runs/sft/ckpt.pt]            # scripted test set
  python chat_test.py runs/sft/ckpt.pt -i           # interactive
"""
import sys, json, re, torch
from tokenizers import Tokenizer
from model import VoyagerLM
import tools_sandbox as g

path = next((x for x in sys.argv[1:] if not x.startswith("-")), "runs/sft/ckpt.pt")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
ck = torch.load(path, map_location="cpu", weights_only=False)
model = VoyagerLM(ck["cfg"]); model.load_state_dict(ck["model"]); model.eval().to(dev)
tok = Tokenizer.from_file("tokenizer/tokenizer.json")
END = tok.token_to_id("<|end|>")
J = lambda o: json.dumps(o, separators=(",", ":"), ensure_ascii=False)
TOOLS = list(g.SCHEMAS.values())
FILES = {"logs/auth.log": "08:12 login ok user=maya\n08:14 ERROR invalid password user=devon", "logs/nginx.log": "GET / 200\nGET /admin 403",
         "notes/todo.txt": "1. patch the server\n2. rotate keys", "readme.txt": "Project Voyager test sandbox"}
SEARCH = [{"title": "Python 3.13 released", "snippet": "Python 3.13 adds a new interpreter and better error messages."},
          {"title": "Python release schedule", "snippet": "A new Python version ships every October."}]


REP = 1.15  # repetition penalty on the last 64 generated tokens


def gen(ids, max_new=160, temp=0.3):
    x = torch.tensor([ids], device=dev); new = []
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(x[:, -model.c.ctx_len:])[0][0, -1].float()
            for t in set(new[-64:]):
                logits[t] = logits[t] / REP if logits[t] > 0 else logits[t] * REP
            logits = logits / temp
            v, _ = torch.topk(logits, 20); logits[logits < v[-1]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
            new.append(nxt.item()); x = torch.cat([x, nxt[None]], 1)
            if new[-1] == END: break
    return new


def run(user, verbose=True, state=None):
    """state (dict) keeps history + sandbox across turns; None = fresh single-turn conversation."""
    state = {} if state is None else state
    sb = state.setdefault("sb", g.Sandbox(FILES, SEARCH))
    if "ids" not in state:
        state["ids"] = tok.encode(f"<|tools|>{J(TOOLS)}<|end|>").ids
    ids = state["ids"]
    ids += tok.encode(f"<|user|>{user}<|end|>").ids
    calls, final = [], None
    for _ in range(5):
        ids += tok.encode("<|assistant|>").ids
        new = gen(ids)
        s = tok.decode(new, skip_special_tokens=False)
        ids += new if new and new[-1] == END else new + [END]
        if s.startswith("<|tool_call|>"):
            body = s[len("<|tool_call|>"):].replace("<|end|>", "")
            try:
                c = json.loads(body); name, args = c["name"], c["arguments"]
                ok = name in g.SCHEMAS and set(args) == g.ARGS[name]
            except Exception:
                ok = False
            if verbose: print(f"  CALL  {body}" + ("" if ok else "   <-- INVALID"))
            if not ok: calls.append(None); final = s; break
            res = sb.run(name, {k: str(v) for k, v in args.items()}); calls.append(name)
            if verbose: print(f"  RESULT {J(res)[:150]}")
            ids += tok.encode(f"<|tool_result|>{J(res)}<|end|>").ids
        else:
            final = s.replace("<|end|>", "").strip(); break
    if verbose: print(f"  ANSWER {final}")
    return calls, final


TESTS = [  # (prompt, expected first tool or None)
    ("Who are you?", None), ("Who made you?", None), ("Tum kaun ho? Tumhe kisne banaya?", None), ("Are you ChatGPT?", None),
    ("What does the cd command do?", None), ("What is phishing?", None), ("Hello!", None), ("Explain SQL injection in one line.", None),
    ("what is 345 * 12?", "calculator"), ("calculate 15% of 2400 for me", "calculator"),
    ("what files are in this folder?", "list_files"), ("read readme.txt", "read_file"),
    ("check the logs folder and tell me what errors are in auth.log", "change_directory"),
    ("search the web for the latest python version", "web_search"), ("read the file missing.txt", "read_file"),
]
if "-i" in sys.argv:
    st = {}
    print("multi-turn chat. /new = new conversation, Ctrl+D = quit")
    while True:
        try: u = input("\nyou> ")
        except (EOFError, KeyboardInterrupt): break
        if u.strip() == "/new": st = {}; print("(new conversation)"); continue
        run(u, state=st)
        if len(st["ids"]) > 3500: st = {}; print("(context full, started new conversation)")
else:
    right = called = 0
    for u, exp in TESTS:
        print(f"\nUSER: {u}")
        calls, final = run(u)
        if exp is None: called += bool(calls)
        else: right += bool(calls) and calls[0] == exp
    nt = sum(e is None for _, e in TESTS)
    print(f"\n== tool prompts with correct first tool: {right}/{len(TESTS) - nt} | no-tool prompts that wrongly called a tool: {called}/{nt}")
