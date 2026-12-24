"""Talk to the pretrained model (it CONTINUES text, it is not a chat model yet).
  python play.py [runs/70m_final/ckpt.pt]
Type the start of a text; it writes the rest. Commands: :t 0.7 (temperature)  :n 150 (max new tokens)  :k 40 (top-k)  :q (quit)"""
import sys, torch
from tokenizers import Tokenizer
from model import VoyagerLM

path = sys.argv[1] if len(sys.argv) > 1 else "runs/70m_final/ckpt.pt"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
ck = torch.load(path, map_location="cpu", weights_only=False)
model = VoyagerLM(ck["cfg"]); model.load_state_dict(ck["model"]); model.eval().to(dev)
tok = Tokenizer.from_file("tokenizer/tokenizer.json")
stop = {tok.token_to_id("<|endoftext|>")}
t, n, k = 0.8, 150, 50
print(f"loaded step {ck['step']} on {dev}. Type a text start. :t :n :k :q")
while True:
    try: s = input("\n> ")
    except (EOFError, KeyboardInterrupt): break
    if s.startswith(":q"): break
    if s[:2] in (":t", ":n", ":k"):
        v = float(s[2:]); 
        if s[:2] == ":t": t = v
        elif s[:2] == ":n": n = int(v)
        else: k = int(v)
        print(f"t={t} n={n} k={k}"); continue
    ids = torch.tensor([tok.encode(s).ids], device=dev)
    with torch.no_grad(): out = model.generate(ids, max_new=n, temperature=t, top_k=k, stop_ids=stop)
    print(tok.decode(out[0].tolist()[ids.size(1):], skip_special_tokens=False))
