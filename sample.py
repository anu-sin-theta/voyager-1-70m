"""Generate text from a checkpoint:  python sample.py runs/70m/ckpt.pt "The CVE-2024" [tokenizer.json]"""
import sys, torch
from tokenizers import Tokenizer
from model import VoyagerLM

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
model = VoyagerLM(ck["cfg"]); model.load_state_dict(ck["model"]); model.eval()
tok = Tokenizer.from_file(sys.argv[3] if len(sys.argv) > 3 else "tokenizer/tokenizer.json")
ids = torch.tensor([tok.encode(sys.argv[2]).ids])
stop = {tok.token_to_id(t) for t in ("<|endoftext|>", "<|end|>")}
print(tok.decode(model.generate(ids, max_new=120, stop_ids=stop)[0].tolist(), skip_special_tokens=False))
