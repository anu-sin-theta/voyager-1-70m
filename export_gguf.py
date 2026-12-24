"""Export a hextech checkpoint to GGUF (llama arch, llama.cpp compatible).
  python export_gguf.py --ckpt runs/sft_v3/ckpt.pt --out release/x.gguf --type f16 --pre <llama.cpp pre-tokenizer name>
  python export_gguf.py --vocab-only --out /tmp/v.gguf --pre gpt-2      # tokenizer only (for parity tests)
Layout notes: our RoPE rotates interleaved pairs (x[0::2], x[1::2]) = llama.cpp's NORM rope, so q/k need NO permutation.
qkv is fused as rows [q | k | v], each (n_head*head_dim, d_model). Embeddings are tied: no output.weight is written."""
import sys, json, argparse
import numpy as np
sys.path.append("/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14/site-packages")  # for the gguf lib only
import gguf

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/sft_v3/ckpt.pt")
ap.add_argument("--tok", default="tokenizer/tokenizer.json")
ap.add_argument("--out", required=True)
ap.add_argument("--type", choices=["f32", "f16"], default="f16")
ap.add_argument("--pre", default="gpt-2")
ap.add_argument("--name", default="Voyager-70M")
ap.add_argument("--vocab-only", action="store_true")
a = ap.parse_args()

CHAT_TEMPLATE = (  # same text format used in SFT; the tool list header is always present (the model was always trained with it)
    "{{- '<|tools|>[{\"name\":\"web_search\",\"parameters\":{\"query\":\"string\"}},{\"name\":\"change_directory\",\"parameters\":{\"path\":\"string\"}},"
    "{\"name\":\"list_files\",\"parameters\":{}},{\"name\":\"read_file\",\"parameters\":{\"path\":\"string\"}},"
    "{\"name\":\"calculator\",\"parameters\":{\"expression\":\"string\"}}]<|end|>' -}}"
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'user' -%}{{- '<|user|>' + m['content'] + '<|end|>' -}}"
    "{%- elif m['role'] == 'assistant' -%}{{- '<|assistant|>' + m['content'] + '<|end|>' -}}"
    "{%- elif m['role'] == 'tool' -%}{{- '<|tool_result|>' + m['content'] + '<|end|>' -}}"
    "{%- endif -%}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|assistant|>' -}}{%- endif -%}")

tk = json.load(open(a.tok))
vocab = tk["model"]["vocab"]; merges = [" ".join(m) if isinstance(m, list) else m for m in tk["model"]["merges"]]
V = 32832
tokens = [None] * V; types = [gguf.TokenType.NORMAL] * V
for t, i in vocab.items(): tokens[i] = t
named = {x["id"]: x["content"] for x in tk["added_tokens"]}
for i, c in named.items():
    tokens[i] = c
    types[i] = gguf.TokenType.USER_DEFINED if "reserved" in c else gguf.TokenType.CONTROL
assert all(t is not None for t in tokens), "gap in vocab ids"
end_id = [i for i, c in named.items() if c == "<|end|>"][0]; eot_id = [i for i, c in named.items() if c == "<|endoftext|>"][0]

if a.vocab_only:
    n_layer, n_head, d, ff, ctx, eps = 16, 8, 512, 1408, 4096, 1e-5; sd = None
else:
    import torch
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); c = ck["cfg"]; sd = ck["model"]
    n_layer, n_head, d, ff, ctx, eps = c.n_layer, c.n_head, c.d_model, c.d_ff, c.ctx_len, 1e-5
    assert c.vocab_size == V

w = gguf.GGUFWriter(a.out, "llama")
w.add_name(a.name); w.add_description("Voyager: 70M-param Llama-style model pretrained from scratch (4B tokens) + SFT (chat, tools, identity). Created by Anubhav Singh as a learning experiment.")
w.add_context_length(ctx); w.add_embedding_length(d); w.add_block_count(n_layer); w.add_feed_forward_length(ff)
w.add_head_count(n_head); w.add_head_count_kv(n_head); w.add_layer_norm_rms_eps(eps)
w.add_rope_freq_base(10000.0); w.add_rope_dimension_count(d // n_head); w.add_vocab_size(V)
w.add_file_type(gguf.LlamaFileType.ALL_F32 if a.type == "f32" else gguf.LlamaFileType.MOSTLY_F16)
w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre(a.pre)
w.add_token_list(tokens); w.add_token_scores([0.0] * V); w.add_token_types(types); w.add_token_merges(merges)
w.add_eos_token_id(end_id); w.add_pad_token_id(eot_id)
w.add_add_bos_token(False); w.add_add_eos_token(False); w.add_chat_template(CHAT_TEMPLATE)

if sd is not None:
    dt = np.float32 if a.type == "f32" else np.float16
    f = lambda t, norm=False: t.detach().float().numpy().astype(np.float32 if (norm or a.type == "f32") else dt)  # norms stay f32
    w.add_tensor("token_embd.weight", f(sd["emb.weight"]))
    w.add_tensor("output_norm.weight", f(sd["norm.w"], True))
    for i in range(n_layer):
        p = f"blocks.{i}."; q, k, v = sd[p + "attn.qkv.weight"].chunk(3, dim=0)
        w.add_tensor(f"blk.{i}.attn_norm.weight", f(sd[p + "n1.w"], True))
        w.add_tensor(f"blk.{i}.attn_q.weight", f(q)); w.add_tensor(f"blk.{i}.attn_k.weight", f(k)); w.add_tensor(f"blk.{i}.attn_v.weight", f(v))
        w.add_tensor(f"blk.{i}.attn_output.weight", f(sd[p + "attn.proj.weight"]))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", f(sd[p + "n2.w"], True))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", f(sd[p + "mlp.gate.weight"]))
        w.add_tensor(f"blk.{i}.ffn_up.weight", f(sd[p + "mlp.up.weight"]))
        w.add_tensor(f"blk.{i}.ffn_down.weight", f(sd[p + "mlp.down.weight"]))
w.write_header_to_file(); w.write_kv_data_to_file()
if sd is not None: w.write_tensors_to_file()
w.close(); print("wrote", a.out)
