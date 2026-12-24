"""Model + data configs. Edit here; everything else imports from this file."""
from dataclasses import dataclass

VOCAB_SIZE = 32768  # BPE vocabulary learned from data (multiple of 64 -> tensor-core friendly)
# Ids VOCAB_SIZE .. VOCAB_SIZE+N_RESERVED-1 are special tokens added AFTER the BPE (chat roles, tool calls, spare slots).
# Pretraining data never contains them, but the model's embedding table already has rows for them, so SFT
# (chat / function calling) can start without resizing the model. See add_special_tokens.py.
N_RESERVED = 64
MODEL_VOCAB_SIZE = VOCAB_SIZE + N_RESERVED  # 32832, still a multiple of 64


@dataclass
class ModelConfig:
    vocab_size: int = MODEL_VOCAB_SIZE
    n_layer: int = 10
    n_head: int = 8
    d_model: int = 512
    ctx_len: int = 4096  # context window; 1024 was the old default. Attention cost per token grows with this.
    # SwiGLU hidden size; ~8/3 * d_model rounded to a multiple of 64
    d_ff: int = 1408


MODELS = {
    # LOCKED MAIN RUN (2026-12-15): 68.2M params (16.8M embedding + 51.4M in 16 blocks), 4B tokens, ctx 4096.
    # Same width as 50m, 16 layers instead of 10. head dim = 512/8 = 64.
    "70m": ModelConfig(n_layer=16, n_head=8, d_model=512, d_ff=1408),
    # ~48M params
    "50m": ModelConfig(n_layer=10, n_head=8, d_model=512, d_ff=1408),
    # ~110M params
    "100m": ModelConfig(n_layer=12, n_head=12, d_model=768, d_ff=2048),
    # ~153M params (same width as 100m, 18 layers instead of 12): the planned main run
    "150m": ModelConfig(n_layer=18, n_head=12, d_model=768, d_ff=2048),
    # tiny config for CPU smoke tests / pipeline debugging
    "tiny": ModelConfig(n_layer=2, n_head=4, d_model=128, ctx_len=128, d_ff=384),
}

# ---------------------------------------------------------------------------------------------
# Data. Five domains, each tokenized once into data_v2/<domain>/{train,val}.bin.
# The training MIX is applied at sampling time (train.py --mix), so changing it needs no re-prep.
# ---------------------------------------------------------------------------------------------
DOMAINS = ("cyber", "general", "hindi", "code", "math")
DEFAULT_MIX = {"cyber": 0.30, "general": 0.40, "hindi": 0.12, "code": 0.10, "math": 0.08}

# Each source is either an HF dataset (path/config/split/text_field) or a local .jsonl with a "text" field.
# Sources of one domain are read in order until the domain's token target is reached.
# gated=True means you must log in to Hugging Face and accept the dataset terms first (see DATA.md);
# prep_data.py skips a gated source it cannot open and says so, it does not fail.
SOURCES = {
    "cyber": [
        dict(name="cyber-public", local="data/raw/cyber_public.jsonl"),  # built by fetch_cyber_public.py
        # ~78M tokens of curated cyber text (company sites, cyber Wikipedia, MITRE). UNTESTED: gated, so the
        # text field name is assumed ("text"); hf_stream also tries a few fallbacks. Check after you get access.
        dict(name="primus-seed", path="trendmicro-ailab/Primus-Seed", config=None, split="train",
             text_field="content", gated=True),
        dict(name="primus-fineweb", path="trendmicro-ailab/Primus-FineWeb", config=None, split="train",
             text_field="content", gated=True),
    ],
    "general": [
        dict(name="fineweb-edu", path="HuggingFaceFW/fineweb-edu", config="sample-10BT", split="train",
             text_field="text"),
    ],
    "hindi": [
        dict(name="fineweb2-hindi", path="HuggingFaceFW/fineweb-2", config="hin_Deva", split="train",
             text_field="text"),
    ],
    # Code: OpenBMB UltraData-Code L2 (Apache-2.0; algorithmically relevant GitHub code, one split per language).
    # Python and JavaScript only; `splits` weights = docs taken per round (Python 2 : JavaScript 1).
    "code": [
        dict(name="ultradata-code-l2-py-js", path="openbmb/UltraData-Code", config="UltraData-Code-L2",
             splits={"py": 2, "js": 1}, text_field="content"),
    ],
    # Math: OpenBMB UltraData-Math L2 (Apache-2.0; quality-selected math web pages, LaTeX normalised).
    "math": [
        dict(name="ultradata-math-l2", path="openbmb/UltraData-Math", config="UltraData-Math-L2-preview", split="train",
             text_field="content"),
    ],
}

# NOT pretraining data: Primus-Reasoning / Primus-Instruct (chat-style; Reasoning is built from CTI-Bench tasks,
# our planned evaluation set, so training on it contaminates CTI-Bench scores). Keep them for the SFT stage only.

# Share of tokenizer-training text per domain (by characters). Hindi gets a larger share than its
# training share because Devanagari is 3 bytes/char and needs enough merges to avoid byte-level blowup.
TOKENIZER_MIX = {"cyber": 0.25, "general": 0.28, "hindi": 0.20, "code": 0.17, "math": 0.10}
