#!/usr/bin/env bash
# Run once on the pod (PyTorch template). Checks the GPU, installs the two extra packages, verifies the upload.
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q numpy tokenizers   # the template python is "externally managed" (PEP 668); this container is disposable. torch comes with the template
python -c "
import torch
assert torch.cuda.is_available(), 'no CUDA GPU visible'
assert tuple(map(int, torch.__version__.split('.')[:2])) >= (2, 4), 'need torch 2.4 or newer'
print('torch', torch.__version__, '| bf16', torch.cuda.is_bf16_supported())
"
echo "verifying data checksums (a few minutes)..."
(cd data_v2 && sha256sum -c --quiet SHA256SUMS) && echo "data OK"
