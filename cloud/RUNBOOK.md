# Running the 70M pretraining on RunPod

Locked run: `70m` (68.2M params), 4B tokens, ctx 4096, 7,629 steps. You do the steps that cost money or need keys.

## 0. Before you start

- RunPod account with credit. About $30 gives room for the speed test, the run and one restart.
- An SSH key on the Mac (`~/.ssh/id_ed25519`), its **public** half added in RunPod settings. Never paste private keys or tokens into chat.

## 1. Storage and data (DONE 2026-12-23)

Network volume `hextech-data` (id `<volume-id>`, **50 GB, EUR-IS-1**, standard, $0.09/GB/month) holds the code in `/workspace/hextech` and a **cut copy of `data_v2` (8.4 GB)**: each `train.bin` is trimmed to what a 4B-token run at the default mix needs (+5%), validation files are whole. All 16 files passed `sha256sum -c` on the pod against `cloud/SHA256SUMS.cut` (the checksum file on the volume is that cut version). Your Mac's `data_v2` is unchanged.

Because it is cut, a run that changes `--mix` or goes past ~4.2B tokens would read some domain more than once; upload more of that file first (`cloud/s3_upload.py`).

## 2. GPU pod

1. Create the pod in **EUR-IS-1** (the volume only works there): **Secure Cloud, A100 80GB SXM** (PCIe had no stock on 2026-12-23), a current **PyTorch** template, volume mounted at `/workspace`, expose TCP port 22, copy the SSH-over-TCP IP and port.
2. In the pod: `apt-get update && apt-get install -y rsync tmux`

A100 SXM is about $2.19/h on Secure Cloud. RunPod needs at least one hour of credit to start a pod. Never let the balance reach $0: the volume keeps billing and can be deleted.

### If you ever need to upload more data

Use the S3 API (boto3 against the RunPod S3 endpoint, with the S3 secret in your environment), not ssh. A single ssh stream from the Mac reached only 0.1-1 Mbit/s over the high-latency link; 16 parallel S3 parts reached 20-27 Mbit/s. RunPod's server-side "complete multipart upload" is far too slow (~0.3 MB/s, then HTTP 524), so the script joins the staged parts on the pod itself and aborts the upload.

## 3. Set up and speed test (on the pod)

```bash
cd /workspace/hextech && bash cloud/setup.sh
```

```bash
tmux new -s train
```

```bash
bash cloud/speed_test.sh
```

Check before going on:

| Check | Expected |
|---|---|
| Loss at step 1 | about 10.4 |
| Loss by step 30 | falling |
| Resume test | prints `resumed from step 30` |
| Best size | highest `tok/s` at step 30; a failed size usually means out of memory |
| `full run ~X h` | X times the hourly price is your cost |

## 4. Train

```bash
MICRO_BS=8 bash cloud/train.sh
```

Use the best size from step 3. Detach with `Ctrl-b d`; reattach with `tmux attach -t train`.

- Checkpoint every 500 steps to `runs/70m/ckpt.pt`, validation every 250 to `runs/70m/log.csv`.
- After a crash or preemption, run the same command again. It resumes exactly.
- `train.py` refuses to overwrite a checkpoint, and refuses to resume with different settings.
- If loss turns into NaN it stops and keeps the last good checkpoint.

## 5. When it prints `done`

Download from the Mac, then **stop or delete the pod** (the volume is billed separately until you delete it).

```bash
rsync -av --partial -e "ssh -p NNNNN -i ~/.ssh/id_ed25519" root@IP:/workspace/hextech/runs/70m/ runs/70m/
```

```bash
.venv/bin/python sample.py runs/70m/ckpt.pt "The CVE-2024"
```
