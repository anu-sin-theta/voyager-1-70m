#!/usr/bin/env bash
# Build the full training data pools from scratch, in order. Safe to re-run (downloads are cached).
#   ./make_data.sh                          # default pools (below) into data/
#   OUT=data5b ./make_data.sh               # build somewhere else
#   POOL_MATH=500_000_000 ./make_data.sh    # override one pool size
#
# POOLS vs MIX: each domain is tokenized once into a pool that is LARGER than one training run needs.
# The share each domain gets in a run is chosen at training time (train.py --mix), so changing the mix
# or the run length needs no rebuild. verify_data.py checks that a planned run (TRAIN tokens at the default
# mix) never repeats data. Pool sizes are targets: a source that runs out ends early and is reported.
#
# The tokenizer is trained once (step 2) from all five domains. If $OUT/tokenizer.json already exists it is
# REUSED: never retrain it after token files exist, it would silently invalidate them.
# Needs ~30 GB free disk (raw cache + token files); about 2 hours on an M1 Pro (network + CPU bound).
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
OUT=${OUT:-data}
num() { echo $((${1//_/})); }
POOL_CYBER=$(num ${POOL_CYBER:-2_200_000_000})
POOL_GENERAL=$(num ${POOL_GENERAL:-3_500_000_000})
POOL_HINDI=$(num ${POOL_HINDI:-1_200_000_000})
POOL_CODE=$(num ${POOL_CODE:-1_500_000_000})
POOL_MATH=$(num ${POOL_MATH:-1_500_000_000})
TRAIN=$(num ${TRAIN:-5_000_000_000})   # planned training run, used only for the final verify

echo "== 1/6 public cyber corpus (MITRE, CWE, CAPEC, KEV, Sigma, NVD) -> data/raw/cyber_public.jsonl"
$PY fetch_cyber_public.py --nvd

echo "== 2/6 tokenizer (cyber + English + Hindi + code + math) -> $OUT/tokenizer.json"
mkdir -p "$OUT"
if [ -f "$OUT/tokenizer.json" ]; then
  echo "   $OUT/tokenizer.json already exists -> reusing it (never retrain: it would invalidate existing token ids)"
else
  $PY train_tokenizer.py --chars 400_000_000 --out "$OUT/tokenizer.json"
fi

echo "== 3/6 tokenizer quality"
$PY check_tokenizer.py --tokenizer "$OUT/tokenizer.json"

echo "== 4/6 tokenize the five domains in parallel (logs: $OUT/prep_*.log)"
for pair in "general:$POOL_GENERAL" "hindi:$POOL_HINDI" "code:$POOL_CODE" "math:$POOL_MATH" "cyber:$POOL_CYBER"; do
  d=${pair%%:*}; n=${pair##*:}
  $PY prep_data.py --domain "$d" --tokens "$n" --tokenizer "$OUT/tokenizer.json" --out-dir "$OUT" > "$OUT/prep_$d.log" 2>&1 &
done
wait

echo "== 5/6 final numbers"
for d in general hindi code math cyber; do echo "[$d]"; tr '\r' '\n' < "$OUT/prep_$d.log" | grep -E "done\.|!!" | tail -2; done

echo "== 6/6 verify against a planned $TRAIN-token run at the default mix"
$PY verify_data.py --data-dir "$OUT" --tokenizer "$OUT/tokenizer.json" --train-tokens "$TRAIN"
