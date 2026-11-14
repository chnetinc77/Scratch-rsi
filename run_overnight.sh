#!/usr/bin/env bash
set -euo pipefail

# Run from the Scratch-rsi project directory.
# Edit WORKERS if your server has a different number of CPU cores.
WORKERS="${WORKERS:-4}"
OUT="${OUT:-overnight_agent_a}"

python3 -m py_compile rsi_physics.py rsi_loop.py rsi_overnight.py
python3 rsi_loop.py --selftest

mkdir -p "$OUT"
nohup python3 -u rsi_overnight.py \
  --rounds 24 \
  --gens 150 \
  --n-env 8 \
  --n-test 20 \
  --seeds 3 \
  --seed-start 100 \
  --meta-every 2 \
  --test-every 4 \
  --procs "$WORKERS" \
  --out "$OUT" \
  --resume \
  > "$OUT/console.log" 2>&1 &

PID=$!
echo "$PID" > "$OUT/process.pid"
echo "Agent A overnight run started. PID=$PID"
echo "Monitor: tail -f $OUT/console.log"
echo "Check:   cat $OUT/aggregate.json"
