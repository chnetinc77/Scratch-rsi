# Agent A — overnight RSI experiment

## What this package does

This adds an overnight experiment driver without replacing the existing
`rsi_physics.py` or `rsi_loop.py`.

It runs multiple independent replicates of the existing bounded RSI loop and
adds three protocol improvements:

1. **Separate distributions:** training, validation, auditor and sealed-test
   environments use different parameter ranges. This reduces direct reuse of
   the same held-out distribution across all evaluation roles.
2. **Matched meta comparisons:** the original and modified improvers receive
   matched proposal-generation random streams, and their score is the mean of
   their top two proposals rather than the single best proposal.
3. **Run records:** each replicate has its own folder, with event logs,
   summary, per-round state snapshots and console output.

The physics learner remains unchanged. The diagnosis/remedy code in `rsi_loop.py`
is still hand-designed, and the improver still modifies a declarative parameter
specification rather than rewriting arbitrary executable code. This is a
bounded RSI research experiment, not a completed autonomous RSI/AGI system.

## Install

From the server:

```bash
cd ~/Scratch-rsi
# Copy rsi_overnight.py and run_overnight.sh into this folder.
chmod +x run_overnight.sh
python3 -m pip install --user numpy
```

If the project already runs, NumPy is likely installed.

## Quick test first

```bash
python3 -m py_compile rsi_physics.py rsi_loop.py rsi_overnight.py
python3 rsi_loop.py --selftest
python3 rsi_overnight.py --rounds 2 --gens 20 --n-env 3 --n-test 5 \
  --seeds 1 --procs 1 --out smoke_test
```

The smoke test should finish before starting the overnight run.

## Overnight run

```bash
./run_overnight.sh
```

Or run directly:

```bash
python3 -u rsi_overnight.py \
  --rounds 24 --gens 150 --n-env 8 --n-test 20 \
  --seeds 3 --seed-start 100 --meta-every 2 \
  --test-every 4 --procs 4 --out overnight_agent_a --resume
```

Monitor:

```bash
tail -f overnight_agent_a/console.log
```

Stop:

```bash
kill "$(cat overnight_agent_a/process.pid)"
```

## Output

- `manifest.json` — configuration and code revision.
- `replicates.jsonl` — one completion record per replicate.
- `aggregate.json` — aggregate result across completed replicates.
- `seed_0100/events.jsonl` — detailed event history.
- `seed_0100/summary.json` — sealed-test result for that replicate.
- `seed_0100/state_latest.json` — last retained learner/improver specifications.

`--resume` skips replicate folders that already contain a completed `summary.json`.
An interrupted replicate is restarted from its initial specification; the current
runner does not resume a partially completed replicate from `state_latest.json`.

## How to interpret the result

Do not call the system recursively self-improving just because the final physics
score increases. Inspect:

1. Did sealed-test performance improve beyond run-to-run noise?
2. Were any improver modifications retained?
3. Did the modified improver outperform its parent on independent auditor
   environments?
4. Did gains replicate across independent seeds?
5. Did improvements transfer to the separate test parameter ranges?

A stronger next milestone is to make diagnosis and remedy rules editable and
learned from an append-only archive, then test transfer to genuinely new
physical laws. The current worlds still use the same underlying equation
families; changing constants is parameter extrapolation, not discovery of a
new law.
