#!/usr/bin/env python3
"""
Overnight experimental runner for Agent A.

Requires the existing rsi_loop.py and rsi_physics.py in the same directory.
It does NOT overwrite either baseline file.

Improvements over the baseline experiment:
  * validation, auditor, and sealed-test parameter distributions are distinct;
  * meta-improver comparisons use matched proposal RNG streams;
  * meta-improver quality is the mean of its top two proposals, not its single
    luckiest proposal;
  * per-round state snapshots and append-only run-level manifests are written;
  * independent replicate seeds get separate output folders.

Important: this is a stronger bounded-RSI experiment, not a claim that AGI or
unbounded recursive self-improvement will emerge overnight.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import rsi_loop as core


# Separate parameter regimes. The auditor and sealed test do not reuse the
# validation ranges. These remain extrapolation tests of existing world laws,
# not genuinely unseen physical laws.
AUD_R = {
    "g": [(1.5, 2.8), (25.0, 35.0)],
    "Gc": [(0.3, 0.9), (16.0, 25.0)],
    "K": [(0.00010, 0.00025), (0.0070, 0.0100)],
    "eps": [(0.01, 0.04), (0.90, 1.20)],
}
TEST_R = {
    "g": [(6.5, 7.8), (24.0, 30.0)],
    "Gc": [(4.1, 4.8), (15.5, 17.0)],
    "K": [(0.00065, 0.00075), (0.0065, 0.0070)],
    "eps": [(0.16, 0.19), (0.82, 0.90)],
}


def install_experiment_controls():
    """Patch only the outer-loop experiment protocol; leave rsi_physics untouched."""
    original_make_envs = core.make_envs

    def separated_make_envs(role, base, n):
        rng = np.random.default_rng(base)
        if role == "train":
            ranges = core.TRAIN_R
        elif role == "val":
            ranges = core.HELD_R
        elif role == "aud":
            ranges = AUD_R
        elif role == "test":
            ranges = TEST_R
        else:
            raise ValueError(f"Unknown environment role: {role}")

        envs = []
        for i in range(n):
            fam = core.FAMILIES[i % len(core.FAMILIES)]
            params = {}
            for key in core.PARAMS_OF[fam]:
                intervals = ranges[key]
                lo, hi = intervals[int(rng.integers(len(intervals)))]
                params[key] = float(rng.uniform(lo, hi))
            envs.append({
                "id": f"{role}-{base}-{i}",
                "family": fam,
                "params": params,
                "seed": int(rng.integers(1 << 30)),
            })
        return envs

    core.make_envs = separated_make_envs

    # Matched random streams reduce noise when comparing M with M2. Averaging
    # the two strongest candidates reduces the single-winner's-curse effect.
    def matched_proposal_gain(self, M, L, findings, envs, base, tag, r):
        rng = np.random.default_rng([self.a.seed, r, 991])
        proposals = core.generate(L, M, findings, rng)
        deltas = []
        for p in proposals:
            ok, _ = self.A.static(0, L, self.hL, self.hL, p["changes"])
            if not ok:
                continue
            candidate = {**L, **p["changes"]}
            d, _ = self.d_paired(candidate, base, envs)
            deltas.append(float(d))
        if not deltas:
            return -1.0
        deltas.sort(reverse=True)
        return float(np.mean(deltas[:min(2, len(deltas))]))

    core.RSI.proposal_gain = matched_proposal_gain

    # Snapshot the currently retained state after every completed round.
    original_round = core.RSI.improvement_round

    def checkpointed_round(self, r):
        findings = original_round(self, r)
        snapshot = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "completed_round": r,
            "learner_hash": self.hL,
            "improver_hash": self.hM,
            "learner_spec": self.L,
            "improver_spec": self.M,
            "stats": self.stats,
            "note": "Inspection checkpoint; current version does not resume mid-run from this file.",
        }
        path = Path(self.a.out) / "state_latest.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(snapshot, indent=2, sort_keys=True))
        tmp.replace(path)
        return findings

    core.RSI.improvement_round = checkpointed_round


def git_revision(folder):
    try:
        p = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=folder, capture_output=True, text=True, check=True
        )
        return p.stdout.strip()
    except Exception:
        return None


def run_one(args, seed, root):
    run_dir = root / f"seed_{seed:04d}"
    summary_path = run_dir / "summary.json"
    if args.resume and summary_path.exists():
        print(f"[skip] seed {seed}: completed summary already exists", flush=True)
        return json.loads(summary_path.read_text())

    run_dir.mkdir(parents=True, exist_ok=True)
    run_args = argparse.Namespace(
        rounds=args.rounds,
        gens=args.gens,
        n_env=args.n_env,
        n_test=args.n_test,
        meta_every=args.meta_every,
        test_every=args.test_every,
        procs=args.procs,
        seed=seed,
        out=str(run_dir),
    )

    print(
        f"\n=== Agent A replicate seed={seed} rounds={args.rounds} "
        f"gens={args.gens} envs={args.n_env} procs={args.procs} ===",
        flush=True,
    )
    agent = core.RSI(run_args)
    try:
        summary = agent.run()
    finally:
        try:
            agent.f.flush()
            agent.f.close()
        except Exception:
            pass
        try:
            if agent.R.pool is not None:
                agent.R.pool.close()
                agent.R.pool.join()
        except Exception:
            pass

    summary["replicate_seed"] = seed
    summary["protocol"] = "separated_val_auditor_test_matched_meta_v1"
    summary["git_revision"] = git_revision(Path(__file__).resolve().parent)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main():
    ap = argparse.ArgumentParser(description="Run Agent A's bounded RSI experiment overnight.")
    ap.add_argument("--rounds", type=int, default=24, help="RSI rounds per independent replicate")
    ap.add_argument("--gens", type=int, default=150, help="learner generations per environment run")
    ap.add_argument("--n-env", type=int, default=8, help="training/validation/auditor environments")
    ap.add_argument("--n-test", type=int, default=20, help="sealed test environments")
    ap.add_argument("--seeds", type=int, default=3, help="number of independent replicate runs")
    ap.add_argument("--seed-start", type=int, default=100, help="first replicate seed")
    ap.add_argument("--meta-every", type=int, default=2, help="attempt meta-improvement every N rounds")
    ap.add_argument("--test-every", type=int, default=4, help="sealed-test reporting interval")
    ap.add_argument("--procs", type=int, default=4, help="worker processes per replicate")
    ap.add_argument("--out", default="overnight_agent_a", help="output directory")
    ap.add_argument("--resume", action="store_true", help="skip replicate folders with completed summaries")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    for required in ("rsi_loop.py", "rsi_physics.py"):
        if not (here / required).exists():
            raise SystemExit(
                f"Missing {required} beside {Path(__file__).name}. "
                "Copy this file into the Scratch-rsi project folder."
            )
    if min(args.rounds, args.gens, args.n_env, args.n_test, args.seeds, args.procs) < 1:
        raise SystemExit("rounds, gens, n-env, n-test, seeds and procs must all be >= 1")

    install_experiment_controls()
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)

    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args),
        "git_revision": git_revision(here),
        "python": sys.version,
        "numpy": np.__version__,
        "protocol": "separated_val_auditor_test_matched_meta_v1",
        "warning": "Sealed test is only read for initial/final reporting by the underlying RSI loop.",
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    summaries = []
    for i in range(args.seeds):
        seed = args.seed_start + i
        summary = run_one(args, seed, root)
        if summary:
            summaries.append(summary)
        # Append a concise completion record after each replicate.
        with (root / "replicates.jsonl").open("a") as f:
            f.write(json.dumps({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "seed": seed,
                "initial_T": summary.get("initial_T"),
                "final_T": summary.get("final_T"),
                "diff": summary.get("diff"),
                "diff_ci": summary.get("diff_ci"),
                "learner_changes_retained": summary.get("stats", {}).get("accepted"),
                "improver_changes_retained": summary.get("stats", {}).get("meta_accepted"),
            }) + "\n")

    if summaries:
        diffs = np.asarray([s["diff"] for s in summaries], dtype=float)
        aggregate = {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "n_replicates": len(summaries),
            "replicate_diffs": diffs.tolist(),
            "mean_replicate_diff": float(diffs.mean()),
            "sd_replicate_diff": float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0,
            "replicates": summaries,
            "interpretation": (
                "Independent replicate summary. A positive mean is not by itself proof of RSI; "
                "inspect whether improver changes replicate and whether gains transfer."
            ),
        }
        (root / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True))
        print("\n=== OVERNIGHT AGGREGATE ===")
        print(f"replicates: {len(summaries)}")
        print(f"mean sealed-test change: {diffs.mean():+.4f}")
        print(f"replicate SD: {aggregate['sd_replicate_diff']:.4f}")
        print(f"Results: {root}")
    else:
        print("No completed replicate summaries found.", flush=True)


if __name__ == "__main__":
    main()
