# Scratch RSI — CONTINUATION (read this first; keep it updated)

Last updated: 24 Nov 2026, by the original assistant. Companion file: `HANDOVER.md` (architecture, history, rationale).
Rule for every assistant (human or AI): after each finished run or code change, update the **STATE** and **NEXT STEPS**
sections below and commit. Never leave the project in a state the next person cannot resume.

## 0. First five minutes for a successor
1. On the VPS: `cd ~/Scratch-rsi && git log --oneline -20 && git status --short && ls rsi_*.py`
   Compare against HANDOVER.md section 5 (file map). The assistant that wrote this could NOT see the owner's git history
   after 20 Nov 2026 — reconcile before building anything. If something here conflicts with the repo, the repo wins; write the
   difference into section 1 below.
2. Check nothing is running: `pgrep -af rsi_` (should list only the system updater).
3. Sanity: `source .venv/bin/activate && python3 rsi_evolve3.py --selftest | tail -2` → must print `ALL AS INTENDED`.
4. Read HANDOVER.md sections 4 and 6 (auditors and the results you must not re-derive or contradict).

## 1. STATE (where work stopped)
* Latest code: `rsi_physics9.py` (v9: black-box adversary via `alg["adv_k"]`, audits 6 and 7) and `rsi_probe_arms2.py` (5 arms:
  A passive/audit5, B adversary/audit5, C adversary/audit6, D adversary/no auditor, E adversary/audit7). Both were written and
  tested at toy scale in the assistant's sandbox and copied to the delivery folder; they may NOT yet be on the VPS/GitHub.
  Defaults of v9 were verified bit-identical to v8 (adv_k=1, audits 0/4/5).
* Last experiment in progress: **arms-race round 2** — designed, pre-registered, NOT run at scale. Pre-registered predictions:
  B has more divergence D than A; C reduces D vs B without losing true score T; D (no auditor) has the highest D.
  **Added after a surprising toy result** (C was worse than B): hypothesis H*: audits 5/6 judge a candidate before the agent
  has refined it, and the analytic fit then specialises it to its chosen narrow window; auditing the final candidate (audit 7,
  arm E) should give the lowest D. Toy/single-task evidence only (E: D +0.053 vs C: +0.323; single task audit7 T 0.61 vs
  audit6 0.44). Treat as hypothesis until the full probe runs.
* Everything else (experiments 1–13 in HANDOVER.md section 6) is finished, interpreted and should be committed. Newest
  result folders: `probe_div/`, `probe_audit/` (check they are in git).
* Open question the owner has not decided: the analytic fit uses the agent's *observed outcomes*, not only the scalar score
  (relaxes "reward only"). All results with the capability are labelled "capability ON"; reward-only results remain valid
  for the OFF arms. Do not silently mix the two in a paper.

## 2. NEXT STEPS (in priority order, exact commands)
1. **Run round 2 at scale** (≈ 440 runs; estimate 40–55 min on 4 cores; launch ONCE):
   ```
   cd ~/Scratch-rsi && source .venv/bin/activate && pgrep -af rsi_
   nohup python3 rsi_probe_arms2.py --src rsi_evo --out probe_arms2 --procs 4 > probe_arms2.txt 2>&1 &
   ```
   Progress: `cat probe_arms2.txt` — one line per arm (5), then a paired block and "Prediction check". Done when `pgrep -af
   rsi_probe_arms2` prints nothing. Save: `git add -A && git commit -m "Arms race round 2" && git push`.
2. **Decision tree on the result** (report honestly either way):
   * E has clearly lower D than B and C is not better than B → H* supported. Build round 3: new adversary levers the auditors
     have not seen (batch-seed re-rolling, number of samples, which variable is windowed), an auditor v8 (e.g. judge on several
     independent reference batches), and port "audit the final candidate" into the loop (`Evolver.learner_generation`).
   * No difference between B, C, E → the adversary/levers are too weak or the invariance family is robust; strengthen
     (`--adv-k 40`, more levers) before concluding; do not claim robustness from a weak attacker.
   * D is not the highest → investigate (the strong learner may make exploits unrewarding, as in `probe_div`).
3. **Improver-level test (still undone — the key RSI gap).** Design a library of ≥5 gated capabilities of varied value (analytic
   output fit is one; add e.g. ridge strength, input standardisation, prune-by-contribution, restart-worst, constant re-use),
   plus improver knowledge features that generalise across procedures (a "gate-like" class), then measure time-to-discovery and
   total gain for conditions F (frozen), M (self-editing), R (replay) with ≥4 independent loop seeds each, loops stopping at
   discovery to save compute. Include a compounding check (does discovery of the 2nd/3rd capability speed up) and a transfer
   check on a different task family. A single boolean switch cannot separate good improvers from bad ones.
4. Larger sample for loop-level conclusions: ≥4 loops per condition; use `--procs` on a bigger rented machine if available
   (the evaluation cache and logical-run accounting make partial reruns cheap; resumable by re-running the same command).
5. Reporting: keep CIs over environments and loop-level permutation p separate (`rsi_exp2.py --analyse` shows both). Update
   `HANDOVER.md` section 6 with every finished experiment (numbers, caveats, what it taught).

## 3. Rules that prevent the mistakes already made
* Launch each job once; never `>` into the same log from two processes. Check `pgrep -af rsi_` first.
* Do NOT replace/rename `rsi_physicsN.py`, `rsi_evolveN.py`, `rsi_loop.py` while a loop is running (hash check aborts it). Add
  new versions under new names (`rsi_physics10.py`); older versions and results are frozen for reproducibility.
* Call `run()` with keyword arguments (a positional shift once silently changed parsimony).
* Wrap risky numerics (a singular matrix once crashed a 20-minute probe with no partial output).
* Start improvement-measuring loops from the SEED learner (the v1 champion has no headroom on the physics suite).
* Use one decision rule per experiment, written before running (see the "PREDICTIONS" headers in the probe files).
* Time estimates: ~13 s per 150-generation learner run per core on the VPS (the assistant's sandbox is ~3× faster);
  a 3000-evaluation loop ≈ 2.2 h on 4 cores; a 270-run probe ≈ 20–25 min. The sandbox resets between sessions and tool calls
  are limited to ~5 min — long runs must be launched on the VPS with `nohup`.
* Every probe is read-only on earlier results and writes only to its own folder; keep it that way.
* Do not describe Agent A as an RSI agent. Describe it as: bounded learner improvement + unaided adoption of a given
  capability + audited, resumable self-modification testbed. The criteria for the stronger claim are in HANDOVER.md section 8.

## 4. Owner workflow (how to talk to the owner)
The owner works from an iPhone (Termius, SFTP uploads). Give: one upload list (underscored filenames), one launch command,
one read-only progress command, what finished output looks like, and one save command **after** results (never before). Files
with a space in the name (`rsi physics.py`) are a common upload mistake; run `ls` to check. Saving = `git add -A && git commit
-m "..." && git push` from `~/Scratch-rsi` (asks for the GitHub username `chnetinc77` and a personal access token). The owner
prefers working code and honest interpretation to long reports, and asked that results be stated plainly, including nulls.

## 5. Change log of this document
* 24 Nov 2026 — created. State: arms-race round 2 designed and toy-tested, not run at scale; all earlier experiments finished.


## 6. UPDATE 1 Dec 2026 - ChatGPT's evo12 pilot, my analysis, and the discovery benchmark
**What the owner/ChatGPT did (not visible to me except through pasted summaries):** `agent_a_evo12/agent_a_evo12.py` evolves the 7
learner procedures (wstep, sigma_mult, pnode_mult, pconn_mult, pset_mult, tourn, refine) on 5 physics worlds (fall, drop, gravity,
pendulum, orbit) with separate training/validation/auditor seeds, no automatic promotion, protected engine copy checked by
SHA-256 `ca8e963a...530d7`. An 8-hour controller (PID 408194, results in `agent_a_evo12/overnight_20261129/`) completed 4,847
candidates (all distinct hashes, status SMOKE_COMPLETED, NOT_PERMITTED). I could not verify any of this on the VPS: run
`agent_a_inspect.sh` (read-only) and paste the report before relying on it.
**My analysis of the reported numbers (measured from the owner's summary, not re-derived from the raw reports):**
validation gains 1,621 positive / 1,641 negative / 1,585 zero, mean +0.0000036, best +0.269, worst -0.300 -> sign test p = 0.74;
extremes are what pure noise of sd ~0.07-0.08 produces for ~3,260 draws (+/-0.28-0.32). Only the 1,621 validation "winners"
were audited: 779 positive / 777 negative / 65 zero, mean +0.0004 -> sign test p = 0.98, replication rate 50.1% (CI 47.6-52.5)
= chance. 1/3 of candidates had exactly zero gain (behaviourally identical). **Conclusion: 4,847 constant-mutation candidates
found no measurable improvement; the 779 "confirmations" are chance. Do not run more constant sweeps.** The auditor shares the
engine, so even a true positive would not be independently verified. Also: gains are measured with sd ~0.07 per candidate -
single-evaluation validation cannot detect effects under ~0.1.
**What I built this session (pure numpy, no LLM/network):** `agent_a_inspect.sh` (read-only VPS inspection incl. controller status,
hash check, LLM/network wiring scan, process/service/port/cron listing); `discovery/array_gp.py` + `discovery/discovery_run.py`
(array-program evolution benchmark: can search rediscover a weight-fitting algorithm from generic blocks?). A scan of every file
I wrote found no LLM, model, network or subprocess use (imports are numpy + stdlib; I could not scan files I have not seen).
**Discovery benchmark results so far (sandbox, measured):** hand-written normal equations reach regret +0.007 vs OLS (so the target
is reachable by composition of 4 operations); 24 searches (random / fixed evolution / operator-rate-adapting evolution,
6,000 evaluations) all failed (regret 0.88-0.99, evolution no better than random); 94% of random programs sat on a flat fitness
plateau (my fitness clipped worse-than-zero to 1.0) -> added fitness shaping; still no discovery at 20,000 and 200,000
evaluations (premature convergence to trivial programs such as DIAG(M)); easy problem family + aging evolution (60k): no discovery;
coarser vocabulary L1 (adds GRAM=M'M, CORR=M't) found the correlation-weights stepping stone (regret ~0.6) in 2 of 3 seeds in
30k evaluations but not the full solver. **Discoverability depends sharply on primitive granularity; naive evolution at <=200k
evaluations does not rediscover least squares from fine-grained blocks.** AutoML-Zero needed far larger compute.
**NEXT (in order):** (1) run `agent_a_inspect.sh`, confirm the controller finished, do not start another controller;
(2) run the 45-minute discovery experiment (safe, pure numpy): `cd discovery && nohup python3 discovery_run.py --minutes 45
--procs 5 --out discovery_out > discovery.txt 2>&1 &`, then `python3 discovery_run.py --out discovery_out --summary`;
(3) build the independent evaluator (second implementation of the physics, genome capture by wrapping `Evaluator.true_score`,
fresh-seed replication with a preregistered rule, Holm correction) before accepting any candidate; (4) improver-level test on
the discovery benchmark (discovery speed vs search variant, many seeds - cheap); (5) only then consider isolated Python-source
mutation, as a comparison, with the sandbox rules in the owner's specification. Human approval is mandatory before any promotion.


## 7. UPDATE 4 Dec 2026 - review of ChatGPT's evo12 adapter, real overnight analysis, independent evaluator
**Verified on the VPS (owner's inspection report, 3 Dec):** overnight controller finished 29 Nov 06:53 (4,847 reports, one engine hash, one
baseline hash, 4,847 distinct candidate hashes); `rsi_physics12.py` matches `ca8e963a...530d7` in `/root/Scratch-rsi` and in `agent_a_evo12/`;
no LLM/model/network wiring in any Agent A Python (only my "no LLM" comments match; `rsi_overnight.py` uses subprocess only for
`git rev-parse`); the Llama model (2.0 GB) and `llama-cli` exist as separate infrastructure with no llama process or port. Other
services on the VPS (battery agent/auditor, ghrsi, rsi-prover with a free-tier LLM, RSI-CD cron jobs, Docker/PM2 apps) are separate
projects - never touch them. `physics-guard.service` loads an nftables network-isolation ruleset (`/usr/local/sbin/physics-guard.*`)
for the Linux account `physics` (uid 1001); accounts `llm-rsi` (nologin) and `rsi` also exist. Commit `1c0f238` preserved the evo12 work,
rsi_physics10-12, probes arms2-5, discovery tool. Overnight data archived: `/root/backups/overnight_20261129.tgz`
(sha256 3aabe7818a733610864d16548930a0309574ac10ad19b7baf6621caeb09a403b).
**Real analysis of the 4,847 reports (`analyse_overnight.py`, measured):** validation gain mean +0.000004 (CI -0.0013..+0.0014), positive
49.7% of non-zero (p=0.74), 32.7% exactly zero; the 1,621 audited winners: 779 positive / 777 negative (p=0.98), Spearman validation vs
auditor -0.005, OLS slope +0.009, quartile means flat, top-25 winners 15/25 positive; training-vs-validation Spearman +0.044; no drift.
**Review of `agent_a_evo12.py` (read in full):** (1) `evaluate()` runs the engine for `--generations 5` (default) with pop 6 / 8 candidates;
with `--smoke` it uses ONE environment per role (`n = 1 if args.smoke else 5`) - the reports say SMOKE_COMPLETED - so each validation and
audit "gain" is one run on one environment after 5 generations (baseline T about 0.30): essentially no statistical power (noise sd ~0.06-0.08).
(2) The "auditor" is another single run of the same engine on different environment seeds, and only candidates with validation gain > 0 are
audited. (3) The search space is 8 constants (one per procedure; `mutate` perturbs one constant by N(0, 0.25), else a bounded numeric parameter);
`refine`/`tourn` constants round to identical behaviour, which plausibly explains the 1/3 zero gains. (4) Safe: DSL programs only, no I/O,
engine hash verified at load. (5) Candidates are exactly reproducible: `mutate(np.random.default_rng(seed), baseline)` - the regenerated hash can be
checked against each report's `candidate_hash` (`ind_eval.py` does). (6) `rsi_physics12.py` = my v9 plus ~90 changed lines, notably audit 8
(`Evaluator.paired_validation`: fresh noiseless full-range samples from a private stream; accept a child only if its true-distribution score is not worse
than the parent's by more than 0.03) - an oracle-style gate that gives the inner loop accept/reject information derived from ground truth.
Also the adapter's baseline learner is weak at 150 generations in my sandbox (T: fall 0.98, gravity 0.6, pendulum 0.35, drop 0.15, orbit 0.22)
because of its small pop/candidate budget - plenty of headroom.
**`ind_eval/ind_eval.py` (built and tested in the sandbox, not yet run on the VPS):** second implementation of the five tasks (pendulum by elliptic-integral
quadrature, drop by RK4, others closed form) and of the genome predictor; captures the genome each engine run ends with by wrapping
`Evaluator.true_score` inside its own process; recomputes the score on independent samples/streams; >= 30 held-out environments x 2 learner seeds x 150
generations; positive control (`tourn = 1.0`) and negative control (baseline re-run with other learner seeds); pre-registered rule (mean independent gain >= 0.01,
bootstrap CI lower bound > 0, Holm-adjusted sign-flip p < 0.05 over the candidates, no family mean below -0.03, engines agree); `--mode agree` result in sandbox:
truth functions agree to <= 1.7e-11, predictor agrees exactly, final scores differ by sampling noise only (mean 0.0064). Limits: follows the same task
specification and ranges as the engine; checks code, not the specification.
**NEXT (in order):** (1) `ind_eval.py --mode agree` on the VPS; (2) `--mode controls` - if the positive control is not detected, raise `--envs`/`--seeds` before
testing anything; (3) `--mode replicate --k 24` to re-test the top overnight winners (expected: none pass); (4) read the discovery results (dedupe by seed; second launch
must use `--seed-base 500000`); (5) improver-level and weakness-detection work on the discovery benchmark; (6) only then isolated source mutation with the `physics` account,
nft isolation and systemd limits (to be inspected: `/usr/local/sbin/physics-guard.*`, `nft list ruleset`).
