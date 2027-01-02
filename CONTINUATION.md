# Scratch RSI — CONTINUATION (read this first; keep it updated)

> **WHO MAINTAINS THIS (updated 13 Dec 2026).** The owner states that ChatGPT is no longer involved: **Claude is the only builder.** These two files (HANDOVER.md, CONTINUATION.md) are continuity notes so that a fresh Claude session
> (sessions expire and do not remember earlier conversations) - or a human - can resume without redoing work. Where they mention ChatGPT, it is only as the author of earlier artefacts that remain in the repo as history: `agent_a_evo12/agent_a_evo12.py`,
> `rsi_physics10.py`-`rsi_physics12.py`, `rsi_probe_arms3.py`-`rsi_probe_arms5.py` and the 4,847-candidate overnight pilot. Claude has read `rsi_physics12.py` and `agent_a_evo12.py` but NOT `rsi_physics10/11` or `rsi_probe_arms3-5`.
> **How to resume in a new Claude chat:** upload HANDOVER.md and CONTINUATION.md (and, if code is needed, the newest files from the repo) and say: "Continue Scratch RSI from CONTINUATION.md; start with section 0 and the newest numbered section." Then paste the output of
> `cd ~/Scratch-rsi && git log --oneline -10 && git status --short` so the new session can reconcile with the repo. The repo on GitHub (`chnetinc77/Scratch-rsi`) is the source of truth; commit after every finished experiment.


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


## 8. UPDATE 9 Dec 2026 - discovery result on the VPS, end-to-end test of a discovered algorithm
**VPS results (owner's pasted output):** `ind_eval.py --mode agree` PASS on the VPS (engine hash verified; truth functions agree to 1.7e-11; predictor exact;
score difference = sampling noise 0.0064). Discovery run (10 unique runs after ignoring 6 repeated seeds): vocabulary L0 (fine-grained blocks) 0/6 reached
regret <= 0.05 (median regret +0.66, mean ~290k evaluations/run); vocabulary L1 (adds GRAM = M'M and CORR = M't) 3/4 reached it (median 62,000 evaluations),
median final regret 0.000, median +0.031 on the hard family it never trained on; best program `v1 = CORR(M,t); m1 = GRAM(M); m2 = ADDI(m1,c0);
v2 = SOLVE(m2,v1)`, c0 = 1e-8 = ridge-regularised normal equations. Fisher exact (3/4 vs 0/6) p = 0.033. Interpretation: search composed a working weight-fitting
procedure from building blocks; discovery cost depends sharply on block granularity; the blocks GRAM/CORR contain most of the answer, so this is
rediscovery of a known algorithm, not a novel one. `ind_out` controls and the replicate job were started together (duplicate baseline runs, harmless).
`physics-guard.service` = nft rule `meta skuid 1001 oifname != "lo" reject` (user `physics`): it blocks every non-loopback interface but NOT loopback, so
a process running as `physics` can still reach services listening on localhost (PM2/Docker apps on ports 5000, 3001, 3010, 5432). For any sandbox that executes
candidate Python source, ALSO use systemd-run with PrivateNetwork=yes (as the Nov pilot did) - the nft guard alone does not guarantee "no LLM access".
**End-to-end sandbox test (NOT yet run on the VPS):** `ind_eval.py --mode discovered` replaces ONLY the solving step of the engine's analytic fit with the discovered
program (safe whitelisted interpreter, same data/view/edits). Sandbox, 60 generations, 15 held-out environments, 1 learner seed, independent evaluator:
discovered program +0.352 [+0.231, +0.482]; hand-written analytic fit +0.351; negative control -0.020 (noise floor); `tourn_1` positive control NOT detected at this size
(-0.078; the protocol lacks power for ~0.05 effects at 15 envs x 60 generations - to be re-checked at 30 envs x 2 seeds x 150 generations).
**NEXT:** after the running `ind_eval` jobs finish: upload the new `ind_eval.py`, run `--mode discovered --from-results ../discovery/discovery_out/results.jsonl --out ind_out
--procs 3 --envs 30 --seeds 2` (same settings as controls so baseline runs are reused), read `--mode summary`; then (a) improver-level test on the discovery benchmark
(L1 discovery speed vs search variant over >= 20 seeds - cheap), (b) compounding: use the discovered solver as a building block and search for the next capability,
(c) weakness detection, (d) isolated source mutation only with PrivateNetwork=yes plus the nft guard.


## 9. UPDATE 9 Dec 2026 (later) - VPS controls: the protocol's power, and the improver-level test
**VPS controls (30 environments x 2 learner seeds x 150 generations, independent evaluator, measured):** negative control (baseline re-run, other learner seeds) +0.0167
[-0.045, +0.083] (no false positive); positive control `tourn = 1.0` -0.0033 [-0.065, +0.071] -> NOT detected. Per-environment gain sd about 0.18-0.19 (the adapter's baseline
learner, pop 6 / 8 candidates, is very noisy). Consequences (arithmetic from those intervals, one-sided alpha 0.05, 80% power): smallest detectable true gain at 30 environments
about 0.083; detecting +0.05 needs about 83 environments, +0.03 about 231, +0.10 about 21. So this protocol can rule out LARGE effects but cannot confirm or exclude effects of ~0.05;
"0 overnight candidates pass" must be read as "no large effects", never as "no real small improvements". The hand-written analytic fit (+0.33) was detected with 5 environments.
Partial replicate results so far (still running): cand_1913 +0.022 [-0.047, +0.090], cand_4313 -0.004, cand_2067 -0.035 (11 envs) - all consistent with zero.
Design lesson: aim experiments at capabilities with large effects; constant-tuning effects are below this evaluator's resolution at affordable cost.
**New tool `discovery/improver_test.py` (+ `adapt` option in `array_gp.search_aging`)**: paired test of whether search that learns its own variation-operator rates (credit assignment)
discovers the L1 weight-fitting algorithm faster than the same search with fixed rates (same problems and random streams); resumable; summary gives reached counts, paired cost
difference and a sign-flip permutation p. Sandbox smoke test only (budget 30k: nothing reached, as expected - the VPS found the solver at a median of 62k evaluations).
Run on the VPS after the `ind_eval` jobs finish: `cd ~/Scratch-rsi/discovery && nohup nice -n 10 python3 improver_test.py --seeds 16 --budget 120000 --procs 3 --out improver_out > improver.txt 2>&1 &`.


## 10. UPDATE 9 Dec 2026 (evening) - VERIFIED on the VPS: discovered program improves the real learner; experience-grounded discovery built
**VPS result (independent evaluator, 30 held-out environments x 2 learner seeds x 150 generations, adapter baseline learner, measured):**
`lsq_discovered` (the ridge-normal-equations program found by search, plugged in as the solving step of the engine's analytic fit) **+0.3605 [+0.266, +0.463]**,
Holm p < 0.001, engine's own score agrees (+0.3620); hand-written analytic fit `lsq_engine` +0.2996 [+0.202, +0.409]; negative control +0.017 (no false positive).
Replication of the top overnight winners (still running): 7 tested so far, none passes (cand_1913 +0.022, cand_2067 -0.022, cand_3358 -0.029, cand_4313 -0.004, cand_5000 +0.033;
cand_3198 +0.095 with only 7 environments, p 0.06, Holm 0.37 - preliminary, wait for 30 environments). The summary line "1 of N overnight candidates meet the rule" in the
earlier version counted the discovered program; the new `ind_eval.py` says "tested candidates" and also prints per-world gains and a paired discovered-minus-handwritten comparison.
**Classification (owner's categories):** successful code execution: yes. Successful Python SOURCE modification: NO (the discovered program is a whitelisted array program run by a safe
interpreter; I integrated it through a harness, Agent A did not). Improved training performance: yes. Improved held-out physics performance: yes (above). Autonomous algorithm
discovery: PARTIAL - the search composed regularised normal equations from supplied blocks (GRAM, CORR, SOLVE...), it is a known algorithm and L0 (fine-grained blocks) failed 0/6.
Genuine recursive self-improvement: NOT demonstrated (loop not closed; no improver-of-improver; no compounding).
**Built (sandbox-tested, not yet run on the VPS):** `ind_eval/harvest.py` records the regression sub-problems the learner itself faces (activation matrix + target, split into
training and held-out rows) from TRAINING-range runs into `harvest.pkl`; `discovery/discover_from_experience.py` searches on those problems (no hand-made generator) and prints a
ready command to test the best program through `ind_eval.py --mode discovered --program "<text>"`. Sandbox: 20 envs -> 168 train / 72 test problems; on them L1 search found
`SOLVE(GRAM(M), CORR(M,t))` at 6,000 evaluations in 1 of 2 seeds (regret +0.014); inside the real learner (12 envs x 60 gens) +0.312 vs hand-written +0.301 (paired difference +0.012, n.s.).
Note this program has no ridge term - on rank-deficient M the solve fails and the step is wasted; the VPS run will show whether that matters.
**NEXT:** (1) harvest on the VPS (60 envs x 100 gens); (2) `discover_from_experience.py --vocabs L0,L1 --seeds 6` ; (3) test the best program with `ind_eval.py --mode discovered --program ...`;
(4) `improver_test.py` (learned vs fixed operator rates); (5) close the loop: let Agent A's own improver adopt a discovered program through a gate and record the diff/approval chain;
(6) compounding: use the solver as a building block and search the next capability (structure search is the remaining weakness); (7) isolated source mutation only with PrivateNetwork=yes + nft guard.


## 11. UPDATE 10 Dec 2026 - replication finished; discovered program vs hand-written fit
**Replication of the top-24 overnight winners (VPS, 30 independent environments x 2 seeds x 150 generations) finished: none passes** (best cand_5000 +0.033 [-0.032, +0.099]; all Holm p = 1.0).
Read as "no large effects" (minimum detectable gain about 0.083); small effects are below this evaluator's resolution. Harvest on the VPS: 504 training / 216 held-out problems from 60
environments (columns 2-6). `discover_from_experience.py --vocabs L0,L1 --seeds 6` was started (PIDs 748208/748209) - read it with `python3 discover_from_experience.py --out exp_out --summary`.
**Unexpected, POST HOC (to be confirmed):** paired over the same 30 environments, discovered program minus hand-written analytic fit = +0.0609 [+0.0134, +0.1137]; per-world: drop +0.211 vs +0.090,
pendulum +0.316 vs +0.131, gravity/orbit/fall equal. The contrast was added to the summary after seeing the first numbers, so it is NOT confirmatory. Hypothesis: the discovered program regularises
less (ridge 1e-8 on raw columns) than the engine's fit (unit-norm columns, ridge 1e-6), which matters where an exact law is representable (drop, pendulum). Sandbox ablation (5 envs x 40 gens, new
environment set): discovered +0.428, engine fit with ridge 1e-9 +0.429 (difference -0.0004), engine fit with ridge 1e-3 +0.085 -> the result is extremely sensitive to the regulariser.
**New in `ind_eval.py`:** program names `lsq_ridge9`, `lsq_ridge3` (engine fit with ridge 1e-9 / 1e-3) as ablations; `--env-base` (a NEW set of environments for confirmation); `--only` (restrict programs);
summary prints discovered minus each engine-fit variant. **Confirmation run (pre-specified rule: confirmed iff the paired CI lower bound > 0 on the new environments):**
`cd ~/Scratch-rsi/ind_eval && nohup nice -n 10 python3 ind_eval.py --mode discovered --from-results ../discovery/discovery_out/results.jsonl --env-base 95000 --envs 40 --seeds 2 --procs 3 --out ind_conf --only baseline,lsq_engine,lsq_ridge9,lsq_ridge3,lsq_discovered > conf.txt 2>&1 &`
Interpretation if confirmed: the search tuned a regulariser better than my hand-set default (a narrow, real result: discovery of a better fit procedure than the human-designed one) - but it is mostly a constant, so do not
describe it as a new algorithm.


## 12. UPDATE 10 Dec 2026 (night) - confirmation did NOT confirm; metric bug found in experience-grounded discovery
**Confirmation on 40 NEW environments x 2 seeds x 150 generations (VPS, independent evaluator, rule fixed in advance: paired CI lower bound > 0):** discovered program +0.3097 [+0.226, +0.400];
hand-written fit +0.2863 [+0.205, +0.377]; engine fit with ridge 1e-9 +0.3204; engine fit with ridge 1e-3 -0.0304 (no gain). Discovered minus hand-written +0.0233 [-0.0015, +0.0536] -> NOT confirmed
(the earlier +0.061 was a post-hoc regression to the mean); discovered minus ridge-1e-9 -0.0108 [-0.051, +0.021] -> same. Conclusion: the discovered program is equivalent to the engine's fit with a small ridge; the
gain over the baseline learner (about +0.3, held-out, independent evaluator, two environment sets) is real; the improvement over the hand-written fit is not established. The fit is extremely sensitive to the
regulariser (1e-3 destroys the gain). **Bug:** `discover_from_experience.py` first VPS run reported regrets of -1192 and -2470 and "6/6 reached" for both vocabularies: ~1% of harvested problems are degenerate
(OLS itself fails, held-out error clipped at 1.0), the old regret divided by (1 - err_ols + 1e-9) ~ 1e-9 and those problems dominated; the printed "best" programs (`COLNORM(M)*c`, a DIAG expression) are poor (sandbox re-score: shortfall
0.76, fail on 42% of problems where OLS works). DO NOT test them. Fixed: `array_gp.Bench.regret` is now a bounded per-problem shortfall (denominator floor 0.05, clipped to [0,1]); new `discovery/reeval_experience.py` re-scores every stored program on
the held-out harvested problems (non-degenerate shortfall, typical, failure rate) and prints the L0 vs L1 comparison with a Fisher test. Earlier synthetic-benchmark results used the old formula where OLS error was ~0.01 (no failures), so they stand
(L1 3/4 vs L0 0/6, p = 0.033; the stored programs name `SOLVE`/`GRAM`/`CORR` for the solved runs).
**NEXT:** run `reeval_experience.py` on the VPS results (no new search needed); if L1 programs are real solvers the L0-vs-L1 result is replicated on the agent's own experience; then close the loop (gate + approval trail),
improver-level test (`improver_test.py`, not yet run), compounding search for the next capability.


## 13. UPDATE 11 Dec 2026 - experience-grounded program verified; where the remaining weakness is
**VPS (independent evaluator, original 30 environments x 2 seeds x 150 generations):** program discovered from the learner's OWN harvested problems
(`m1 = ADDI(M,c0); v1 = CORR(m1,t); m2 = GRAM(m1); v2 = SOLVE(m2,v1)`, consts 0.00042/0.057/2.7e-08; chosen on held-out harvested problems, not on these environments)
= `lsq_discovered_exp` **+0.3200 [+0.221, +0.426]**, engine score agrees; minus hand-written fit +0.0203 [-0.0075, +0.0527]; minus the first discovered program -0.0405 [-0.0906, +0.0051] (all n.s.).
Chain verified end to end: harvest own problems -> search (no hand-made generator) -> independent evaluation. Still: vocabulary L1 is human-chosen, integration is by harness, the result equals the hand-written fit.
Re-scoring of the 12 experience-grounded programs (robust metric): L1 4/6 real solvers vs L0 0/6 (p = 0.061); synthetic run 3/4 vs 0/6 (p = 0.033); pooled informal 7/10 vs 0/12 (p ~ 0.0007). Two of the L1
solvers use `ADDI(M, c)` (constant added to the data matrix before solving) and never failed on a singular problem; the two plain normal-equation solvers failed on 0.5% of problems.
`improver_test.py` (learned vs fixed operator rates, 16 paired seeds, budget 120k, 2 procs) was launched on the VPS (PID 1217298); read with `python3 improver_test.py --out improver_out --summary` (about 1.5 h).
**Headroom beyond least squares (sandbox, 540 harvested problems, engine-style relative absolute error):** an L1-style robust fit (IRLS) lowers held-out fit error by 4.1% and wins on 64% of problems; larger ridge is far
worse (+69% at 1e-4, +830% at 1e-2). With the engine's score T = 1/(1+20*err) and err ~ 0.05 that is worth only about +0.01 in T (my arithmetic, not measured) - far below this evaluator's resolution (~0.08). Weights are no longer the bottleneck.
**Where the shortfall is (sandbox, 4 environments per world, 150 generations, absolute T, independent evaluator):** with the analytic fit: fall 0.98, gravity 0.985, orbit 0.96, **drop 0.52, pendulum 0.57**
(baseline without the fit: 0.29-0.99). Drop and pendulum need nonlinear structure (exponential saturation; elliptic-integral angle dependence), not better weights. Tool: `ind_eval/weakness_report.py --out ind_out` prints this table from VPS data.
**NEXT:** (1) run `weakness_report.py` on `ind_out` (30+ environments) to confirm the ranking; (2) level-2 compounding experiment: search over feature-construction programs (column operations on raw inputs) that use the discovered solver as a
building block, targeting drop/pendulum, with the solver-as-block vs no-solver-block comparison as the compounding measurement - vocabulary will be disclosed as human-chosen; (3) close the loop with an adoption gate + hash-chained approval trail;
(4) improver-level result from `improver_test.py`; (5) isolated source mutation only with PrivateNetwork=yes in addition to the nft guard.


## 14. UPDATE 11 Dec 2026 (late) - LEVEL 2: search-found structure lifts the learner in its two weak worlds (SANDBOX ONLY, needs VPS confirmation)
**Diagnosis first (measured):** on the VPS `weakness_report.py` (6 environments per world) confirms pendulum (gap 0.37) and drop (gap 0.27) as the weak worlds; fall/gravity/orbit are ~0.98.
Sandbox: 4x the search budget barely helps (drop 0.48 -> 0.51, pendulum 0.61 -> 0.69, 3 environments each) -> the shortfall is missing STRUCTURE, not search budget.
**New `discovery/feature_gp.py`:** search over programs of column operations (NEG SQ SQRT LOG EXP INV SIN COS ADD SUB MUL DIV, 3 evolvable constants, a target-view gene) on the raw inputs; the discovered ridge-normal-equations
solver is a FIXED BLOCK (FIT on RMS-normalised columns, per environment); fitness = held-out relative absolute error across training environments of one world; reported on FRESH environments. Sandbox, 12,000 evaluations (~12 s):
pendulum raw-input error 0.0857 -> **0.0079** with `f1 = LOG(x0); f2 = EXP(x1)` (log view; both seeds, noise floor ~0.008); drop 0.0651 -> **0.0109** with `f1 = DIV(x0, x2); f2 = LOG(x0)` (height/mass = the drag exponent's argument; both seeds).
**Wiring into the real learner (outside the engine, engine file untouched):** `ind_eval.py` appends the engineered columns to the learner's inputs by wrapping `World.sample` and `Evaluator.__init__`, stubs the logging-only
`estimate_constant` (it feeds raw rows to the genome), and the independent evaluator rebuilds the same columns. New mode `--mode features --features-from <feature_gp results.jsonl> --families drop,pendulum`.
**Sandbox result (150 generations, 10 independent environments drop+pendulum, 1 seed, independent evaluator):** absolute T drop 0.603 -> 0.746, pendulum 0.515 -> 0.823; `lsq_feat` minus `lsq_engine` **+0.226 [+0.107, +0.355]** (paired, 10 environments).
**Caveats (all binding):** (1) 10 environments x 1 seed in a sandbox - NOT yet verified on the VPS; (2) feature programs are per-world and were applied by world label (oracle routing); a deployable version must choose among a library of programs by held-out validation on the agent's own data;
(3) the search data came from the independent implementation with 1% noise on full-range uniform inputs, not from the engine's own proxy observations - the strict "own experience" version should harvest (X, y) from `World.sample` on training-range environments;
(4) the operation vocabulary and the solver block are human-chosen; the programs are physically sensible but small (2 features); (5) held-out environments of the SAME two worlds, not new worlds.
**NEXT:** VPS confirmation with a rule fixed in advance (confirmed iff paired CI lower bound > 0 for lsq_feat minus lsq_engine on 40 NEW environments x 2 seeds, env-base 95000, drop+pendulum):
`cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 feature_gp.py --worlds pendulum,drop --seeds 3 --budget 30000 --out level2_out` then
`cd ~/Scratch-rsi/ind_eval && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 ind_eval.py --mode features --features-from ../discovery/level2_out/results.jsonl --families drop,pendulum --env-base 95000 --envs 40 --seeds 2 --procs 3 --out ind_feat > feat.txt 2>&1 &`.
Then: feature library + selection by the agent's own held-out validation (removes oracle routing), harvest-based data source, adoption gate with hash-chained approval trail, and a no-solver-block control for the compounding claim.
Performance note: numpy on the VPS ran ~5-10x slower per call than in the sandbox (shared cores, probably multi-threaded BLAS oversubscription on tiny matrices); set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 for every job. `improver_test.py` runs at ~20+ min per run on the VPS, so 32 runs on 2 processes would take 5+ hours; restart with single-threaded BLAS (resumable).


## 15. UPDATE 11 Dec 2026 (night) - feature search reproduced on the VPS; label-free routing built (sandbox-verified)
**VPS (measured):** `feature_gp.py --worlds pendulum,drop --seeds 3 --budget 30000` (~130 s per seed single-threaded): all 6 independent searches found the same structure with identical errors - pendulum 0.0857 -> 0.0079
(`LOG(x0)`, `EXP(x1)`, log view; 3/3 seeds), drop 0.0651 -> 0.0109 (`DIV(x0,x2)`, `LOG(x0)`, log view; 3/3 seeds). Committed as b1d280f. The oracle-routing test (`--mode features`, 40 NEW environments x 2 seeds, drop+pendulum, env-base 95000, out `ind_feat`)
was launched (PID 1392385) and had not finished at the last paste. `improver_test.py` relaunch exited immediately ("Done") - most likely all 32 runs had already finished overnight (the relaunch overwrote improver.txt with a 0-runs summary):
read `python3 improver_test.py --out improver_out --summary`.
**New: label-free routing (`ind_eval.py --mode featsel`).** The learner picks a feature program from a library (programs found by `feature_gp.py`) using ONLY its own held-out validation on its own full-range observations; a program is adopted only if its
held-out error beats 'no features' by a factor of 0.8 AND by >= 0.01 absolute; 'no features' is given every view the learner has (lin/sq/log, log view with logged inputs). A program written for a different input count cannot apply.
**Two flaws found and fixed while building it (both mine):** (1) the engine's default measurement width is 0.3, so my first selection saw only the lowest 30% of each variable's range - narrow data hid exactly the structure error the features fix
(the proxy-vs-truth gap again); selection now uses width 1.0 and the full window. (2) the first 'no features' baseline lacked the log view with logged inputs, so the drop-derived program looked helpful on gravity; fixed. After the fixes routing was 20/20 correct
(4 environments per world: pendulum -> pendulum program, drop -> drop program, fall/gravity/orbit -> none; the drop program on gravity had error 0.18 vs 0.0055 and was rejected).
**Sandbox end-to-end (150 generations, 15 independent environments = 3 per world, 1 seed, independent evaluator):** routing 15/15 correct; lsq_featsel minus lsq_engine +0.0855 [+0.0172, +0.1738] over all five worlds; absolute T drop 0.474 -> 0.671,
pendulum 0.617 -> 0.847, fall/gravity/orbit unchanged (0.98); mean over worlds 0.51 (no fit) -> 0.81 (fit) -> 0.89 (fit + selected features). Not yet verified on the VPS.
**Still human-supplied (disclose in any write-up):** the array and column-operation vocabularies, the solver-as-block design, the search data source for the feature programs (independent-implementation truth with 1% noise, not harvested engine observations), the adoption thresholds (0.8 and 0.01), the integration harness, and the library size (2 programs).
**NEXT:** (1) VPS confirmation of the label-free pipeline: `ind_eval.py --mode featsel --features-from ../discovery/level2_out/results.jsonl --env-base 96000 --envs 40 --seeds 2 --procs 3 --out ind_featsel` (rule fixed in advance: confirmed iff paired CI lower bound
for lsq_featsel minus lsq_engine > 0 over all 40 environments, no world regresses by more than 0.03, routing table reported); (2) harvest the feature-search data from the engine's own full-range observations; (3) adoption gate with hash-chained approval trail (library entry hash, validation evidence, human approval);
(4) a no-solver-block control for the compounding claim; (5) a third level: let search target the remaining gap (drop/pendulum are still ~0.67/0.85, not 0.98).


## 16. UPDATE 12 Dec 2026 - oracle-routed confirmation PASSED; improver test: learned operator rates were WORSE; registry and true-objective meta-test built
**VPS, rule fixed in advance (40 NEW environments x 2 seeds, drop+pendulum, 150 generations, independent evaluator, env-base 95000, ORACLE routing by world label):** `lsq_feat` minus `lsq_engine` **+0.1204 [+0.0668, +0.1746]** -> confirmed.
Per world (mean gain): pendulum 0.374 vs 0.170 (+0.204), drop 0.217 vs 0.181 (+0.036). The drop effect is small (the 10-environment sandbox suggested +0.14: small-sample overestimate); the pendulum effect is solid. Per-world paired CIs were not printed.
**Improver test (VPS, 16 paired seeds, budget 120k, easy family, vocabulary L1, ran ~12 h with default BLAS threads):** FIXED uniform operator rates reached the solver in 6/16 runs (median 26,000 evaluations among those reached; median final regret +0.639); ADAPT (rates learned from
immediate fitness improvements) reached it in 0/16 (median final regret +0.868); FIXED better in all 6 informative pairs, sign-flip p = 0.031. ADAPT's learned success rates: delete 0.131, crossover 0.071, op 0.006, arg 0.004, const 0.012, insert 0.007.
Interpretation (mechanism not tested): the improver's own proxy (immediate success of an operator) diverged from its true objective (finding the solver) - greedy credit assignment starved `insert`/`op`/`arg` mutations that build stepping stones. This is Goodhart's law at the meta level and the
first negative improver-level result: self-modification of the improver by short-term success made discovery WORSE.
**Built (sandbox-tested only):** (1) `discovery/meta_rates.py` - outer loop that judges candidate operator-rate vectors by ACTUAL discovery cost on training seeds (10 Dirichlet candidates + uniform, 8 seeds each, budget 40k), then tests the best vs uniform on 16 FRESH paired seeds with a sign-flip test;
needs `rates=` support in `array_gp.search_aging` (added). Run: `cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 meta_rates.py --procs 3 --out meta_out > meta.txt 2>&1 &`; read: `python3 meta_rates.py --out meta_out --summary`. Estimate 1.5-2 h (my estimates have run optimistic).
(2) `ind_eval/adopt_gate.py` - capability registry: hash-chained append-only record (`gate/chain.jsonl`), PROPOSAL -> independent EVIDENCE (judged on the candidate's OWN world, rule CI lower bound > 0) -> human APPROVAL (refuses without evidence; the program cannot approve); `export` writes only approved, un-revoked candidates in the format
`ind_eval.py --mode featsel --features-from` reads; `verify` detects tampering; `revoke`. Sandbox tests: refusal without evidence, per-world evidence, approval, export, tamper detection all behaved as intended. Commands (VPS, after the `ind_feat` run exists):
`cd ~/Scratch-rsi/ind_eval && python3 adopt_gate.py propose --results ../discovery/level2_out/results.jsonl && python3 adopt_gate.py attach --world pendulum --runs ind_feat --cand lsq_feat --ref lsq_engine && python3 adopt_gate.py attach --world drop --runs ind_feat --cand lsq_feat --ref lsq_engine && python3 adopt_gate.py status`
(expect pendulum to meet the rule; drop may NOT - that would be the gate working on real data). Approval is a human act: `python3 adopt_gate.py approve --world pendulum --by "<name>" --note "<why>"`.
**Running on the VPS:** label-free routing confirmation `ind_eval.py --mode featsel ... --env-base 96000 --envs 40 --seeds 2 --out ind_featsel` (PID 1775074, launched 12 Dec); read with `python3 ind_eval.py --mode summary --out ind_featsel | grep -E "lsq_|minus|per-world|routing|^   [a-z]+ +\{"`.
**NEXT:** read ind_featsel; run meta_rates; registry on real evidence; harvest the feature-search data from the engine's own full-range observations; a third-level search for the remaining drop/pendulum gap (0.67/0.85 in the sandbox); a formal improver-level claim only if a meta-searched improver beats uniform on FRESH tasks.


## 17. UPDATE 12 Dec 2026 (afternoon) - LABEL-FREE ROUTING CONFIRMED ON THE VPS
**VPS, rule fixed in advance (40 NEW environments across all five worlds x 2 seeds, 150 generations, env-base 96000, independent evaluator):** `lsq_featsel` (the learner chooses a feature program from a 2-program library by its own held-out validation on its own
full-range observations, no world labels) minus `lsq_engine` **+0.0539 [+0.0210, +0.0943]** -> confirmed (lower bound > 0, no world regresses, routing table reported). Absolute gains over the no-fit baseline on this environment set: `lsq_featsel` +0.404 [+0.323, +0.483], `lsq_engine` +0.350 [+0.269, +0.435].
Routing (library index; -1 = no features; 16 = 8 environments x 2 seeds per world): pendulum {pendulum program: 16}, drop {drop program: 10, none: 6}, fall {none: 16}, gravity {none: 16}, orbit {none: 16} -> 0 false adoptions in 48 non-target runs, pendulum 16/16, drop 10/16 (6 missed adoptions: no harm, lost gain).
Per-world mean gain (featsel vs engine fit): pendulum +0.475 vs +0.254, drop +0.285 vs +0.236, fall/gravity/orbit identical (no features adopted -> identical runs). The overall +0.054 is the dilution of +0.22 (pendulum) and +0.05 (drop) over five worlds.
**Chain now verified on the VPS:** discovered fit procedure (+0.3 held-out) -> search-found structure for the two weak worlds (+0.12 on drop+pendulum with label routing; +0.054 over all five worlds label-free) -> the learner's own validation decides adoption.
**Caveats unchanged and binding:** same five worlds (new environments, not new worlds); library of 2 programs derived from the same worlds; the 0.8 / 0.01 adoption thresholds and the operation vocabulary are mine (do NOT tune the thresholds on these results - the 6 drop misses invite it); feature-search data came from my independent implementation, not harvested from the engine; integration is by harness. Still no closed improvement loop, no improver-level gain (learned operator rates were worse than uniform; the true-objective test `meta_rates.py` is pending).
**NEXT:** (1) `weakness_report.py --out ind_featsel` (now lists lsq_feat/lsq_featsel columns) to see what is still short; (2) registry on the real evidence (`adopt_gate.py propose/attach/status`); (3) launch `meta_rates.py`; (4) harvest the feature-search data from the engine's own full-range observations; (5) a held-out-worlds test (a world the feature search never saw) to measure how much of this generalises beyond drop/pendulum.


## 18. UPDATE 12 Dec 2026 (evening) - registry on real evidence; realisation gap; final-model selection (sandbox)
**Registry on VPS evidence (`ind_feat`, 20 environments per world, measured):** pendulum candidate `95ca11da12ab` +0.204 [+0.120, +0.288] meets the rule -> awaiting HUMAN approval (not approved by the assistant); drop candidate `431ecf94cb84` +0.037 [-0.004, +0.086]
does NOT meet the rule -> approval would be refused. The gate judged each candidate on its own world; the pooled contrast (+0.120) had hidden the weak one. Chain intact (4 entries).
**Weakness report on `ind_featsel` (VPS, 8 environments per world, absolute T for lsq_featsel):** fall 0.989, gravity 0.984, orbit 0.879 (+/-0.036: a new gap on this environment set), pendulum 0.784, drop 0.711.
**Realisation gap (sandbox, same environments, 3 per world):** the learner with the discovered features scores pendulum 0.847, drop 0.671, while a STANDALONE regression on the same features fitted to 400 of the agent's own full-range observations scores pendulum 0.949, drop 0.781 (+0.10 and +0.11):
the evolved model uses only part of what the discovered structure offers (probable cause: the learner's views transform every input column, including engineered ones; not tested).
**New: final-model selection (`ind_eval.py --mode featsel`, program `lsq_featsel_fm`).** When a feature program was adopted, the learner draws a fresh batch of its own full-range observations, fits the feature regression on 60%, scores both the regression and its evolved genome on the other 40%, and uses the regression as
its final model only if its held-out error is strictly lower (refitted on all rows). Sandbox (150 generations, 15 environments, 1 seed): program model chosen in drop 3/3, pendulum 2/3, never elsewhere; `lsq_featsel_fm` minus `lsq_featsel` **+0.0458 [+0.0090, +0.0911]**;
per-world gain over the no-fit baseline: drop +0.541 (vs 0.417), pendulum +0.650 (vs 0.544), other worlds unchanged. NOT yet verified on the VPS. Disclosure: with this rule the final model is sometimes a feature regression rather than an evolved graph (a change in what "the learner's output" is); the engine's own T column
does not see program models (use the independent evaluator's gain).
**VPS confirmation (rule fixed in advance; the fm runs have never been looked at; same environment set as the label-free test, so only the 80 `lsq_featsel_fm` runs are new):** confirmed iff `lsq_featsel_fm` minus `lsq_featsel` has a paired CI lower bound > 0 over the 40 environments and no world regresses by more than 0.03:
`cd ~/Scratch-rsi/ind_eval && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 ind_eval.py --mode featsel --features-from ../discovery/level2_out/results.jsonl --env-base 96000 --envs 40 --seeds 2 --procs 3 --out ind_featsel > featsel_fm.txt 2>&1 &`
(identical arguments to the earlier run, so finished runs are reused). Read: `python3 ind_eval.py --mode summary --out ind_featsel | grep -E "lsq_|minus|per-world|program model"`.
**Pending:** `meta_rates.py` (true-objective improver test) - not yet launched/reported; human decision on approving the pendulum capability in the registry.


## 19. UPDATE 13 Dec 2026 - final-model selection CONFIRMED on the VPS; registry fixed; what to do next
**VPS, rule fixed in advance (same 40 environments x 2 seeds, env-base 96000, all five worlds):** `lsq_featsel_fm` minus `lsq_featsel` **+0.0538 [+0.0291, +0.0805]**; per-world gain over the engine fit: drop +0.387 vs +0.236... (featsel +0.285), pendulum +0.641 (featsel +0.475), fall/gravity/orbit identical; program model chosen pendulum 14/16, drop 10/16, others 0/16.
`lsq_featsel_fm` minus `lsq_engine` +0.1078 [+0.0554, +0.1649]. Absolute gain over the no-fit baseline: +0.458 [+0.372, +0.539] (engine fit +0.350, featsel +0.404). The engine's own T column cannot see program models (it shows +0.404 for fm): use the independent evaluator.
**Registry:** the owner approved the pendulum capability but the record contains the literal placeholders `<your name>` / `<your reason>`. `adopt_gate.py` now (a) refuses placeholder names/notes, (b) lets a human re-approve after a revocation (latest decision wins, all entries stay on the chain). Fix (owner, on the VPS, after uploading the new file):
`python3 adopt_gate.py revoke --world pendulum --by "<real name>" --note "earlier approval recorded placeholder text; withdrawn to re-approve properly"` then
`python3 adopt_gate.py approve --world pendulum --by "<real name>" --note "evidence +0.204, CI 0.120 to 0.288, 20 environments; experimental library only"` (type the real name; the tool refuses angle brackets).
**meta_rates.py:** launched twice (the second launch exited immediately, probably because the first had finished); read `python3 meta_rates.py --out meta_out --summary` or `tail -25 meta.txt`.
**Commit everything:** `cd ~/Scratch-rsi && git add -A ind_eval discovery HANDOVER.md CONTINUATION.md && git commit -m "..." && git push` (includes the registry chain `ind_eval/gate/chain.jsonl`).
**NEXT (priority):** (1) read meta_rates; (2) held-out-worlds test: run the per-task feature search on `formula` tasks (random target functions, never seen by the search) to measure how much of the level-2 gain generalises - needs an independent implementation or the engine's own T (state which); (3) harvest the feature-search data from the engine's own full-range observations;
(4) investigate orbit (0.879 +/- 0.036 on the last environment set); (5) a third search level for the remaining drop gap (0.71); (6) isolated source mutation only with PrivateNetwork=yes plus the nft guard.


## 20. UPDATE 13 Dec 2026 (night) - FIRST POSITIVE IMPROVER-LEVEL RESULT (marginal); replication and transfer tests built
**Registry (VPS):** pendulum candidate `95ca11da12ab` APPROVED by the owner (experimental library only) with a proper name and reason after revoking the placeholder approval; drop candidate `431ecf94cb84` has evidence that does NOT meet the rule; chain intact, 7 entries. Everything committed (9d13c16).
**meta_rates.py result (VPS, measured):** training seeds (8 each, 11 candidates incl. uniform): best candidate 8 rates [op 0.5652, arg 0.117, const 0.104, insert 0.105, delete 0.0873, crossover 0.0216] reached the solver in 7/8 (mean cost 23,875) vs uniform 5/8 (34,750).
FRESH seeds, 16 paired: uniform reached 4/16, tuned 9/16; mean saving 19,188 evaluations; tuned cheaper in 9, dearer in 1 (6 ties); **pre-registered sign-flip permutation p = 0.045** (two-sided). Supplementary (not the pre-registered statistic): exact sign test on the 10 untied pairs p ~ 0.02.
Reading: meta-search against the TRUE objective (discovery cost) produced operator rates that beat uniform, whereas learning rates from immediate success (ADAPT) was worse (0/16 vs 6/16). The learned and the meta-searched rates point in opposite directions (ADAPT favoured delete/crossover; the tuned vector favours op/arg/const/insert).
Scope and caveats: six numbers tuned on one task family (level-1 solver discovery, easy synthetic family, vocabulary L1); borderline p; one test; the improver does not rewrite its own rules; the evidence is the first improver-level gain in the project, not yet repeatable evidence.
**Built (sandbox-tested, not run on the VPS):** (1) replication on NEW seeds without retraining: `meta_rates.py --best 8 --test-base 40000 --test-seeds 32 --out meta_rep` (read: `python3 meta_rates.py --out meta_rep --best 8 --summary`); rule: tuned beats uniform with p < 0.05 and positive mean saving on these 32 new seeds.
(2) transfer: `discovery/feature_transfer.py` uses the SAME six tuned numbers (mapped to the level-2 operator set; `view` gets their mean) in the level-2 feature search, paired with uniform over 12 seeds x {pendulum, drop}; outcome = evaluations until the best program reaches the structure on 12 fresh environments (thresholds 0.0090 / 0.0120);
rule: p < 0.05 with tuned cheaper. Expect pendulum to be mostly ties (structure appears within 500 evaluations in the sandbox); drop is the discriminating world. `feature_gp.search` now accepts `probs`, `fresh_envs`, `thr`.
**NEXT:** read both; if replication and transfer pass, this satisfies two of the five stated criteria for an improver-level claim (repeatable gain; transfer to a new task) but not compounding, closure, or a second domain - state that explicitly. If either fails, report it as a failed replication/transfer and keep the marginal result labelled preliminary.


## 21. UPDATE 13 Dec 2026 (night, later) - running jobs and a failed launch
**Running on the VPS at the last paste:** `meta_rates.py --best 8 --test-base 40000 --test-seeds 32 --out meta_rep` (PIDs 2233226-2233229) = replication of the improver-level result on 32 NEW paired seeds; read `cd ~/Scratch-rsi/discovery && python3 meta_rates.py --out meta_rep --best 8 --summary`.
**Failed launch:** `feature_transfer.py` exited immediately (`Exit 1`); the cause is in `discovery/transfer.txt` (not yet read). Most likely the VPS still has the OLD `feature_gp.py` (no `KINDS`/`probs`); `feature_transfer.py` now says so explicitly and stops. Fix: upload the new `feature_gp.py` AND `feature_transfer.py` to `discovery/`, then relaunch:
`cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 feature_transfer.py --rates-from meta_out/results.jsonl --procs 3 --seeds 12 --out transfer_out > transfer.txt 2>&1 &` (overwrites transfer.txt; if transfer_out/results.jsonl exists it resumes).
Commit hygiene: the owner commits with `git add -A discovery ind_eval HANDOVER.md CONTINUATION.md`; output logs (`*.txt`) and result folders are committed on purpose (they are the experiment record).


## 22. UPDATE 14 Dec 2026 - improver-level replication FAILED; transfer launch fixed; feature search now learns from the engine's own observations
**Replication (VPS, 32 NEW paired seeds 40000-40031, budget 40k, no retraining, rule fixed in advance: tuned beats uniform with p < 0.05 and positive saving):** uniform reached 9/32, tuned 15/32; mean saving (uniform - tuned) +13,062 evaluations; tuned cheaper in 13, dearer in 9; sign-flip p = **0.127** -> does NOT meet the rule.
Pooled informal view (post hoc; Fisher on reach counts ignores pairing): 13/48 vs 24/48 reached, mean saving ~15,100 evaluations. Honest status of the improver-level claim: the first test was marginal (p = 0.045), the replication did not reach significance, the direction was the same both times -> a modest effect may exist but is NOT established.
Do not describe Agent A as showing improver-level improvement. Meanwhile the opposite result (learned operator rates worse than uniform, 0/16 vs 6/16, p = 0.031) stands.
**Transfer test (`feature_transfer.py`):** exited twice because the VPS had the OLD `feature_gp.py` (`grep -c KINDS feature_gp.py` printed 0). `feature_transfer.py` is now self-contained: it installs the operator-probability search itself when it finds the old file. Only `feature_transfer.py` needs to be uploaded.
Relaunch: `cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 feature_transfer.py --rates-from meta_out/results.jsonl --procs 3 --seeds 12 --out transfer_out > transfer.txt 2>&1 &`; read `python3 feature_transfer.py --out transfer_out --summary`. Given the failed replication, expect a null; the test is cheap and still informative.
**New: `feature_gp.py --source engine`** - the search learns from the ENGINE's own full-range observations (`World.sample(..., "proxy", (0.5, 1.0))`, its own 1% noise) instead of my independent implementation. Sandbox, 12k evaluations, 1 seed: drop -> the same structure (`DIV(x0,x2)`, `LOG(x0)`, error 0.0109); pendulum -> a DIFFERENT program, `SIN(x1)`, `DIV(x1, f1)` (= theta / sin theta), `LOG(x0)`, error 0.0076 (vs 0.0079 for the earlier program).
Run on the VPS (3 seeds, ~13 min): `cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 feature_gp.py --worlds pendulum,drop --seeds 3 --budget 30000 --source engine --out level2_engine_out`.
Then test that library end to end (rule as before: confirmed iff paired CI lower bound > 0 for `lsq_featsel_fm` minus `lsq_engine`, no world regresses by more than 0.03): `cd ~/Scratch-rsi/ind_eval && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 ind_eval.py --mode featsel --features-from ../discovery/level2_engine_out/results.jsonl --env-base 96000 --envs 40 --seeds 2 --procs 3 --out ind_featsel_engine > featsel_engine.txt 2>&1 &`.
**NEXT:** (1) transfer result; (2) engine-sourced feature library end to end; (3) held-out-worlds generalisation (random `formula` tasks); (4) orbit gap (0.879 on one environment set); (5) the improver-level line needs a stronger design before any claim (more seeds, a task family where discovery is not so rare, or a meta-objective with more signal).


## 23. UPDATE 15 Dec 2026 - engine-sourced search reproduced on the VPS; transfer inconclusive (floor effect); generalisation test built
**VPS (measured):** `feature_gp.py --source engine` (the search learns from the engine's own full-range observations, 3 seeds x 2 worlds, 30k evaluations, ~140 s each): pendulum `LOG(x0), EXP(x1)` error 0.0078 in 3/3 seeds, drop `DIV(x0,x2), LOG(x0)` error 0.0109 in 3/3 seeds
-> functionally the same library as the one built from my independent implementation; the confirmed results of sections 17-19 carry over (the programs compute the same features). The upload problem was a stale `feature_gp.py` (resolved: `grep -c source feature_gp.py` = 6).
**Transfer test (`feature_transfer.py`, 21 of 24 pairs at the last read, still running):** drop uniform 9/9 reached, tuned 9/9, median cost 1,000 evaluations both; pendulum 12/12 vs 12/12, median 500 (the first check); paired difference +190 evaluations, tuned cheaper 11, dearer 4, tied 6, p = 0.700.
Verdict: INCONCLUSIVE - floor effect: the level-2 structure is found within ~500-1000 evaluations by either setting, so this task cannot separate the two. It says nothing for or against transfer. (It also shows the level-2 vocabulary makes the structure easy to find.)
**New: `ind_eval.py --mode selfsearch` (generalisation to tasks the search has never seen; sandbox-tested only).** Environments are RANDOM formula tasks (engine `formula` world: 1-3 variables, depth 2-5, a new formula per environment; ids `formula-<env-base>-<k>`). No library, no world labels: for each task the agent runs the feature search on 600 of its own
full-range observations, adopts the program only if it beats 'no features' by the pre-declared margin on a fresh batch (0.8 and 0.01 absolute), and picks its final model (evolved genome vs feature regression) by held-out validation (program `lsq_selfsearch_fm`; `--search-budget`, default 6000 evaluations).
Scoring uses fresh full-range samples from the engine's noiseless formula truth with MY predictor - only partly independent (there is no independent implementation of random formulas); say so in any write-up. Also disclose: the formula grammar and the feature vocabulary share operations (log, exp, sqrt, square, sin ...), so this tests generalisation across tasks, not across vocabularies.
Sandbox (100 generations, 8 formula environments, 1 seed, search budget 3000): mean T baseline 0.364, engine fit 0.541, self-search 0.778; `lsq_selfsearch_fm` minus `lsq_engine` +0.2366 [+0.0279, +0.4549]; features adopted in 6/8, program model as final model in 4/8. NOT yet verified on the VPS.
VPS confirmation (rule fixed in advance; FRESH environments, base 62000, not the sandbox's 61000): confirmed iff the paired CI lower bound for `lsq_selfsearch_fm` minus `lsq_engine` > 0 over 40 environments x 2 seeds; adoption rate reported:
`cd ~/Scratch-rsi/ind_eval && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 ind_eval.py --mode selfsearch --env-base 62000 --envs 40 --seeds 2 --gens 150 --search-budget 6000 --procs 3 --out ind_selfsearch > selfsearch.txt 2>&1 &`
Read: `python3 ind_eval.py --mode summary --out ind_selfsearch | grep -E "lsq_|minus|per-world"`.


## 24. UPDATE 15 Dec 2026 (afternoon) - transfer final; per-task safety view; program-only variant
**Transfer test final (VPS, 24 pairs):** drop uniform 12/12 reached, median 1,250 evaluations; tuned 12/12, median 1,000; pendulum 12/12 both at 500; mean difference +292 evaluations, tuned cheaper 13, dearer 4, tied 7, p = 0.545 -> no detectable transfer, on a task too easy to separate the settings (floor effect). The improver-level line is closed as NOT ESTABLISHED
(first positive p = 0.045; replication p = 0.127; learned rates worse; transfer inconclusive).
**Self-search confirmation (VPS, 240 runs = 40 formula tasks x 2 seeds x 3 programs, env-base 62000, started 15 Dec ~13:30):** was running at the last paste (20/240 runs at 48 s). Rule fixed in advance: `lsq_selfsearch_fm` minus `lsq_engine` paired CI lower bound > 0. Read with
`python3 ind_eval.py --mode summary --out ind_selfsearch | grep -E "lsq_|minus|per-world"` and the per-task view `python3 selfsearch_report.py --out ind_selfsearch` (wins / ties / regressions at +-0.05, adoption rates, worst regressions).
**Sandbox finding on the 8 development tasks (env-base 61000):** self-search helped 5, tied 2, and HURT one (formula-61000-5: 0.845 -> 0.583). `selfsearch_report.py` showed the cause: features were adopted (adopted = 1.0) but the final model was NOT the feature regression (0.0) - the harm came from appending the engineered columns as extra INPUTS to the evolved learner (its own search got harder), not from the final-model choice.
4x search budget barely changed the picture (mean 0.778 -> 0.806; task 5: 0.583 -> 0.795; task 7 unsolved at either budget).
**New variant `lsq_selfsearch_po` (program-only; added to `--mode selfsearch`):** the learner runs EXACTLY as the analytic-fit learner (no extra inputs); the agent's own feature regression competes only as a candidate FINAL model and replaces the evolved genome only if its held-out error is below 0.9 x the genome's (on a fresh batch of the agent's own observations). Sandbox, same 8 tasks:
mean T engine fit 0.541, selfsearch_fm 0.778, selfsearch_po 0.809; regressions 0 of 8 (task 5 stays at 0.84); regression used as final model 62%. CAVEAT: this variant was designed AFTER seeing the sandbox regression, so the sandbox numbers are optimistic; it is evaluated confirmatorily only on the fresh VPS tasks below.
**Rule for `po`, declared before any VPS po result exists:** (1) `lsq_selfsearch_po` minus `lsq_engine` paired CI lower bound > 0 over the 40 tasks; (2) regressions (< -0.05) in at most 4 of 40 tasks; the fm regression count is reported alongside for comparison. Run (after the current job finishes; resumable, only the 80 new po runs are computed, ~15-25 min):
`cd ~/Scratch-rsi/ind_eval && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 ind_eval.py --mode selfsearch --env-base 62000 --envs 40 --seeds 2 --gens 150 --search-budget 6000 --procs 3 --out ind_selfsearch > selfsearch_po.txt 2>&1 &`
Read: `python3 selfsearch_report.py --out ind_selfsearch --cand lsq_selfsearch_po` and the summary grep above.


## 25. UPDATE 17 Dec 2026 - generalisation to unseen random formulas CONFIRMED on the VPS (fm variant)
**VPS, rule fixed in advance (40 FRESH random formula tasks x 2 learner seeds x 150 generations, env-base 62000, search budget 6000, 240 runs, finished):** `lsq_selfsearch_fm` minus `lsq_engine` **+0.2759 [+0.1828, +0.3722]** (paired over 40 environments) -> confirmed. Per-world mean gain over the no-fit baseline for `lsq_selfsearch_fm`: +0.522 (so the analytic fit alone is about +0.25).
No library and no world labels: the agent searches for its own feature program on 600 of its own observations per task, adopts it only if it validates better, and picks its final model by held-out validation. Scoring: engine's noiseless formula truth on fresh samples with my predictor (only partly independent); the formula grammar and the feature vocabulary share operations.
NOT yet seen on the VPS: the per-task view (wins / ties / regressions) and the program-only variant `lsq_selfsearch_po` (rule declared in section 24: CI lower bound > 0 and at most 4 of 40 tasks worse by more than 0.05). Commands are in section 24.


## 26. UPDATE 17 Dec 2026 - per-task view of the confirmed generalisation result; program-only run started; one-page summary
**VPS per-task view (`selfsearch_report.py --out ind_selfsearch`, 40 fresh random formula tasks, `lsq_selfsearch_fm` vs `lsq_engine`, seeds averaged, threshold 0.05):** 23 wins, 17 ties, **0 regressions**; mean score 0.597 -> 0.873 (change +0.276, median +0.215); features adopted in 64% of task-runs, regression used as final model in 51%; largest gains
formula-62000-16 0.032 -> 0.970, -2 0.042 -> 0.922, -26 0.085 -> 0.960, -0 0.154 -> 0.985, -31 0.254 -> 0.975; 3 of 40 tasks still below 0.5. The sandbox regression (task 5 of the 61000 set) did not recur; 0/40 bounds the regression rate only to about 7.5% (rule of three), so state "none observed", not "safe".
**Program-only variant (`lsq_selfsearch_po`) started on the VPS** (PID 3437816, `selfsearch_po.txt`; 80 new runs, ~15-25 min); rule declared before any po result: CI lower bound > 0 for po minus engine fit AND at most 4/40 tasks worse by > 0.05. Read: `python3 selfsearch_report.py --out ind_selfsearch --cand lsq_selfsearch_po` and
`python3 ind_eval.py --mode summary --out ind_selfsearch | grep -E "lsq_selfsearch|minus"`.
**New `RESULTS_SUMMARY.md`:** one page, every verified claim with its number, evidence and caveat; what is not established; negative results; how to reproduce. Keep it in sync with this file.


## 27. UPDATE 18 Dec 2026 - program-only variant CONFIRMED; the vocabulary-overlap caveat; held-out-operations test built
**VPS, rule declared before any po result (same 40 fresh formula tasks x 2 seeds):** `lsq_selfsearch_po` minus `lsq_engine` **+0.2738 [+0.1808, +0.3700]** (passes part 1); per-task: 23 wins, 17 ties, **0 regressions** (passes part 2, limit 4/40); mean score 0.597 -> 0.871; regression used as final model in 56% of task-runs; features found in 64%.
`lsq_selfsearch_fm` was +0.2759 [+0.1828, +0.3722] (difference about 0.002, not detectable). Preferred variant: program-only (learner unchanged, cheaper, no input-augmentation harm channel). Per-world gain over the no-fit baseline: po +0.520, fm +0.522.
**Save problem:** the owner's `git add ... RESULTS_SUMMARY.md` aborted because RESULTS_SUMMARY.md was not in /root/Scratch-rsi, so NOTHING from that session was committed (including `ind_selfsearch` po runs); a stray `ind_eval.py` sits in the repo ROOT (a mis-placed upload; the real one is `ind_eval/ind_eval.py`). Use the robust save block in the chat.
**Caveat strengthened (my own finding):** the engine's formula grammar (`F_UN`: sq, sqrt, log, sin, inv; `F_BIN`: add, sub, mul, div) is almost the same operation set as the feature-search vocabulary (NEG SQ SQRT LOG EXP INV SIN COS ADD SUB MUL DIV). Section 25/26 success is therefore partly a vocabulary match.
**New test (`ind_eval.py`, env var `IND_EVAL_HELDOUT_OPS=1`, sandbox-tested only):** the engine's op lists and tree interpreter are swapped from outside so random tasks are built from operations OUTSIDE the vocabulary: unary tanh, abs, cube, arctan, Gaussian bump exp(-a^2), sigmoid; binary max, min, hypot, add, mul. Sandbox (8 tasks, 100 generations): `lsq_selfsearch_po` minus `lsq_engine` +0.196 [+0.044, +0.373], 4 wins, 4 ties, 0 regressions, features adopted 50% -> a substantial part of the gain survives.
VPS confirmation, rule fixed in advance (FRESH tasks, base 64000): (1) paired CI lower bound > 0 for po minus engine over 40 tasks x 2 seeds; (2) at most 4/40 tasks worse by > 0.05; descriptive: fraction of the in-vocabulary gain (+0.274) retained:
`cd ~/Scratch-rsi/ind_eval && IND_EVAL_HELDOUT_OPS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 ind_eval.py --mode selfsearch --env-base 64000 --envs 40 --seeds 2 --gens 150 --search-budget 6000 --procs 3 --only baseline,lsq_engine,lsq_selfsearch_po --out ind_heldout_ops > heldout_ops.txt 2>&1 &`
Read: `python3 selfsearch_report.py --out ind_heldout_ops --cand lsq_selfsearch_po` and `python3 ind_eval.py --mode summary --out ind_heldout_ops | grep -E "lsq_|minus"`.


## 28. UPDATE 18 Dec 2026 (evening) - held-out-operations test CONFIRMED on the VPS
**VPS, rule fixed in advance (40 FRESH tasks, env-base 64000, built from operations outside the feature vocabulary, 2 seeds, 150 generations, search budget 6000, `IND_EVAL_HELDOUT_OPS=1`):** `lsq_selfsearch_po` minus `lsq_engine` **+0.2390 [+0.1684, +0.3120]**; per-task 27 wins, 13 ties, **0 regressions** (limit 4); mean score 0.643 -> 0.882 (median change +0.164); features adopted in 70% of task-runs, regression as final model in 60%; 1/40 tasks below 0.5. Gain over the no-fit baseline: po +0.479, analytic fit +0.240.
Retained fraction of the in-vocabulary gain: 0.239 / 0.274 = ~87% (descriptive only: different task sets, not a paired comparison). Both rule parts passed. Caveat: several held-out operations are composable from the vocabulary (abs = SQRT(SQ(a)); sigmoid/Gaussian via EXP/INV), so this shows robustness to operation names, not to inexpressibility.
**Repo state at last paste:** uncommitted: modified `ind_eval/ind_eval.py` (the HELDOUT_OPS version), `RESULTS_SUMMARY.md` (now present in the repo root), `ind_eval/heldout_ops.txt`, `ind_eval/ind_heldout_ops/`; a stray untracked `ind_eval.py` in the repo ROOT (the real one is `ind_eval/ind_eval.py`; the run proved the real one is current) - move it to /root/backups. `CONTINUATION.md` did not show as modified, so the VPS copy may be older than this file: upload the newest.
**NEXT (proposal, not yet built): library learning - the compounding test.** Extract frequently used sub-programs from the programs the agent adopted on many tasks (e.g. DIV(x_i, x_j), LOG(x_i), EXP(x_i)), add them as single primitives for later searches, and measure on NEW tasks whether the search needs fewer evaluations / succeeds more often at a SMALL budget than the same search without the library (paired, pre-registered). This is the first test of whether discovery makes later discovery easier.


## 29. UPDATE 19 Dec 2026 - push failure, "can Agent A be an RSI agent?", compounding test built
**Push failure:** commit 4812828 (held-out-operations results, RESULTS_SUMMARY.md, ind_heldout_ops) is LOCAL ONLY: `git push` returned 403 "Permission to chnetinc77/Scratch-rsi.git denied to iconrealestate77" (the saved login is the other GitHub account). Fix: `git remote set-url origin https://chnetinc77@github.com/chnetinc77/Scratch-rsi.git && git push`, then paste the chnetinc77 personal access token when asked for a password (never into chat).
**Merge bug (mine):** two copies of `discovery/feature_gp.py` diverged (one with operator-probability support `KINDS/probs/fresh_envs`, one with `--source engine`); publishing the second silently dropped the first, which is why the VPS copy kept lacking `KINDS`. The published file now has BOTH plus the macro registry (`register_macros`, `ARITY`, `MACROS`).
**What would make Agent A an RSI agent (operational criteria; not yet met):** (1) it modifies its OWN improvement machinery (here: the search vocabulary / operators / budget policy), not just models; (2) each modification is validated by the independent evaluator under a pre-registered rule; (3) accepted modifications make FUTURE improvement cheaper or more likely (measured on fresh tasks at a small fixed budget), (4) over >= 3 rounds with growth and beating a control that adds the same amount of change without learning; (5) the cycle runs without a human writing the inner-loop code, with the registry and human approval gating anything beyond the experimental sandbox.
Status: (2) yes for capability gains; (1)/(3)/(4) not shown (operator-rate meta-search marginal and unreplicated; learned rates worse); (5) the cycle is scripted but a human wrote each integration. Tested ingredient for (1)/(3): library learning.
**`discovery/library_learning.py` (built; toy-scale sandbox run only):** rounds of (solve training tasks with the current vocabulary -> extract recurring 2-3 operation sub-programs, abstracted over inputs, from the programs found -> add the best K=3 as single search operations -> measure on FRESH tasks at a small budget: solve rate and evaluations to solve) with a CONTROL arm adding the same number of RANDOM sub-programs.
Task pool: random formula tasks that need structure (best no-feature error > 0.05); success = error <= 0.03 on a fresh sample; `IND_EVAL_HELDOUT_OPS=1` switches to out-of-vocabulary operations. Toy result (8 training tasks, 8 test tasks, budget 800): the LEARNED arm found NO sub-program recurring in >= 2 solved tasks (random formulas share little structure) and stayed at 50% solved; the RANDOM control (bigger vocabulary of random macros) rose to 75%.
Expected full-scale reading: if random macros help as much as learned ones, vocabulary richness (not learning) explains any gain - that would be a NEGATIVE result for "discovery compounds" on unstructured tasks. A fair compounding test needs a task family with shared motifs (not built yet).
Run (VPS, ~30-45 min): `cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 library_learning.py --procs 3 --out library_out > library.txt 2>&1 &`; read `tail -25 library.txt`. Rule fixed in advance: compounding is supported only if round-3 learned beats round 0 (paired p < 0.05, positive saving) AND beats the random control at round 3 (paired p < 0.05).


## 30. UPDATE 20 Dec 2026 - compounding test result on random formulas (null); positive control built
**Push OK:** `4812828..14d360f` (everything through the compounding test is on GitHub).
**VPS `library_learning.py` (40 training / 40 fresh tasks that need structure, 2 seeds, train budget 6000, test budget 1500, success = fresh-sample error <= 0.03, 3 rounds, K = 3 macros per round):** round 0 solved 69% (mean cost 1155); LEARNED arm added only `SIN(SQRT(A))` and `SQRT(SIN(A))` (each in 2 solved tasks), nothing recurred afterwards -> 72% solved, mean cost 1055 in rounds 1-3;
RANDOM control with 3 / 6 / 9 random macros: 72% / 71% / 75%, mean cost 1065 / 1091 / 1014. Paired: learned vs round 0 saving +100 evaluations (cheaper 15, dearer 7, tied 58) p = 0.090; learned vs random control p = 0.85 / 0.60 / 0.29. **Pre-registered rule not met -> compounding NOT supported on random formulas** (they share almost no structure). Training tasks solved 28/40 at every round.
**Positive control (`library_learning.py --tasks motif`, built, sandbox-tested only):** tasks y = c1 * motif_i(x_p, x_q) + c2 * motif_j(x_r, x_s) from a HIDDEN pool of six reusable 2-3 operation motifs (a/b^2, exp(-a/b), sqrt(ab), sin(a)/b, (a+b)^2, 1/a^2), random input assignments, coefficients and 1% noise; independent of the engine. Purpose: show the TEST can detect compounding when regularities exist (a null is only informative if it can).
Sandbox (16 training / 16 test tasks, 1 seed, budgets 3000 / 800): learned arm recovered `SQ(ADD(A, B))` (= the (a+b)^2 motif) and `MUL(A, SQRT(B))` from its own solved tasks; solve rate 38% -> 56%, mean cost 1156 -> 944 (vs round 0 p = 0.125, small n); the RANDOM control got WORSE (19% solved at round 2) and learned beat it at round 2 by +438 evaluations (cheaper 8, dearer 0, p = 0.006).
**VPS run (rule unchanged: round-3 learned beats round 0 AND the random control, p < 0.05 each):** `cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 library_learning.py --tasks motif --procs 3 --out library_motif_out > library_motif.txt 2>&1 &` (~25-45 min); read `tail -25 library_motif.txt`.
Reading: if the control passes -> compounding via learned macros exists when tasks share reusable structure (conditional compounding: a mechanism result built on a constructed family, not evidence about natural tasks) and the random-formula null is a real null; if it fails -> the test lacks power and the random-formula null is uninformative.


## 31. UPDATE 27 Dec 2026 - positive control for the compounding test: VPS result, a flaw in my control, clean control built; paper readiness
**VPS `library_learning.py --tasks motif` (hidden pool of six reusable motifs; 40 training + 40 fresh test tasks needing structure, 2 seeds, train budget 6000, test budget 1500, 3 rounds, K = 3):**
LEARNED arm: solved 56% (round 0, mean cost 1699) -> 60% -> 62% -> 70% (round 3, mean cost 1296); vs round 0 mean saving +200 / +284 / +402 evaluations, p = 0.033 / 0.001 / < 0.001 (round 3: cheaper in 39, dearer in 11, tied 30). Macros recovered from its OWN solved tasks: `SQ(ADD(A,B))` (the (a+b)^2 motif; 5 tasks), `SQ(INV(A))` (1/a^2; 2), `INV(DIV(A,B))` (2), then `SQRT(MUL(A,B))` (sqrt(ab); 4 tasks), then `L3(A, SIN(B))` (2).
RANDOM arm (random picks from the agent's own solved programs): 55% / 62% / 68%; it also acquired `SQ(ADD(A,B))` by chance in round 2. Learned vs this control: p = 0.088 / 0.508 / 0.979 (round 3 saving -4 evaluations).
**Pre-registered rule (round 3 learned beats round 0 AND the control, each p < 0.05): part 1 passes, part 2 fails -> not met as written.**
**Flaw (mine):** that control samples from the agent's own solutions, which are full of real motifs, so it is itself partly "learned"; it cannot separate "learning" from "vocabulary growth". What the run DOES show: reusing sub-programs recovered from its own earlier solutions makes later search cheaper on tasks that share structure (solve rate 56% -> 70%, p < 0.001 vs no library). What it does NOT show: that frequency-ranked selection beats random reuse, or anything about natural tasks (the task family is constructed, and the random-formula family shows no effect).
**Clean control built (`--control trees`, sandbox-tested only):** random 2-3 operation sub-programs generated from scratch over the current vocabulary, NOT taken from solutions. Sandbox (16/16 tasks, budget 800): learned 38% -> 56%; clean control 31% at rounds 1 and 2 (worse than no library); learned vs clean control round 1 +281 evaluations, p = 0.052 (n small).
Run (VPS, ~40 min; same rule, now with the clean control): `cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 library_learning.py --tasks motif --control trees --procs 3 --out library_motif_trees_out > library_motif_trees.txt 2>&1 &`; read `tail -25 library_motif_trees.txt`.
**Repo state at last paste:** HEAD 14d360f equals origin/main; uncommitted: CONTINUATION.md, discovery/library_learning.py (positive-control version), discovery/library_motif.txt, discovery/library_motif_out/.
**Paper readiness (assistant's assessment):** a measurement-and-negative-results paper is writable now (independent evaluation of self-modification claims; capability discovery and adoption with held-out generalisation; auditing/divergence results; negative improver-level results; conditional compounding). A paper claiming recursive self-improvement is NOT supportable. Gaps a reviewer will raise: no comparison with standard baselines (polynomial features + ridge, off-the-shelf symbolic regression); the capabilities are rediscoveries with human-chosen building blocks; single-author constructed worlds; formula scoring only partly independent; compounding shown only on a constructed family; per-loop variance for improver-level claims.


## 32. UPDATE 29 Dec 2026 - paper framing decided; RL-of-the-improver comparison built
**Paper (owner decisions):** working title option 2: *Recursive Self-Improvement Claims Under Independent Audit: Evidence from a From-Scratch Learner*. Agreed outline (not drafted): 1 Introduction (claims judged by the improver's own numbers; four contributions; explicit "what we do not claim"); 2 System and threat model (P vs T, divergence, auditors, protected engine hash, no LLM);
3 Evaluation protocol (independent second implementation, genome capture, controls, rules fixed in advance, Holm, per-candidate gate, hash-chained registry with human approval); 4 Measurement pitfalls we hit; 5 Capability discovery and adoption (+ held-out generalisation, per-task views, caveats); 6 Improver-level results (negative; compounding conditional; RL comparison); 7 Related work (verified citations only); 8 Limitations.
Still needed before drafting prose: baseline comparison against standard regression (polynomial features + ridge, an off-the-shelf symbolic-regression tool) on the same 40+40 tasks; the clean-control compounding run (`--control trees`); verified references; figures (divergence over time exists).
**Is the learner reinforcement learning? No** - neuroevolution plus an analytic fit; do not call it RL in the paper. RL is a hypothesis for the IMPROVER (which modification to try).
**`discovery/rl_improver.py` (built; toy-scale sandbox run only, 18 s):** equal-training-budget comparison of improvers for the feature search's operator choice on the hidden-motif task family (engine-free): `uniform`, online `bandit` (immediate-success credit assignment), `metasearch` (best of 16 random operator-rate vectors, chosen on training episodes), `rl_cf` (REINFORCE, context-free softmax over the 7 operators) and `rl_ctx` (REINFORCE, logits linear in progress, relative best fitness, stagnation).
Reward per episode = 0 if unsolved else 1 - 0.5 * found_at / budget (fresh-sample error <= 0.03, budget 1500). REINFORCE with a batch-mean baseline and a normalised step (0.35 per iteration); every operator keeps >= 2% probability. Training episodes per trained improver = iters x batch = 384; metasearch uses the same number. Each trained improver is trained 3 times from scratch (training variance); the unit of analysis is the TASK (costs averaged over repeats and seeds).
**Rule fixed in advance:** RL "works" iff `rl_cf` or `rl_ctx` beats BOTH `uniform` and `metasearch`, each with a paired sign-flip p < 0.05 and positive saving, over the 40 fresh tasks. Anything else = no evidence RL helps beyond tuning. Checkpointed in `rl_out/state.json` (resumable).
Run (VPS; my estimate ~45-90 min): `cd ~/Scratch-rsi/discovery && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 10 python3 rl_improver.py --procs 3 --out rl_out > rl.txt 2>&1 &`; read `tail -30 rl.txt`.
Disclosure: operator selection in one search procedure on a constructed task family = a mechanism test, not evidence about general RSI; results here do not bear on RL for other improver decisions (budget allocation, library growth).


## 33. UPDATE 31 Dec 2026 - RL-of-the-improver comparison: NEGATIVE (VPS, rule fixed in advance)
**Setup (as in section 32):** hidden-motif tasks, 40 training / 40 fresh, 2 seeds, budget 1500, success = fresh-sample error <= 0.03; 384 training episodes per trained improver (16 iterations x 24); 3 independent trainings of each trained improver; analysis unit = task, costs averaged over repeats and seeds.
**Held-out results:** uniform 56.2% solved / cost 1680 / reward 0.440; bandit 51.2% / 1789 / 0.404; metasearch (3 repeats) 61.3 / 57.5 / 47.5% solved, costs 1551 / 1635 / 1891; rl_cf (3 repeats) 43.8 / 51.2 / 51.2%, costs 1956 / 1789 / 1762; rl_ctx (3 repeats) 36.2 / 12.5 / 56.2%, costs 2214 / 2720 / 1631.
**Paired over tasks:** rl_cf vs uniform saving -156 (better 10, worse 19) p = 0.022; rl_ctx vs uniform -508 (better 3, worse 25) p < 0.001; metasearch vs uniform -13 (14 / 13) p = 0.861; bandit vs uniform -109 (15 / 13) p = 0.285; rl_cf vs metasearch -143 p = 0.021; rl_ctx vs metasearch -496 (0 better, 27 worse) p < 0.001. Training variance (each trained improver alone vs uniform, mean saving): rl_cf -276 / -109 / -82; rl_ctx -534 / -1040 / +49.
**Verdict:** RULE NOT MET (RL must beat uniform AND metasearch, p < 0.05 each); RL was significantly WORSE than uniform. Together with the earlier improver-level results: immediate-success credit assignment worse (0/16 vs 6/16, p = 0.031), meta-searched rates marginal then unreplicated (p = 0.045, 0.127), transfer inconclusive, compounding conditional on shared structure -> no improver-level improvement established by any method tried.
**Interpretation (hypotheses, not tests):** (1) no headroom in operator choice: a fixed-rate search over 16 random vectors found nothing better than uniform on average, so there is nothing to learn and noisy gradient steps only move the policy off a near-optimal default; (2) 384 sparse, noisy episodes is a small sample for policy gradients; (3) the state-aware policy is unstable (a collapsed run).
Not concluded: that RL cannot help with more episodes, or on other improver decisions (budget allocation, library growth).
**Possible next test (not built):** a HEADROOM PROBE - evaluate many fixed operator-rate vectors (e.g. 40 candidates x 40 training episodes), then test the best few on fresh tasks; if the best fixed vector improves < ~3 points of solve rate, no learning improver can gain on this decision and RL for it is moot. A decision WITH measured headroom exists: adding learned macros to the vocabulary (solve rate 56% -> 70%, section 31), so RL over library growth is the better candidate if RL is pursued.
**Paper:** this goes in Section 6 as a clean negative. Still needed before drafting prose: baseline comparison against standard regression; clean-control compounding run (`--control trees`); verified references.
**Save:** uncommitted at last paste: `discovery/rl.txt`, `discovery/rl_out/`, `rl_improver.py`, library results, notes.
