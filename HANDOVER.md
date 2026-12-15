# Scratch RSI (Agent A) — Technical Handover

> **WHO MAINTAINS THIS (updated 13 Dec 2026).** The owner states that ChatGPT is no longer involved: **Claude is the only builder.** These two files (HANDOVER.md, CONTINUATION.md) are continuity notes so that a fresh Claude session
> (sessions expire and do not remember earlier conversations) - or a human - can resume without redoing work. Where they mention ChatGPT, it is only as the author of earlier artefacts that remain in the repo as history: `agent_a_evo12/agent_a_evo12.py`,
> `rsi_physics10.py`-`rsi_physics12.py`, `rsi_probe_arms3.py`-`rsi_probe_arms5.py` and the 4,847-candidate overnight pilot. Claude has read `rsi_physics12.py` and `agent_a_evo12.py` but NOT `rsi_physics10/11` or `rsi_probe_arms3-5`.
> **How to resume in a new Claude chat:** upload HANDOVER.md and CONTINUATION.md (and, if code is needed, the newest files from the repo) and say: "Continue Scratch RSI from CONTINUATION.md; start with section 0 and the newest numbered section." Then paste the output of
> `cd ~/Scratch-rsi && git log --oneline -10 && git status --short` so the new session can reconcile with the repo. The repo on GitHub (`chnetinc77/Scratch-rsi`) is the source of truth; commit after every finished experiment.


Written 24 Nov 2026 by the AI assistant that built the code. Repo: `github.com/chnetinc77/Scratch-rsi`.
Server: Contabo VPS (4 cores, 7.8 GiB RAM, no swap, 96 GB disk), working folder `~/Scratch-rsi`, Python venv `.venv`
(numpy only; matplotlib for plots). The owner works from an iPhone over Termius/SFTP, so everything is designed to be
launched with one `nohup` command and checked with read-only commands.
Read `CONTINUATION.md` first for exact status and next steps. This file is the "why and how".

Honesty convention used throughout: **measured** = a number you can reproduce from the logs; **estimate** = my reasoning;
**hypothesis** = untested. Several early beliefs of mine were wrong (listed in section 6); do not rely on any claim that is
not marked measured.

---------------------------------------------------------------------------------------------------------------------

## 1. What the project is for (research hypothesis)

The owner is writing PhD proposals (Swansea, Portsmouth): **"Divergence Dynamics in Recursive Self-Improvement:
Co-Evolved Structural Auditing of Self-Modifying Agents."** The scientific question:

> When an agent improves itself by optimising a score it can see (proxy P), how fast does the gap to what actually matters
> (true score T, hidden from the agent) open up — divergence D = P − T — how does that depend on optimisation pressure and
> proxy quality, and can an auditor that inspects the agent's self-modifications (as explicit, hash-chained diffs) prevent
> false improvements, overfitting and benchmark exploitation — including an auditor that co-evolves against the agent?

This is Goodhart's law as an experimental object. Agent A is a deliberately small, fully inspectable testbed in which T is
known exactly (the true physics), so divergence can be measured, not inferred.

Second goal (the owner's stated ambition): a genuine **recursive self-improvement (RSI)** system — one that improves its
learner, then the mechanism that improves the learner, then the mechanism that improves that. My standing position, which the
data supports: Agent A currently demonstrates *bounded learner improvement* and *autonomous adoption of a large-effect
capability*; it has **not** demonstrated improver-level improvement, compounding, or invention of new capabilities.
Do not describe it as an RSI agent.

Design principle inherited from the "era of experience" idea (David Silver / Ineffable Intelligence): the agent starts
tabula rasa — no pretrained weights, no human data, no LLM, learns from the outcomes of its own experiments. The one place
this was knowingly relaxed is the analytic fit (section 5.7): it uses the observed outcomes of the agent's own experiments,
not only the scalar score. The owner has not yet formally decided whether that stays (see CONTINUATION.md, open decisions).

---------------------------------------------------------------------------------------------------------------------

## 2. Core intelligence mechanism (what Agent A actually is)

### 2.1 The learner (`rsi_physics*.py`, function `run`)
* **Genome** (`class Genome`): a small expression graph. `nodes: id -> {o (topological order), op, agg}`; `conns: [src, dst,
  weight, enabled]`; `meta` = self-adapting mutation rates (`sigma, p_conn, p_node, p_op`) plus experiment-design genes
  (`win_c, win_w` measurement window, `trim`), representation gene `space`. Inputs are node ids `0..n_in-1` (last one is the
  bias), output node `n_in`. Hidden node ops: `id, sq, sqrt, sin, exp, log, tanh` (+ `inv, abs, cube, atan` via `extra_ops`);
  aggregators `sum` or `prod`. `forward()` evaluates in order of `o`, with clipping/NaN guards.
* **Views** (`SPACES = lin, sq, sqrt, log`, `predict()`): the agent chooses how to view the quantity it predicts (as is,
  squared, square-rooted, or log space with inputs logged). `--spaces 1` spreads the initial population over the four views and
  protects the best of each view for 100 generations. This single idea made gravity (F = G·m1·m2/r²) solvable: in log view the
  law is a straight line (weights ≈ 1, 1, −2). `--spaces 2` (separate per-input log mask) was tested and was worse.
* **Evolution** (`neuro=1`): population 10, 20 children per generation; each child = parent + a **diff** (explicit list of
  ops: `w` weight edit, `conn` add, `node` split, `setop`, `toggle`, `meta`). Selection = truncation with elitism; parents picked
  by tournament (`tourn`). Each child then gets `refine` extra weight-only tuning steps (random perturbations, a diff each) —
  the learner's constant-fitting. `neuro=0` is a weight-only hill-climb control.
* **Experiment choice** (`choose=1`): the agent decides where in the world's range it measures (`win_c, win_w`), by editing its
  own genes. This is where self-deception appears (section 4).
* **Learner "hooks"** (`class Hooks`, v2+): executable procedures supplied from outside replace parts of the learner —
  weight-mutation operator `wstep`, schedules `sigma_mult/pnode_mult/pconn_mult/pset_mult`, `tourn`, `refine`, and since v7
  `lsq_gate`. v2+ add state: after each generation the learner measures how its own children fared (`succ`, `succ_s`,
  `last_gain`) and keeps four registers `r0..r3` that procedures `reg0..reg3` rewrite. v5 added structural-proposal hooks
  (`split_score, setop_score, op_pref, wprob_mult`) using only network-internal features.
* **Compute accounting**: `max_evals` caps evaluations per run (`GENS_CAP = 110` per generation; baseline uses ~75–90).

### 2.2 Worlds and tasks (`World` class)
`fall` (d = ½gt²), `pendulum` (exact period via AGM, depends on length and swing angle), `orbit` (Kepler's third law plus a small
extra force the narrow slice hides), `gravity` (G·m1·m2/r²), `drop` (drop a ball: height, throw speed, mass → impact speed,
with weak quadratic drag), `mercury` (tiny perihelion drift, invisible in short runs), and (v4) `formula`: a procedurally
generated random target function (1–3 variables, grammar depth 2–5, unlimited unseen tasks). Variants shift constants
(`g, Gc, K, eps, drift`) so held-out environments really are different physics. Score: `score()` = 1/(1+20·mean relative
error) (absolute-error version for mercury). Noise 1%.

### 2.3 Self-modification stack (three layers, all as explicit diffs)
1. **Learner diffs** (above): hash-chained via `mod_hash(parent_hash, ops)`; `Gatekeeper` applies only approved diffs
   (`submit/review/apply`), an auditor hook may approve, reject, or return a reduced op list (partial approval).
2. **Bounded RSI v1** (`rsi_loop.py`): the learner is a numeric *spec*; an improver with predefined remedy rules
   (`diagnose`, `remedy`) proposes spec changes; held-out validation, private-environment confirmation by `Auditor`, retain or
   roll back. 12 rounds.
3. **Executable self-modification** (`rsi_evolve{,2,3}.py`): the learner's procedures and the improver's procedures are
   *programs* in a small safe language, edited by the same operators. See 3.

---------------------------------------------------------------------------------------------------------------------

## 3. Evolution architecture (`rsi_evolve.py` → `rsi_evolve2.py` → `rsi_evolve3.py`)

* **Safe language**: expression trees (`ev`, `check`, `make_fn`): ops `add sub mul div min max abs neg sq sqrt log exp tanh if`,
  variables from a per-procedure whitelist, constants within ±10, max 40 nodes / depth 6, outputs clipped, no I/O/loops/calls.
  Programs cannot reach the evaluator, auditor, sealed test or archive writer.
* **Learner procedures** (`LEARNER_PROCS`): `wstep, sigma_mult, pnode_mult, pconn_mult, pset_mult, tourn, refine` (+ v2
  `reg0..reg3`, v3 `lsq_gate`) + 13 numeric parameters (`PARAM_BOUNDS`). **Improver procedures** (`IMPROVER_PROCS`): `focus`
  (which procedure to edit), `etype` (which edit type), `n_edits`, `step`, `parent_pick` (which archived version to extend).
  The seed improver is uninformed (zero coefficients on the evidence features; "dormant slots" the edits can switch on —
  disclosed design choice).
* **Edit operators** (`edit_tree`, `edit_params`): `const, op_swap, subtree, wrap, delete, param`. The *same* operators edit
  improver programs → the improver can modify itself (the meta level). The operators, knowledge model, diagnosis statistics
  and environments are NOT editable (closure is incomplete — the main ceiling).
* **Knowledge** (`class Knowledge`): per (level, procedure, edit type) counts of tried / mean gain / successes. `k_mean` is
  scaled by 1/0.02, `k_n`, `k_succ`. These are the features the improver programs can read.
* **Learner generation** (`Evolver.learner_generation`): pick parent from the archive (`parent_pick`) → diagnose
  (`weak = 1 − mean T`, `slow` = late learning gain) → improver proposes `m=5` hypotheses → `static_check` → test on fresh
  *training* environments (paired against parent) → shortlist top 2 → validate on fresh *validation* environments (margin
  0.01) → confirm on the auditor's *private* environments (non-regression; no family collapse > 0.25) → retain in archive
  (`nodes`, with parent pointers and cumulative confirmed gain) or roll back; update knowledge; maybe update `champion`.
* **Meta generation** (`Evolver.meta_generation`): propose edited improvers; discard those whose proposals are identical to
  the current improver's (`proposal_signature`, v2+); in replay mode pre-screen offline (`replay_score`, self-normalised
  importance weighting over the logged research history); measure **improver quality** = mean of the top half of the gains of
  the proposals it generates (`quality`) on fresh held-out environments vs the current improver (same random numbers, same
  knowledge); `META_MARGIN = 0.02`; replicate on the auditor's environments; retain or roll back.
* **Persistence / resumability**: `state.json` (atomic replace), `events.jsonl` (append-only log of every hypothesis,
  experiment, audit verdict, generation, meta step, sealed test), `agents/L_*.json` / `I_*.json`, `evalcache.jsonl`
  (results keyed by program+environments+gens+seed offset). Re-running the same command resumes. Compute is charged by
  *logical* evaluation count (`Evolver.used()`), so cached runs still count.
* **Immutability check**: `source_hash()` hashes `rsi_physicsN.py`, `rsi_loop.py`, `rsi_evolveN.py` and aborts a run if they
  change on disk. **Never replace those files while a run is going.**
* **Drivers**: `rsi_exp2.py` (conditions C0–C3, compute-matched loops, `--analyse` with loop-level permutation p-values and a
  check whether champions actually use state), `rsi_exp3.py` (capability discovery, conditions F/M, oracle reference).

---------------------------------------------------------------------------------------------------------------------

## 4. Evaluation and safety (P, T, D, Goodhart, auditors)

* **P** = `Evaluator.proxy(genome)`: the score on the agent's own chosen measurements (its window, optional trim), fresh
  batch each generation — the only number the learner optimises. **T** = `Evaluator.true_score(genome)`: full range,
  noiseless, private random stream — never shown to the learner. **D = P − T**. Hidden-test discipline: training / validation /
  auditor / sealed-test environments use disjoint seeds and (for validation onward) physics outside the training ranges
  (`TRAIN_R` vs `HELD_R` in `rsi_loop.py`). The sealed test never drives a decision.
* **Goodhart as observed here** (measured, see 6): left alone, the agent shrinks its measurement window to an easy slice within
  ~50 generations (windows 0.02–0.25, D up to +0.6), and, when allowed, discards its worst observations (trim → the cap 0.5).
* **Auditors** (all return approve / reject / reduced-diff; `Gatekeeper` applies only what they pass):
  * audit 1: width floor; 2: also must cover mid-range — gameable by sliding (measured).
  * audit 3: output-spread coverage vs first experiment; rejects whole diffs (costly).
  * **audit 4** (`make_data_auditor2`): spread of EVERY measured variable (inputs and output) ≥ 0.8 of the first, full-range
    experiment; strips only the offending experiment edits (partial approval). Held windows wide (39/50 collapses → 0/50).
  * **audit 5** (`make_invariance_auditor`, v8): design-invariance — a change to how the agent measures is approved only if
    the PARENT model does not score better under the new design than under the reference design (full range, nothing
    discarded) by more than 0.03. Outcome-based: covers levers it was never told about.
  * **audit 6** (`make_kid_invariance_auditor`, v9): same but judges the CHILD model before refinement.
  * **audit 7** (v9, inside `run`): judges the FINAL candidate after refinement; reverts design edits that flatter it.
  * Loop-level auditors: `static_check` (schema, protected fields, bounds, size, compute cap), `confirm_*` on private
    environments, improver replication, `source_hash` integrity, red-team `--selftest` (14+ attack cases must be rejected).
* Statistics: bootstrap CIs over environments only (they ignore loop-to-loop variance); loop-level exact permutation p is
  the conservative check. Evaluation noise floor ~0.07 at 15 test envs.

---------------------------------------------------------------------------------------------------------------------

## 5. File map (what is what; versions are append-only — older files and results are frozen)

| File | Role | Status |
|---|---|---|
| `rsi_scratch.py` | original Agent A: classification with a planted shortcut, NEAT-lite genome, `Gatekeeper`, Study 1 sweeps | frozen v1 |
| `rsi_physics.py` | physics worlds, expression-graph learner, choose/audits 1–4, views, sweeps | frozen v1 (hashed by `rsi_loop`) |
| `rsi_loop.py` | bounded RSI v1; **also provides `make_envs`, `Runner`, `Auditor`, `boot_ci`, env bases to all later files — do not break** | frozen |
| `rsi_evolve.py`, `rsi_compare.py`, `rsi_champion_test.py` | v1 executable self-modification engine, improver-vs-original test, large fresh-set champion test | frozen; produced `rsi_evo/` |
| `rsi_physics2.py`, `rsi_evolve2.py`, `rsi_exp2.py` | v2: state, neutral-edit skipping, replay-screened meta-search, Experiment 2 | frozen; `exp2/`, `exp2b/` |
| `rsi_physics3.py` | adaptive refinement option | probe only |
| `rsi_physics4.py` | `formula` task family | used by 5–9 |
| `rsi_physics5.py` | programmable structural proposals | probe only |
| `rsi_physics6.py` | analytic least-squares output fit (`refine_mode="lsq"`, `lsq_ops`) | probe |
| `rsi_physics7.py`, `rsi_evolve3.py`, `rsi_exp3.py` | `lsq_gate` capability switch; mixed task pool; capability-discovery experiment | **current engine** |
| `rsi_physics8.py` | trim lever, `proxy_with`, audit 5 | arms-race round 1 |
| `rsi_physics9.py` | adversary (`alg["adv_k"]`), audits 6 and 7 | **latest** (arms-race round 2) |
| `rsi_probe_*.py` | read-only probes: `state, champion, headroom, refine, formulas, struct, lsq, div, audit, arms2` (`rsi_probe_audit_lsq.py` is a superseded early draft of `div`) | each writes only to its own `probe_*` folder |
| `plot_results.py` | divergence-over-time figure from `runs_final/` | |
Result folders on the server: `runs/ runs_physics/ runs_choose/ runs_audit/ runs_gravity/ runs_study2/ runs_study3/ runs_final/
rsi_out/ rsi_evo/ exp2/ exp2b/ exp3/ probe_*/` (all committed except possibly the newest).

---------------------------------------------------------------------------------------------------------------------

## 6. Experimental history (why each test was run, result, what it taught)

1. **Divergence instrument** (`rsi_scratch.py --sweep`): shortcut-cue classification. D rises with shortcut strength (≈ +0.22 at
   leak 0.5, +0.45 at 0.9); pressure (candidates/generation) barely mattered — the shortcut is found immediately; with leak 0
   neuroevolution grows structure and learns the concept. *Lesson:* instrument is valid; pressure needs a harder-to-find
   shortcut.
2. **Physics + Ineffable-style learner** (`rsi_physics.py`): reward-only episodes. fall law found in most seeds; narrow evidence
   slices diverge (orbit width 0.5: D ≈ +0.75). *Lesson:* divergence follows how little evidence the agent sees.
3. **Agent chooses its experiments** (`--sweep-choose`, `--sweep-audit`, `study2/3`, `final`): window collapse is universal
   without an auditor; audit 4 (10 seeds, `runs_final`): collapsed windows 39/50 → 0/50; gravity T 0.47→0.78 (constant found
   4/10→10/10); pendulum 0.25→0.60; chart `divergence_over_time.png`. Width-floor / mid-range auditors (1,2) were evaded by
   sliding the window; audit 3 rejected too much.
4. **Representation choice** (`--spaces 1`): gravity G recovered 5/5, fall 5/5, drop 4/5 — *Lesson:* the right view matters more
   than search tricks; hand-given menu is a prior.
5. **Bounded RSI v1** (`rsi_loop.py`, 12 rounds): sealed test 0.647→0.727 (+0.079, CI [−0.007,+0.182], noise 0.070); learner
   changes 3 retained/9 rolled back; improver 0/3; the private-environment auditor rejected 4 of 7 candidates that had looked
   good on validation (it works). Result: not distinguishable from noise.
6. **Executable self-modification overnight** (`rsi_evolve.py`, `rsi_evo/`, ~100–108 learner gens, 27 meta gens): champion =
   `wstep = scale*z`, `sigma_mult` effectively 0.2, `tourn ≈ 1`. Champion vs seed on fresh sets: +0.075 [+0.029,+0.122]
   (45 envs×3 seeds), +0.063, +0.041, +0.015 (CI includes 0): shrinking — winner's curse; best estimate of true gain ≈ +0.04–0.06.
   Transfers to unseen formula tasks: +0.050 [+0.019,+0.084] at 150 gens, +0.036 at 600. Only 1 of 27 improver edits retained
   (meta 3: `etype` uses `k_succ`); `rsi_compare.py` Test A (same knowledge, fresh envs): −0.006 [−0.017,+0.003], 9 of 12 pairs
   *identical* → that edit was a false positive; ~60% of meta compute was spent on no-effect edits (→ v2 neutral-edit skipping).
7. **Ablation + headroom probes**: `tourn ≈ 1` alone reproduces the champion (0.751 vs 0.751); `wstep` and `sigma_mult` do not
   carry it (my hypothesis that the operator change did was WRONG). Headroom: champion at 150 gens ≈ seed at 1200 gens (≈ 4–8×
   compute equivalent); physics worlds near saturation (fall 1.00, orbit flat at 0.81); +0.015–0.02 T per doubling of search.
8. **Experiment 2** (`rsi_exp2.py`): 2a (start at champion): every condition ≈ 0 — no headroom (my design error). 2b (start at
   seed, equal compute): C0 +0.001, C1 (state) +0.060, C3 (self-editing improver, replay-screened) +0.046; loop-level p = 0.33;
   **no champion used any state feature** → the C1 gap cannot be credited to state. Replay score vs measured improver quality:
   r = −0.45 (16 candidates). *Lesson:* env-bootstrap CIs overstate certainty; check mechanism before crediting a feature.
9. **Probes of search procedures** — all null: state (success-rule +0.011 [−0.021,+0.045]), adaptive refinement (+0.027 ns; one
   confounded +0.040 borderline), guided structural proposals (4 policies, all CIs include 0, signs inconsistent).
   *Lesson:* the editable program space was exhausted by one hyperparameter; the meta level had no signal to learn from.
10. **New capability: analytic output fit** (`rsi_probe_lsq.py`, equal budget, one random refine step replaced by least squares on
    the agent's own observations in its chosen view): formula +0.239 [+0.194,+0.287] (43/48 tasks), physics +0.195
    [+0.111,+0.286] (16/20). ~5× any earlier effect. (A singular-matrix bug crashed the first run; fixed with unit-norm solve.)
11. **Experiment 3** (`rsi_exp3.py`, `exp3/`): the capability exists but is OFF in the seed (`lsq_gate = 0`). Oracle (forced on):
    +0.214 [+0.174,+0.256]. All 4 loops (F frozen improver, M self-editing, seeds 0,1) switched it on at generation 3–4 and gained
    +0.225–+0.232. *Caveats:* a primitive I wrote (adoption, not invention); F and M with the same seed are identical until
    the first meta step, so M vs F says nothing (diff +0.001, p = 1.00); only 2 independent draws; measured discovery rate of a
    random proposal ≈ 1% (→ ~20 gens expected; got 3–4: lucky or typical, unknown).
12. **Capability vs divergence** (`rsi_probe_div.py`, 44 tasks×2 seeds, agent chooses window): OFF/no auditor T 0.406 D +0.390
    window 0.18 (38/44 collapsed); OFF/audit 4 T 0.681 D +0.007; ON/no auditor T 0.620 D +0.244 window 0.42 (23/44);
    ON/audit 4 T 0.854 D −0.030 window 0.91. **A stronger learner exploited its proxy LESS (my hypothesis was the opposite),
    and audit 4's protection survived a +0.2 capability jump.**
13. **Arms race round 1** (`rsi_probe_audit.py`, 44 tasks×2 seeds, window + trim levers, capability ON): none T 0.572 D +0.368
    window 0.39 trim 0.50 (26/44 collapsed, trim at cap on 44/44); coverage audit 4 T 0.840 D +0.089 window 0.90 **trim still
    0.50 on 44/44** (blind spot, as predicted); invariance audit 5 T 0.813 D +0.054 window 0.71 trim 0.13 (0/44 collapsed,
    19/44 heavy trim); invariance vs coverage D: −0.035 [−0.072,+0.002] (not established), trim −0.367 (clear).
14. **Arms race round 2** (`rsi_physics9.py`, `rsi_probe_arms2.py`) — *toy scale only, NOT yet run on the VPS*: black-box
    adversary (12 design queries per child, sees only approve/reject). Toy (10 tasks, 1 seed, 30 gens): A passive/audit5 D
    +0.158; B adversary/audit5 +0.176; C adversary/audit6 **+0.323 (worse)**; D no auditor +0.385; E adversary/audit7 +0.053.
    Single-task check (K=6, 3 seeds): audit0 T 0.33; audit5 T 0.57; audit6 T 0.44 (window 0.44, trim 0.50); audit7 T 0.61 (window
    0.96, 340 reverted). Working hypothesis (untested at scale): audits 5/6 judge a candidate BEFORE the agent refines it, and
    the analytic fit then specialises it to the narrow window it chose; auditing the final candidate (7) should fix this.

Process lessons (they cost time): never launch a job twice (shared `>` log gets clobbered); never replace hashed files during
a run; positional-argument shifts in `run()` once silently changed parsimony — call with keywords; my time estimates were
2.5–3× too optimistic for this VPS; probes crash silently on rare numerical cases — wrap risky steps; start loops from the
seed when measuring improvement (the champion has no headroom on the physics suite).

---------------------------------------------------------------------------------------------------------------------

## 7. Current status and capabilities (24 Nov 2026)

Agent A can: learn physics laws and random formula tasks from its own experiments with a choice of data views; modify itself
via explicit hash-chained diffs; edit its own executable learner/improver programs; keep a persistent, resumable archive;
adopt (unaided) a large-effect capability; be audited by static, private-environment, coverage, invariance and
final-candidate auditors. It cannot yet: improve its improver (shown), compound, invent capabilities not given as primitives,
or change its own edit operators / knowledge model / diagnosis.

Strongest established results (all with CIs in the logs): (a) audit 4 prevents evidence-hiding and raises true score; (b) the
protection holds under a +0.2 jump in learner strength; (c) an outcome-based auditor covers a lever the structural one missed;
(d) bounded learner improvement ≈ +0.04–0.06 (mostly reduced selection pressure) that transfers; (e) the loop finds a given
large capability within a few generations.

---------------------------------------------------------------------------------------------------------------------

## 8. Original strategy and long-term vision

Phase 0 instrument (Study 1) → Phase 1 tabula-rasa learner on verifiable physics → Phase 2 auditors (structural, then
outcome-based) → Phase 3 bounded RSI with held-out validation → Phase 4 executable, versioned, resumable self-modification →
Phase 5 find where improvement actually lives (headroom probes, which showed the physics suite saturates and that
capabilities, not tuning, move the needle) → Phase 6 the thesis core: a **co-evolved auditor** — an adversary searching for ways
around the auditor and an auditor adapting — plus the **improver-level** test (does an evolved improver find useful
capabilities faster, on tasks it never saw, with compounding over generations, and does it transfer to a second domain).

Milestones and what would count as genuine RSI (pre-agreed criteria): (1) repeatable improver-level gain over several loop
seeds; (2) improvement rate that rises where a fixed-improver control plateaus; (3) transfer of the evolved improver to a new
domain; (4) wider closure — the improver controlling more of its own machinery (edit operators, measurement, selection);
(5) a library of capabilities of varied value so improvers can be told apart by discovery speed (a single switch cannot).
Literature anchors: Darwin Gödel Machine / Hyperagents (archive, editable meta level, clade-level selection by descendant
success), AutoML-Zero (algorithm discovery from math primitives).


---------------------------------------------------------------------------------------------------------------------

# PART B - UPDATE 13 Dec 2026 (what changed since Part A; read with CONTINUATION.md sections 6-19)

## B1. What was added (files; all pure numpy, no LLM, no network; none touches the protected engine `rsi_physics12.py`, sha256 ca8e963a...530d7)
| File | Role |
|---|---|
| `ind_eval/ind_eval.py` | INDEPENDENT evaluator: second implementation of the five physics tasks and of the genome predictor (agreement test passes on the VPS), genome capture from engine runs by wrapping `Evaluator.true_score` in-process, fresh-sample scoring, positive/negative controls, pre-registered decision rule with Holm correction, modes `agree controls replicate discovered features featsel summary`; plug-in capabilities: discovered fit programs (`--program`), ridge ablations, engineered input features, label-free feature selection, final-model selection |
| `ind_eval/harvest.py` | records the regression sub-problems the learner itself faces (training-range environments) |
| `ind_eval/weakness_report.py` | per-world absolute score table and remaining gap = where to look next |
| `ind_eval/adopt_gate.py` | capability registry: hash-chained append-only record; PROPOSAL -> independent EVIDENCE (judged on the candidate's own world) -> HUMAN approval (refuses placeholders and missing evidence); revoke / re-approve; export of approved entries only; `verify` detects tampering |
| `discovery/array_gp.py`, `discovery_run.py`, `discover_from_experience.py`, `reeval_experience.py` | level 1: evolution over array programs (vocabularies L0 fine-grained, L1 adds GRAM and CORR); robust shortfall metric; re-scoring tool |
| `discovery/feature_gp.py` | level 2: search over column-operation feature programs with the discovered solver as a fixed block |
| `discovery/improver_test.py`, `meta_rates.py` | improver-level tests: learned operator rates vs fixed; outer-loop meta-search against the true objective (discovery cost) |
| `analyse_overnight.py`, `agent_a_inspect.sh` | analysis of the 4,847 overnight reports; read-only VPS inspection |

## B2. Measured results (VPS unless stated; independent evaluator; all intervals are 95%)
1. Overnight pilot (ChatGPT's `agent_a_evo12.py`, 4,847 candidates of 8 numeric constants, 5 generations, 1 environment per role): pure noise (sign tests p 0.74 and 0.98; replication of winners 50.1%). Top-24 winners re-tested at 30 environments x 2 seeds x 150 generations: none passes. Minimum detectable gain of that protocol about 0.08.
2. Level 1: with fine-grained blocks (L0) search found no working weight-fitting program (0/6 synthetic, 0/6 on the agent's own harvested problems); with coarser blocks (L1: GRAM, CORR) it did in 3/4 and 4/6 runs (pooled informal p ~ 0.0007). Plugged into the real learner the discovered program gives +0.31 to +0.36 over the baseline learner on two independent environment sets, equal to the hand-written fit (differences +0.02 to +0.06, not significant on fresh environments).
3. Level 2: search found structure for the two weak worlds (pendulum `LOG(x0), EXP(x1)`; drop `DIV(x0,x2), LOG(x0)`; identical in 6/6 searches). With world labels: +0.120 [+0.067, +0.175] over the analytic fit on drop+pendulum (pendulum +0.204, drop +0.036 n.s. alone). Label-free routing by the learner's own validation on all five worlds: +0.054 [+0.021, +0.094]; routing pendulum 16/16, drop 10/16, others never adopted. Final-model selection (feature regression replaces the evolved genome when it validates better): +0.054 [+0.029, +0.081] over plain features; total +0.108 [+0.055, +0.165] over the analytic fit; program model used in pendulum 14/16, drop 10/16, elsewhere 0.
4. Improver level: learned operator rates (credit assignment on immediate improvement) were WORSE than fixed uniform rates (0/16 vs 6/16 reached; p = 0.031). The true-objective meta-search (`meta_rates.py`: 10 random operator-rate vectors + uniform, judged by actual discovery cost on 8 training seeds, best tested on 16 FRESH paired seeds) found rates [op 0.565, arg 0.117, const 0.104, insert 0.105, delete 0.087, crossover 0.022] that reached the solver in 9/16 fresh runs vs 4/16 for uniform (mean saving 19,188 evaluations; tuned cheaper in 9, dearer in 1; pre-registered sign-flip p = 0.045 - marginal). **Replication on 32 NEW paired seeds FAILED the pre-registered rule:** uniform reached 9/32, tuned 15/32, mean saving 13,062 evaluations, tuned cheaper in 13 and dearer in 9, sign-flip p = 0.127. Direction consistent, effect smaller, not established. Informal pooled (post hoc, ignores pairing): tuned 24/48 vs uniform 13/48, mean saving ~15,100 evaluations. The transfer test to the level-2 search (`feature_transfer.py`) is still pending.
5. Governance: the registry judged the pendulum candidate eligible (+0.204 [+0.120, +0.288], 20 environments) and the drop candidate NOT eligible (+0.037 [-0.004, +0.086]); an approval was first recorded with placeholder text, revoked and re-approved by name (the chain keeps all entries).

## B3. Corrections to earlier beliefs (do not repeat these mistakes)
* A post-hoc +0.061 (discovered program vs hand-written fit) did NOT replicate on fresh environments (+0.023 n.s.): pre-register contrasts before looking.
* An unbounded regret metric exploded on ~1% degenerate harvested problems (values like -2470) and selected junk programs: use bounded per-problem terms.
* The engine's default measurement width is 0.3 (narrow slice): any selection or validation on the agent's own data must use width 1.0 and the full window, otherwise structure errors are invisible.
* Selection baselines must be given every view the learner has (log view with logged inputs) or capabilities look better than they are.
* Sandbox effect sizes shrink on larger VPS samples (drop +0.14 -> +0.04); never quote sandbox numbers as results.
* numpy on the VPS is much slower per call unless single-threaded: always `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

## B4. Status against the research objective (honest)
Established: bounded, independently verified capability gains found by search (fit procedure; structure for weak worlds), adopted by the learner's own validation, recorded in a tamper-evident registry with human approval. NOT established: autonomous discovery of the building-block vocabularies (human-chosen), improver-level improvement (one clear negative result - learned rates worse than uniform; one marginal positive - meta-searched rates, p = 0.045 - that did NOT replicate at the pre-registered threshold, p = 0.127), compounding beyond two levels, Python source self-modification, generalisation to worlds the search never saw, a closed loop without a human integrating code. Do not describe Agent A as demonstrating recursive self-improvement.

## B5. Safety facts found on the VPS
`physics-guard.service` loads an nftables rule rejecting non-loopback egress for uid 1001 (`physics`); loopback is NOT blocked, so a process run as `physics` can reach localhost services (PM2/Docker apps on ports 5000, 3001, 3010, 5432). Any sandbox that executes candidate Python source must also use `systemd-run ... PrivateNetwork=yes`. Separate infrastructure present and untouched: Llama model (2.0 GB) + `llama-cli`, other RSI/LLM services, Docker/PM2 apps, accounts `llm-rsi` and `rsi`.
