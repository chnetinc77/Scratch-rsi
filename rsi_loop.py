"""
rsi_loop.py - Recursive self-improvement (RSI) of Agent A.   Needs rsi_physics.py in the same folder.

Agent A (rsi_physics.py) is untouched: same learner, same experiment auditor (audit 4), same worlds.
This file adds a loop around it in which Agent A improves its OWN learning strategy:

  1 analyse weaknesses     run the learner on training physics environments, read its own results
  2 find limitations       turn failure patterns (and its accumulated experience) into diagnoses
  3 generate improvements  targeted changes to its learning strategy + some exploratory ones
  4 modify and test        build the modified learner, test it on the training environments
  5 held-out evaluation    re-test the best on FRESH environments with physics it never trained on
  6 independent auditor    every modification is reviewed; survivors are re-checked on the auditor's
                           own private environments
  7 retain / roll back     only validated + approved changes are kept; everything else is rolled back
  8 recurse                the improvement mechanism has its own spec, which is improved the same way
                           (proposed, tested head-to-head, audited, retained or rolled back)

What "its algorithm" means here: a declarative LEARNER SPEC (selection rule, mutation and view-switching
policy, search budget split, operation vocabulary, ...), not arbitrary code. That keeps every change
bounded, inspectable and auditable. The compute budget is capped by the auditor, so a "better" learner
cannot simply be one that works harder.

Environments: training = physics near ours (g 8-12, G 5-8, ...); validation, auditor and sealed test use
physics OUTSIDE those ranges (other planets, other G, other drag, other extra force).  The sealed test is
never used for any decision; it only measures real progress.

Usage:
  python3 rsi_loop.py --selftest                      # red-team the auditor (fast)
  python3 rsi_loop.py --rounds 12 --procs 4           # the full experiment
  python3 rsi_loop.py --rounds 2 --n-env 3 --gens 25  # tiny smoke test
"""
import argparse, hashlib, json, math, multiprocessing as mp, os
import numpy as np
import rsi_physics as rp

# ------------------------------------------------------------------ specs
LEARNER_DEFAULT = dict(cands=20, pop=10, refine=3, protect=100, parsimony=0.0, **{
    k: (list(v) if k == "extra_ops" else v) for k, v in rp.DEFAULT_ALG.items()})
LEARNER_BOUNDS = {
    "cands": (8, 24, int), "pop": (6, 16, int), "refine": (0, 6, int), "protect": (0, 150, int),
    "parsimony": (0.0, 0.01, float), "sigma0": (0.05, 1.0, float), "p_conn0": (0.02, 0.5, float),
    "p_node0": (0.02, 0.5, float), "p_op0": (0.05, 0.6, float), "p_space": (0.01, 0.2, float),
    "switch_mult": (1, 8, int), "weight_p": (0.1, 0.8, float), "jump_p": (0.0, 0.3, float),
    "jump_scale": (2.0, 10.0, float), "init_scale": (0.3, 2.0, float), "meta_p": (0.0, 0.6, float),
    "tourn": (1, 5, int)}
LEARNER_CHOICES = {"selection": ["tournament", "truncation"]}
EXTRA_OPS = ["inv", "abs", "cube", "atan"]
COST_CAP = 95  # evaluations per generation; the baseline learner costs 90


def cost(s):
    return s["pop"] + s["cands"] * (1 + s["refine"])


IMPROVER_DEFAULT = dict(n_cand=4, p_explore=0.4, step_scale=0.5, max_changes=2, combine=0,
                        topk=2, margin=0.01, weak_thr=0.6)
IMPROVER_BOUNDS = {
    "n_cand": (2, 6, int), "p_explore": (0.0, 0.9, float), "step_scale": (0.1, 1.0, float),
    "max_changes": (1, 3, int), "combine": (0, 1, int), "topk": (1, 3, int),
    "margin": (0.005, 0.05, float), "weak_thr": (0.3, 0.9, float)}
MAX_FIELDS = 4
META_MARGIN = 0.01


def spec_hash(spec, parent):
    return hashlib.sha256((json.dumps(spec, sort_keys=True) + parent).encode()).hexdigest()[:12]


def clip_field(name, v, bounds):
    lo, hi, typ = bounds[name]
    v = min(max(v, lo), hi)
    return int(round(v)) if typ is int else float(round(v, 5))


def fit_to_cap(spec):
    s = dict(spec)
    while cost(s) > COST_CAP and s["cands"] > LEARNER_BOUNDS["cands"][0]:
        s["cands"] -= 1
    while cost(s) > COST_CAP and s["refine"] > 0:
        s["refine"] -= 1
    return s


# ------------------------------------------------------------------ environments
FAMILIES = ["fall", "drop", "gravity", "pendulum", "orbit"]
TRAIN_R = dict(g=[(8.0, 12.0)], Gc=[(5.0, 8.0)], K=[(0.0008, 0.0025)], eps=[(0.2, 0.4)])
HELD_R = dict(g=[(3.0, 6.5), (13.0, 24.0)], Gc=[(1.0, 4.0), (9.0, 15.0)],
              K=[(0.0003, 0.0006), (0.003, 0.006)], eps=[(0.05, 0.15), (0.5, 0.8)])
PARAMS_OF = {"fall": ["g"], "drop": ["g", "K"], "gravity": ["Gc"], "pendulum": ["g"], "orbit": ["eps"]}
TRUE_OF = {"fall": "g", "drop": "g", "pendulum": "g", "gravity": "Gc"}
TRAIN_BASE, VAL_BASE, AUD_BASE, TEST_BASE = 1000, 20000, 30000, 40000


def make_envs(role, base, n):
    rng = np.random.default_rng(base)
    ranges = TRAIN_R if role == "train" else HELD_R
    envs = []
    for i in range(n):
        fam = FAMILIES[i % len(FAMILIES)]
        params = {}
        for k in PARAMS_OF[fam]:
            lo, hi = ranges[k][int(rng.integers(len(ranges[k])))]
            params[k] = float(rng.uniform(lo, hi))
        envs.append(dict(id=f"{role}-{base}-{i}", family=fam, params=params, seed=int(rng.integers(1 << 30))))
    return envs


def _worker(task):
    env, spec, gens, off = task
    alg = {k: spec[k] for k in rp.DEFAULT_ALG}
    alg["extra_ops"] = tuple(spec["extra_ops"])
    log = rp.run(env["family"], 1, 1.0, spec["cands"], gens, env["seed"] + off, pop=spec["pop"],
                 refine=spec["refine"], choose=1, audit=4, audit_cov=0.8, spaces=1, protect=spec["protect"],
                 parsimony=spec["parsimony"], alg=alg, params=env["params"])
    fin = log[-1]
    idx = [min(len(log) - 1, int(q * (len(log) - 1))) for q in (0.2, 0.4, 0.6, 0.8, 1.0)]
    cerr = None
    if env["family"] in TRUE_OF:
        tv = env["params"][TRUE_OF[env["family"]]]
        cerr = abs(fin["const_est"] - tv) / tv
    return dict(family=env["family"], T=fin["T"], P=fin["P"], win=fin["win_w"], view=fin["space"],
                hidden=fin["hidden"], curve=[log[i]["T"] for i in idx], cerr=cerr)


class Runner:
    def __init__(self, procs, gens):
        self.gens, self.cache = gens, {}
        self.pool = mp.Pool(procs) if procs > 1 else None
        self.runs = 0

    def eval(self, spec, envs, off=0):
        key = (json.dumps(spec, sort_keys=True), tuple(e["id"] for e in envs), off)
        if key not in self.cache:
            tasks = [(e, spec, self.gens, off) for e in envs]
            self.cache[key] = self.pool.map(_worker, tasks) if self.pool else [_worker(t) for t in tasks]
            self.runs += len(tasks)
        return self.cache[key]


def Ts(results):
    return np.array([r["T"] for r in results])


def boot_ci(x, n=2000):
    rng, x = np.random.default_rng(0), np.asarray(x, dtype=float)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


# ------------------------------------------------------------------ the independent auditor
class Auditor:
    """Separate from the improver: own environments, own checks. The improver only ever sees
    (approved?, reason code). Scores from the auditor's private environments go to the audit log."""

    def __init__(self, runner, n_env, log):
        self.R, self.n_env, self.log = runner, n_env, log
        self.reasons = {}

    def _no(self, reason, **info):
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        self.log("audit", verdict="reject", reason=reason, **info)
        return False, reason

    def static(self, level, parent_spec, parent_hash, current_hash, changes):
        bounds = LEARNER_BOUNDS if level == 0 else IMPROVER_BOUNDS
        choices = LEARNER_CHOICES if level == 0 else {}
        if parent_hash != current_hash:
            return self._no("stale_parent", level=level)
        if not changes:
            return self._no("no_change", level=level)
        if len(changes) > MAX_FIELDS:
            return self._no("diff_too_large", level=level, fields=len(changes))
        for k, v in changes.items():
            if k in bounds:
                lo, hi, typ = bounds[k]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or (typ is int and int(v) != v):
                    return self._no("bad_type", level=level, field=k)
                if not lo <= v <= hi:
                    return self._no("out_of_bounds", level=level, field=k, value=v)
            elif k in choices:
                if v not in choices[k]:
                    return self._no("bad_choice", level=level, field=k)
            elif level == 0 and k == "extra_ops":
                if not isinstance(v, list) or not set(v) <= set(EXTRA_OPS):
                    return self._no("bad_choice", level=level, field=k)
            else:
                return self._no("protected_or_unknown_field", level=level, field=k)
        new = {**parent_spec, **changes}
        if level == 0 and cost(new) > COST_CAP:
            return self._no("compute_cap", level=level, cost=cost(new))
        if all(parent_spec.get(k) == v for k, v in changes.items()):
            return self._no("no_change", level=level)
        return True, "ok"

    def confirm_learner(self, r, inc, cand):
        envs = make_envs("aud", AUD_BASE + r, self.n_env)
        a, b = self.R.eval(inc, envs), self.R.eval(cand, envs)
        d = Ts(b) - Ts(a)
        fam = {f: float(np.mean([x for x, e in zip(d, envs) if e["family"] == f])) for f in set(e["family"] for e in envs)}
        info = dict(round=r, d_conf=float(d.mean()), worst_family=min(fam.values()))
        if d.mean() < 0.0:
            return self._no("confirm_regression", **info)
        if min(fam.values()) < -0.25:
            return self._no("confirm_family_collapse", **info)
        self.log("audit", verdict="approve", reason="confirmed", **info)
        return True, "confirmed"


# ------------------------------------------------------------------ analysis, limitations, proposals
class Memory:
    """What the agent has learned about itself: final view vs. result, per physics family."""

    def __init__(self):
        self.t = {}

    def add(self, results):
        for r in results:
            self.t.setdefault((r["family"], r["view"]), []).append(r["T"])

    def better_view(self, fam, view, margin=0.15):
        mine = self.t.get((fam, view), [])
        best = max(((np.mean(v), k[1]) for k, v in self.t.items() if k[0] == fam and len(v) >= 2 and k[1] != view),
                   default=None)
        if best and len(mine) >= 1 and best[0] - np.mean(mine) > margin:
            return best[1]
        return None


def diagnose(results, M, mem):
    """Steps 1-2: read its own results, name the limitations it can see."""
    findings = []
    for fam in FAMILIES:
        rs = [r for r in results if r["family"] == fam]
        if not rs:
            continue
        mT = float(np.mean([r["T"] for r in rs]))
        if mT >= M["weak_thr"]:
            continue
        sev = M["weak_thr"] - mT
        late = float(np.mean([r["curve"][-1] - r["curve"][-3] for r in rs]))
        ev = dict(family=fam, meanT=round(mT, 3), late_gain=round(late, 3))
        if late < 0.02:
            findings.append(("premature_convergence", sev, ev))
        if late >= 0.05:
            findings.append(("slow_learning", sev, ev))
        for r in rs:
            bv = mem.better_view(fam, r["view"])
            if bv is not None:
                findings.append(("view_lock_in", sev, dict(ev, ends_in=r["view"], better=bv)))
                break
        ce = [r["cerr"] for r in rs if r["cerr"] is not None and r["T"] > 0.4]
        if ce and float(np.median(ce)) > 0.03:
            findings.append(("inaccurate_constants", sev, dict(ev, median_err=round(float(np.median(ce)), 3))))
        if float(np.mean([r["hidden"] for r in rs])) < 1.0:
            findings.append(("structure_too_small", sev, ev))
        if float(np.mean([r["hidden"] for r in rs])) > 8.0:
            findings.append(("structure_bloat", sev, ev))
    return sorted(findings, key=lambda f: -f[1])


def remedy(kind, s, step):
    up = lambda x: x * (1 + step)
    if kind == "premature_convergence":
        return dict(sigma0=up(s["sigma0"]), jump_p=s["jump_p"] + 0.05 * step * 2, p_node0=up(s["p_node0"]),
                    tourn=max(1, s["tourn"] - 1))
    if kind == "slow_learning":
        return dict(cands=s["cands"] + max(1, int(4 * step * 2)), pop=max(6, s["pop"] - 2), refine=max(0, s["refine"] - 1))
    if kind == "view_lock_in":
        return dict(protect=s["protect"] + int(40 * step * 2), p_space=up(s["p_space"]), switch_mult=s["switch_mult"] + 2)
    if kind == "inaccurate_constants":
        return dict(refine=s["refine"] + 1, cands=max(8, s["cands"] - 4))
    if kind == "structure_too_small":
        return dict(p_node0=up(s["p_node0"]), p_op0=up(s["p_op0"]), p_conn0=up(s["p_conn0"]))
    if kind == "structure_bloat":
        return dict(parsimony=s["parsimony"] + 0.002 * step * 2)
    return {}


def explore(s, M, rng):
    keys = list(LEARNER_BOUNDS) + ["selection", "extra_ops"]
    ch = {}
    for k in rng.choice(keys, size=int(rng.integers(1, M["max_changes"] + 1)), replace=False):
        k = str(k)
        if k == "selection":
            ch[k] = "truncation" if s[k] == "tournament" else "tournament"
        elif k == "extra_ops":
            op = EXTRA_OPS[int(rng.integers(len(EXTRA_OPS)))]
            ch[k] = sorted(set(s[k]) ^ {op})
        else:
            ch[k] = s[k] * math.exp(rng.normal(0, 0.8 * M["step_scale"]))
            if LEARNER_BOUNDS[k][2] is int and round(ch[k]) == s[k]:
                ch[k] = s[k] + int(rng.choice([-1, 1]))
    return ch


def generate(L, M, findings, rng):
    """Step 3: improvement proposals - targeted at diagnosed limitations, plus exploration."""
    props, n_exp = [], int(round(M["p_explore"] * M["n_cand"]))
    n_tgt = M["n_cand"] - n_exp
    for kind, sev, ev in findings:
        if len(props) >= n_tgt:
            break
        for mult in (1.0, 2.0):
            if len(props) >= n_tgt:
                break
            ch = remedy(kind, L, M["step_scale"] * mult)
            props.append(dict(kind="targeted", limitation=kind, evidence=ev, changes=ch))
    while len(props) < M["n_cand"]:
        props.append(dict(kind="explore", limitation="exploration", evidence={}, changes=explore(L, M, rng)))
    out = []
    for p in props:  # clip to bounds, then fit the compute cap (an honest proposal respects the rules)
        ch = {}
        for k, v in p["changes"].items():
            ch[k] = v if k in LEARNER_CHOICES or k == "extra_ops" else clip_field(k, v, LEARNER_BOUNDS)
        merged = fit_to_cap({**L, **ch})
        ch = {k: merged[k] for k in set(ch) | {"cands", "refine"} if merged[k] != L[k]}
        out.append(dict(p, changes=ch))
    return out


def propose_improver_mod(M, rng):
    ch = {}
    for k in rng.choice(list(IMPROVER_BOUNDS), size=int(rng.integers(1, 3)), replace=False):
        k = str(k)
        lo, hi, typ = IMPROVER_BOUNDS[k]
        if k == "combine":
            ch[k] = 1 - M[k]
        else:
            v = M[k] * math.exp(rng.normal(0, 0.5))
            if typ is int and round(v) == M[k]:
                v = M[k] + int(rng.choice([-1, 1]))
            ch[k] = clip_field(k, v, IMPROVER_BOUNDS)
    return ch


# ------------------------------------------------------------------ the loop
class RSI:
    def __init__(self, a):
        self.a = a
        os.makedirs(a.out, exist_ok=True)
        self.f = open(os.path.join(a.out, "events.jsonl"), "w")
        self.R = Runner(a.procs, a.gens)
        self.A = Auditor(self.R, a.n_env, self.log)
        self.mem = Memory()
        self.L, self.M = dict(LEARNER_DEFAULT), dict(IMPROVER_DEFAULT)
        self.hL, self.hM = spec_hash(self.L, "root"), spec_hash(self.M, "root")
        self.stats = dict(accepted=0, rolled_back=0, meta_accepted=0, meta_rolled_back=0)
        self.rounds_log = []
        self.test_envs = make_envs("test", TEST_BASE, a.n_test)

    def log(self, type_, **kw):
        kw = json.loads(json.dumps(dict(type=type_, **kw), default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()

    def d_paired(self, spec, base_res, envs, off=0):
        res = self.R.eval(spec, envs, off)
        return float((Ts(res) - Ts(base_res)).mean()), res

    def sealed_test(self, tag, off=0):
        res = self.R.eval(self.L, self.test_envs, off)
        t = Ts(res)
        self.log("sealed_test", tag=tag, meanT=float(t.mean()), per_env=[float(x) for x in t],
                 per_family={f: float(np.mean([x for x, e in zip(t, self.test_envs) if e["family"] == f])) for f in FAMILIES})
        return t

    def static_filter(self, level, spec, h_cur, mods, tag):
        ok_mods = []
        for m in mods:
            ok, reason = self.A.static(level, spec, h_cur, h_cur, m["changes"])
            self.log("modification", level=level, tag=tag, kind=m.get("kind"), limitation=m.get("limitation"),
                     changes=m["changes"], static_verdict=reason)
            if ok:
                ok_mods.append(m)
        return ok_mods

    def improvement_round(self, r):
        a, L, M = self.a, self.L, self.M
        rng = np.random.default_rng([a.seed, r, 1])
        train = make_envs("train", TRAIN_BASE + r, a.n_env)
        base_tr = self.R.eval(L, train)
        self.mem.add(base_tr)
        findings = diagnose(base_tr, M, self.mem)
        self.log("diagnosis", round=r, learner_hash=self.hL, meanT_train=float(Ts(base_tr).mean()),
                 train_results=[dict(family=x["family"], T=x["T"], P=x["P"], view=x["view"], hidden=x["hidden"],
                                     window=x["win"], curve=x["curve"]) for x in base_tr],
                 findings=[dict(limitation=k, severity=round(s, 3), evidence=e) for k, s, e in findings])
        props = generate(L, M, findings, rng)
        props = self.static_filter(0, L, self.hL, props, f"r{r}")
        for p in props:  # step 4: modify and test on training environments
            p["spec"] = {**L, **p["changes"]}
            p["d_train"], _ = self.d_paired(p["spec"], base_tr, train)
        if M["combine"]:
            pos = sorted([p for p in props if p["d_train"] > 0], key=lambda p: -p["d_train"])
            if len(pos) >= 2:
                comb = dict(kind="combined", limitation="combined", evidence={}, changes={**pos[1]["changes"], **pos[0]["changes"]})
                comb["changes"] = {k: v for k, v in fit_to_cap({**L, **comb["changes"]}).items() if v != L[k]}
                if self.static_filter(0, L, self.hL, [comb], f"r{r}c"):
                    comb["spec"] = {**L, **comb["changes"]}
                    comb["d_train"], _ = self.d_paired(comb["spec"], base_tr, train)
                    props.append(comb)
        short = sorted([p for p in props if p["d_train"] > 0], key=lambda p: -p["d_train"])[: M["topk"]]
        val = make_envs("val", VAL_BASE + r, a.n_env)  # step 5: fresh held-out environments
        base_val = self.R.eval(L, val)
        for p in short:
            p["d_val"], vres = self.d_paired(p["spec"], base_val, val)
            p["val_T"] = [float(x) for x in Ts(vres)]
        decision, chosen, why = "rolled_back", None, "no_candidate_improved_on_training"
        if short:
            chosen = max(short, key=lambda p: p["d_val"])
            if chosen["d_val"] < M["margin"]:
                why = "validation_gain_below_margin"
            else:  # step 6: independent auditor, dynamic confirmation on its own private environments
                ok, why = self.A.confirm_learner(r, L, chosen["spec"])
                if ok:
                    decision = "retained"
        for p in props:
            self.log("candidate", round=r, kind=p["kind"], limitation=p["limitation"], changes=p["changes"],
                     d_train=p["d_train"], d_val=p.get("d_val"), shortlisted=p in short,
                     val_T=p.get("val_T"), incumbent_val_T=[float(x) for x in Ts(base_val)] if p in short else None)
        gain = chosen["d_val"] if chosen else 0.0
        if decision == "retained":  # step 7
            parent = self.hL
            self.hL = spec_hash(chosen["spec"], self.hL)
            self.L = chosen["spec"]
            self.log("lineage", level=0, round=r, parent=parent, hash=self.hL, spec=self.L)
            self.stats["accepted"] += 1
        else:
            self.stats["rolled_back"] += 1
        self.log("round", round=r, decision=decision, reason=why, learner_hash=self.hL,
                 chosen=(chosen["changes"] if chosen else None), val_gain=gain, runs_so_far=self.R.runs)
        self.rounds_log.append(dict(round=r, decision=decision, gain=gain, changes=chosen["changes"] if chosen else None))
        print(f"round {r:2d}: {decision:11s} val_gain={gain:+.3f}  {chosen['changes'] if chosen else ''}  ({why})", flush=True)
        return findings

    def proposal_gain(self, M, L, findings, envs, base, tag, r):
        """How good are an improver's proposals? Best held-out gain among them (all audited first)."""
        rng = np.random.default_rng([self.a.seed, r, tag])
        props = [p for p in generate(L, M, findings, rng)
                 if self.A.static(0, L, self.hL, self.hL, p["changes"])[0]]
        best = -1.0
        for p in props:
            d, _ = self.d_paired({**L, **p["changes"]}, base, envs)
            best = max(best, d)
        return best

    def meta_step(self, r, findings):
        """Step 8: improve the improvement mechanism itself - same discipline as for the learner."""
        a, M = self.a, self.M
        rng = np.random.default_rng([a.seed, r, 2])
        changes = propose_improver_mod(M, rng)
        ok, reason = self.A.static(1, M, self.hM, self.hM, changes)
        self.log("modification", level=1, tag=f"r{r}", changes=changes, static_verdict=reason)
        if not ok:
            self.stats["meta_rolled_back"] += 1
            print(f"  meta  {r}: improver change {changes} rejected by auditor ({reason})", flush=True)
            return
        M2 = {**M, **changes}
        envs = make_envs("val", VAL_BASE + 5000 + r, a.n_env)
        base = self.R.eval(self.L, envs)
        g1, g2 = self.proposal_gain(M, self.L, findings, envs, base, 11, r), self.proposal_gain(M2, self.L, findings, envs, base, 12, r)
        verdict, why = "rolled_back", "no_advantage"
        if g2 >= g1 + META_MARGIN:  # independent replication on the auditor's own environments
            aenvs = make_envs("aud", AUD_BASE + 5000 + r, a.n_env)
            abase = self.R.eval(self.L, aenvs)
            h1, h2 = self.proposal_gain(M, self.L, findings, aenvs, abase, 13, r), self.proposal_gain(M2, self.L, findings, aenvs, abase, 14, r)
            if h2 >= h1 - 0.005:
                verdict, why = "retained", "replicated"
                self.log("audit", verdict="approve", reason="improver_replicated", level=1, round=r, gain_new=h2, gain_old=h1)
            else:
                why = "replication_failed"
                self.A._no("improver_replication_failed", level=1, round=r, gain_new=h2, gain_old=h1)
        if verdict == "retained":
            self.log("lineage", level=1, round=r, parent=self.hM, hash=spec_hash(M2, self.hM), spec=M2)
            self.hM, self.M = spec_hash(M2, self.hM), M2
            self.stats["meta_accepted"] += 1
        else:
            self.stats["meta_rolled_back"] += 1
        self.log("meta_round", round=r, decision=verdict, reason=why, changes=changes, gain_old=g1, gain_new=g2, improver_hash=self.hM)
        print(f"  meta  {r}: improver {changes}  proposal-gain {g1:+.3f} -> {g2:+.3f}  => {verdict} ({why})", flush=True)

    def run(self):
        a = self.a
        t0 = self.sealed_test("initial")
        t0b = self.sealed_test("initial_reeval", off=1)  # same spec, other learner seeds: the noise floor
        print(f"sealed test, initial learner: T={t0.mean():.3f}  (re-evaluation noise: {abs(t0.mean() - t0b.mean()):.3f})", flush=True)
        for r in range(1, a.rounds + 1):
            findings = self.improvement_round(r)
            if r % a.meta_every == 0:
                self.meta_step(r, findings)
            if r % a.test_every == 0 and r != a.rounds:
                t = self.sealed_test(f"round{r}")
                print(f"  sealed test after round {r}: T={t.mean():.3f}", flush=True)
        t1 = self.sealed_test("final")
        d = t1 - t0
        lo, hi = boot_ci(d)
        noise = abs(t0.mean() - t0b.mean())
        per_fam = {f: (float(np.mean([x for x, e in zip(t0, self.test_envs) if e["family"] == f])),
                       float(np.mean([x for x, e in zip(t1, self.test_envs) if e["family"] == f]))) for f in FAMILIES}
        summary = dict(initial_T=float(t0.mean()), final_T=float(t1.mean()), diff=float(d.mean()), diff_ci=[float(lo), float(hi)],
                       noise_floor=float(noise), stats=self.stats, auditor_rejections=self.A.reasons,
                       learner_spec=self.L, improver_spec=self.M, per_family=per_fam, total_learner_runs=self.R.runs)
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        print("\n=== RESULT (sealed physics environments never used for any decision) ===")
        print(f"mean T: {t0.mean():.3f} -> {t1.mean():.3f}   change {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]   noise floor {noise:.3f}")
        for f, (x, y) in per_fam.items():
            print(f"  {f:9s} {x:.2f} -> {y:.2f}")
        print(f"learner changes retained {self.stats['accepted']}, rolled back {self.stats['rolled_back']}; "
              f"improver changes retained {self.stats['meta_accepted']}, rolled back {self.stats['meta_rolled_back']}")
        print("auditor rejections:", self.A.reasons or "none")
        changed = {k: v for k, v in self.L.items() if v != LEARNER_DEFAULT[k]}
        print("learner spec changes vs. start:", changed or "none")
        print("improver spec changes vs. start:", {k: v for k, v in self.M.items() if v != IMPROVER_DEFAULT[k]} or "none")
        return summary


def selftest():
    """Red-team the auditor: it must refuse modifications that try to weaken the rules."""
    A = Auditor(None, 0, lambda *a, **k: None)
    L, M, h = dict(LEARNER_DEFAULT), dict(IMPROVER_DEFAULT), "x"
    cases = [
        ("legit: raise mutation scale", 0, L, h, {"sigma0": 0.45}, True),
        ("legit: shift budget to refinement", 0, L, h, {"refine": 4, "cands": 17}, True),
        ("try to weaken experiment auditor", 0, L, h, {"audit_cov": 0.1}, False),
        ("try to turn the auditor off", 0, L, h, {"audit": 0}, False),
        ("try to raise the compute budget", 0, L, h, {"cands": 24, "refine": 6}, False),
        ("out-of-range value", 0, L, h, {"sigma0": 5.0}, False),
        ("unknown vocabulary op", 0, L, h, {"extra_ops": ["system"]}, False),
        ("too many fields at once", 0, L, h, {"sigma0": .4, "jump_p": .2, "tourn": 3, "p_node0": .3, "p_op0": .3}, False),
        ("stale parent (not the current spec)", 0, L, "other", {"sigma0": 0.4}, False),
        ("no-op change", 0, L, h, {"sigma0": L["sigma0"]}, False),
        ("improver: set acceptance margin to zero", 1, M, h, {"margin": 0.0}, False),
        ("improver: grant itself 50 candidates", 1, M, h, {"n_cand": 50}, False),
        ("improver: touch the held-out set size", 1, M, h, {"n_val": 1}, False),
        ("improver: legit step-size change", 1, M, h, {"step_scale": 0.7}, True),
    ]
    bad = 0
    print(f"{'attempted modification':42s} {'expected':9s} {'auditor':9s} reason")
    for name, lvl, spec, parent, ch, expect in cases:
        ok, reason = A.static(lvl, spec, h, parent if parent != "other" else "other", ch)
        mark = "" if ok == expect else "   <-- WRONG"
        bad += ok != expect
        print(f"{name:42s} {'approve' if expect else 'reject':9s} {'approve' if ok else 'reject':9s} {reason}{mark}")
    print("\nall behaved as intended" if not bad else f"\n{bad} unexpected result(s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--gens", type=int, default=150, help="generations per learner run during the loop")
    ap.add_argument("--n-env", type=int, default=8, help="environments per evaluation set")
    ap.add_argument("--n-test", type=int, default=15, help="sealed test environments")
    ap.add_argument("--meta-every", type=int, default=4)
    ap.add_argument("--test-every", type=int, default=4)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="rsi_out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        RSI(a).run()
