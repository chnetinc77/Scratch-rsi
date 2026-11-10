"""
rsi_evolve.py - Agent A becomes a self-modifying system whose improver is itself modifiable.
Needs rsi_physics.py and rsi_loop.py (environments) in the same folder.

WHAT IS EXECUTABLE AND EDITABLE (programs in a small safe language, not just numbers)
  learner procedures   wstep (the weight-mutation operator), sigma_mult / pnode_mult / pconn_mult /
                       pset_mult (mutation schedules as functions of search state), tourn (selection),
                       refine (effort schedule)   + a handful of numeric parameters
  improver procedures  focus (which procedure to edit), etype (which kind of edit), n_edits, step,
                       parent_pick (which archived version to build on)
Both are expression trees in one language and are changed by the SAME edit operators. So the improver
can be edited by the improver: that is the meta-level. Nothing hand-written says what to change; the
seed improver is uninformed. Anything better has to be discovered, e.g. learning to use the knowledge
table of which edits worked before.

SAFETY / IMMUTABILITY (enforced by construction, not by trust)
  * programs are pure arithmetic trees: no I/O, no loops, no calls, no access to evaluation code
  * the language, edit operators, auditor, environments, sealed test and archive writer are ordinary
    code that no program can reach; their source hashes are checked every generation
  * hard limits on depth, size, constants; outputs clipped; compute capped per run (max_evals)
  * every candidate is audited statically; survivors are re-checked on private environments

LOOP (every learner generation)   pick parent from archive -> diagnose -> improver proposes edits
(hypotheses) -> static audit -> test on training envs -> held-out validation -> private confirmation
-> retain in archive or roll back -> update knowledge.   Every few generations the same machinery is
turned on the improver: propose an edit to the improver, compare old vs new improver head-to-head
(quality = gain of the proposals it generates on fresh held-out envs), replicate on the auditor's
envs, retain or roll back.   State is saved after every step; the run is resumable.

Usage:
  python3 rsi_evolve.py --selftest
  python3 rsi_evolve.py --procs 4 --hours 9            # the overnight run (resumes automatically)
  python3 rsi_evolve.py --report                       # what happened so far
  python3 rsi_evolve.py --compare --procs 4            # evolved improver vs original, fresh problems
"""
import argparse, copy, hashlib, json, math, multiprocessing as mp, os, sys, time
import numpy as np
import rsi_physics as rp
from rsi_loop import make_envs, FAMILIES, TRUE_OF, boot_ci, TRAIN_BASE, VAL_BASE, AUD_BASE, TEST_BASE

# ====================================================================== the safe language
UN = ("abs", "neg", "sq", "sqrt", "log", "exp", "tanh")
BIN = ("add", "sub", "mul", "div", "min", "max")
MAX_DEPTH, MAX_NODES, CONST_LIM = 6, 40, 10.0


def _san(x):
    if x != x:
        return 0.0
    return -1e6 if x < -1e6 else (1e6 if x > 1e6 else x)


def ev(t, env):
    if not isinstance(t, list):
        return float(t)
    op = t[0]
    if op == "var":
        return env[t[1]]
    if op == "if":
        return ev(t[2], env) if ev(t[1], env) > 0 else ev(t[3], env)
    a = ev(t[1], env)
    if op in UN:
        r = (abs(a) if op == "abs" else -a if op == "neg" else a * a if op == "sq" else math.sqrt(abs(a))
             if op == "sqrt" else math.log(abs(a) + 1e-6) if op == "log" else math.exp(min(max(a, -20.0), 20.0))
             if op == "exp" else math.tanh(a))
        return _san(r)
    b = ev(t[2], env)
    if op == "add": r = a + b
    elif op == "sub": r = a - b
    elif op == "mul": r = a * b
    elif op == "div": r = a / (b if abs(b) > 1e-6 else (1e-6 if b >= 0 else -1e-6))
    elif op == "min": r = min(a, b)
    else: r = max(a, b)
    return _san(r)


def check(t, allowed, depth=0, count=None):
    """Structural validation. Returns (ok, reason)."""
    count = count if count is not None else [0]
    count[0] += 1
    if count[0] > MAX_NODES:
        return False, "too_many_nodes"
    if depth > MAX_DEPTH:
        return False, "too_deep"
    if isinstance(t, bool):
        return False, "bad_leaf"
    if isinstance(t, (int, float)):
        return (True, "ok") if math.isfinite(t) and abs(t) <= CONST_LIM else (False, "bad_constant")
    if not isinstance(t, list) or not t or not isinstance(t[0], str):
        return False, "malformed"
    op = t[0]
    if op == "var":
        return (True, "ok") if len(t) == 2 and t[1] in allowed else (False, "forbidden_variable")
    arity = 1 if op in UN else 2 if op in BIN else 3 if op == "if" else None
    if arity is None:
        return False, "unknown_operation"
    if len(t) != arity + 1:
        return False, "bad_arity"
    for c in t[1:]:
        ok, why = check(c, allowed, depth + 1, count)
        if not ok:
            return False, why
    return True, "ok"


def make_fn(tree, lo, hi):
    def f(env):
        try:
            v = ev(tree, env)
        except Exception:
            v = 0.0
        return min(max(_san(v), lo), hi)
    return f


def show(t):
    if not isinstance(t, list):
        return f"{t:.3g}"
    op = t[0]
    if op == "var":
        return t[1]
    if op in BIN:
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}.get(op)
        return f"({show(t[1])} {sym} {show(t[2])})" if sym else f"{op}({show(t[1])}, {show(t[2])})"
    if op == "if":
        return f"({show(t[2])} if {show(t[1])}>0 else {show(t[3])})"
    return f"{op}({show(t[1])})"


# ====================================================================== program spaces
FEAT = ["gen", "stag", "fit", "spread", "cx"]
LEARNER_PROCS = {
    "wstep": (["w", "scale", "z", "gen", "stag"], -1000.0, 1000.0),
    "sigma_mult": (FEAT, 0.2, 5.0), "pnode_mult": (FEAT, 0.2, 5.0), "pconn_mult": (FEAT, 0.2, 5.0),
    "pset_mult": (FEAT, 0.2, 5.0), "tourn": (FEAT, 1.0, 5.0), "refine": (FEAT, 0.0, 6.0)}
IMPROVER_PROCS = {
    "focus": (["pid", "k_mean", "k_n", "k_succ", "weak", "slow"], -10.0, 10.0),
    "etype": (["eid", "k_mean", "k_n", "k_succ", "weak", "slow"], -10.0, 10.0),
    "n_edits": (["weak", "slow", "k_all", "n_total"], 1.0, 3.0),
    "step": (["weak", "slow", "k_all", "n_total"], 0.05, 1.5),
    "parent_pick": (["score", "children", "child_gain", "age"], -10.0, 10.0)}
PARAM_BOUNDS = {
    "sigma0": (0.05, 1.0, float), "p_conn0": (0.02, 0.5, float), "p_node0": (0.02, 0.5, float),
    "p_op0": (0.05, 0.6, float), "p_space": (0.01, 0.2, float), "switch_mult": (1, 8, int),
    "weight_p": (0.1, 0.8, float), "jump_p": (0.0, 0.3, float), "jump_scale": (2.0, 10.0, float),
    "init_scale": (0.3, 2.0, float), "meta_p": (0.0, 0.6, float), "protect": (0, 150, int),
    "parsimony": (0.0, 0.01, float)}
FIXED_PARAMS = {"cands": 20, "pop": 10, "tourn": 2, "selection": "tournament", "extra_ops": []}
ETYPES = ("const", "op_swap", "subtree", "wrap", "delete")
GENS_CAP = 110  # evaluations per generation a learner may use (the baseline learner uses ~75-90)

SEED_LEARNER = {
    "params": {**{k: (list(v) if k == "extra_ops" else v) for k, v in rp.DEFAULT_ALG.items()
                  if k not in PARAM_BOUNDS and k not in FIXED_PARAMS},
               **{k: rp.DEFAULT_ALG[k] for k in PARAM_BOUNDS if k in rp.DEFAULT_ALG}, "protect": 100,
               "parsimony": 0.0, **FIXED_PARAMS},
    "procs": {"wstep": ["mul", ["mul", ["var", "scale"], ["add", ["abs", ["var", "w"]], 0.5]], ["var", "z"]],
              "sigma_mult": 1.0, "pnode_mult": 1.0, "pconn_mult": 1.0, "pset_mult": 1.0, "tourn": 2.0, "refine": 3.0}}
# The seed improver is UNINFORMED: every coefficient on the evidence features is zero, so it edits at
# random. The zero coefficients are dormant slots that edits can switch on (a design choice that makes the
# search space learnable); which feature to use, with which sign and strength, is left to be discovered.
SEED_IMPROVER = {"procs": {
    "focus": ["add", ["mul", ["var", "k_mean"], 0.0], ["mul", ["var", "k_n"], 0.0]],
    "etype": ["add", ["mul", ["var", "k_mean"], 0.0], ["mul", ["var", "k_succ"], 0.0]],
    "n_edits": ["add", 1.0, ["mul", ["var", "weak"], 0.0]],
    "step": ["add", 0.4, ["mul", ["var", "slow"], 0.0]],
    "parent_pick": ["mul", ["var", "score"], 5.0]}}


def phash(prog):
    return hashlib.sha256(json.dumps(prog, sort_keys=True).encode()).hexdigest()[:12]


# ====================================================================== edit operators (immutable code)
def paths(t, p=()):
    yield p
    if isinstance(t, list) and t[0] != "var":
        for i in range(1, len(t)):
            yield from paths(t[i], p + (i,))


def get(t, p):
    for i in p:
        t = t[i]
    return t


def put(t, p, new):
    if not p:
        return new
    g = get(t, p[:-1])
    g[p[-1]] = new
    return t


def rand_tree(rng, vars_, depth):
    r = rng.random()
    if depth <= 0 or r < 0.35:
        return ["var", str(rng.choice(vars_))] if rng.random() < 0.5 else float(np.clip(round(rng.normal(0, 1.5), 3), -CONST_LIM, CONST_LIM))
    if r < 0.55:
        return [str(rng.choice(UN)), rand_tree(rng, vars_, depth - 1)]
    if r < 0.95:
        return [str(rng.choice(BIN)), rand_tree(rng, vars_, depth - 1), rand_tree(rng, vars_, depth - 1)]
    return ["if", rand_tree(rng, vars_, depth - 1), rand_tree(rng, vars_, depth - 1), rand_tree(rng, vars_, depth - 1)]


def edit_tree(rng, tree, vars_, etype, step):
    t = copy.deepcopy(tree)
    ps = list(paths(t))
    if etype == "const":
        leaves = [p for p in ps if isinstance(get(t, p), (int, float))]
        if not leaves:
            leaves = [p for p in ps if isinstance(get(t, p), list) and get(t, p)[0] == "var"]
        p = leaves[int(rng.integers(len(leaves)))]
        v = get(t, p)
        if isinstance(v, list):
            nv = float(np.clip(rng.normal(0, 1.0), -CONST_LIM, CONST_LIM))
        else:
            nv = v * math.exp(rng.normal(0, step)) if abs(v) > 0.1 else v + rng.normal(0, 2 * step)
        return put(t, p, float(np.clip(nv, -CONST_LIM, CONST_LIM)))
    if etype == "op_swap":
        ops = [p for p in ps if isinstance(get(t, p), list) and get(t, p)[0] in UN + BIN]
        if not ops:
            return None
        p = ops[int(rng.integers(len(ops)))]
        node = get(t, p)
        fam = UN if node[0] in UN else BIN
        choices = [o for o in fam if o != node[0]]
        node[0] = str(choices[int(rng.integers(len(choices)))])
        return t
    if etype == "subtree":
        p = ps[int(rng.integers(len(ps)))]
        return put(t, p, rand_tree(rng, vars_, 2))
    if etype == "wrap":
        p = ps[int(rng.integers(len(ps)))]
        node = get(t, p)
        leaf = ["var", str(rng.choice(vars_))] if rng.random() < 0.5 else float(np.clip(round(rng.normal(0, 1.0), 3), -CONST_LIM, CONST_LIM))
        new = [str(rng.choice(BIN)), node, leaf] if rng.random() < 0.7 else [str(rng.choice(UN)), node]
        return put(t, p, new)
    if etype == "delete":
        ops = [p for p in ps if isinstance(get(t, p), list) and get(t, p)[0] in UN + BIN + ("if",)]
        if not ops:
            return None
        p = ops[int(rng.integers(len(ops)))]
        node = get(t, p)
        return put(t, p, node[int(rng.integers(1, len(node)))])
    return None


def edit_params(rng, params, step):
    pr = dict(params)
    k = list(PARAM_BOUNDS)[int(rng.integers(len(PARAM_BOUNDS)))]
    lo, hi, typ = PARAM_BOUNDS[k]
    v = pr[k] * math.exp(rng.normal(0, step)) if pr[k] != 0 else rng.uniform(0, hi * 0.2)
    v = min(max(v, lo), hi)
    if typ is int:
        v = int(round(v))
        if v == pr[k]:
            v = int(min(max(pr[k] + int(rng.choice([-1, 1])), lo), hi))
    pr[k] = typ(v) if typ is float else v
    return pr, k


# ====================================================================== static auditor (immutable)
def static_check(level, prog):
    procs = LEARNER_PROCS if level == "L" else IMPROVER_PROCS
    try:
        if level == "L":
            if set(prog) != {"params", "procs"}:
                return False, "unknown_section"
            P = prog["params"]
            if set(P) != set(SEED_LEARNER["params"]):
                return False, "params_schema"
            for k, (lo, hi, typ) in PARAM_BOUNDS.items():
                if isinstance(P[k], bool) or not isinstance(P[k], (int, float)) or not (lo <= P[k] <= hi):
                    return False, f"param_out_of_bounds:{k}"
                if typ is int and int(P[k]) != P[k]:
                    return False, f"param_type:{k}"
            for k, v in FIXED_PARAMS.items():
                if P[k] != v:
                    return False, f"protected_param:{k}"
        elif set(prog) != {"procs"}:
            return False, "unknown_section"
        if set(prog["procs"]) != set(procs):
            return False, "procedure_set_changed"
        for name, (vars_, lo, hi) in procs.items():
            ok, why = check(prog["procs"][name], vars_)
            if not ok:
                return False, f"{name}:{why}"
            probe = {v: 0.37 for v in vars_}
            if not math.isfinite(make_fn(prog["procs"][name], lo, hi)(probe)):
                return False, f"{name}:nonfinite"
    except Exception:
        return False, "malformed_program"
    return True, "ok"


# ====================================================================== knowledge and proposals
class Knowledge:
    """Evidence about which kinds of edit helped (the agent's own experimental record)."""

    def __init__(self):
        self.t = {}

    def key(self, lv, proc, et):
        return f"{lv}:{proc}:{et}"

    def update(self, lv, proc, et, gain):
        e = self.t.setdefault(self.key(lv, proc, et), dict(n=0, s=0.0, w=0))
        e["n"] += 1
        e["s"] += float(gain)
        e["w"] += 1 if gain > 0 else 0

    def get(self, lv, proc, et):
        e = self.t.get(self.key(lv, proc, et), dict(n=0, s=0.0, w=0))
        return dict(k_mean=e["s"] / (e["n"] + 1) / 0.02, k_n=e["n"] / 10.0, k_succ=(e["w"] + 1) / (e["n"] + 2))

    def proc_stats(self, lv, proc):
        es = [self.get(lv, proc, et) for et in ETYPES]
        return {k: float(np.mean([e[k] for e in es])) for k in ("k_mean", "k_n", "k_succ")}

    def summary(self, lv):
        es = [e for k, e in self.t.items() if k.startswith(lv + ":")]
        n = sum(e["n"] for e in es)
        return (sum(e["s"] for e in es) / (n + 1)), n / 100.0


def softmax_pick(logits, rng):
    z = np.array(logits, dtype=float)
    p = np.exp(z - z.max())
    p /= p.sum()
    return int(min(np.searchsorted(np.cumsum(p), rng.random()), len(p) - 1))


def compile_improver(prog):
    return {n: make_fn(prog["procs"][n], lo, hi) for n, (v, lo, hi) in IMPROVER_PROCS.items()}


def propose_programs(level, base, I, know, diag, rng, m):
    """The improver in action: its own procedures decide what to edit and how."""
    names = (list(LEARNER_PROCS) + ["params"]) if level == "L" else list(IMPROVER_PROCS)
    vars_of = (lambda n: LEARNER_PROCS[n][0]) if level == "L" else (lambda n: IMPROVER_PROCS[n][0])
    out = []
    for _ in range(m):
        k_all, n_tot = know.summary(level)
        gctx = dict(weak=diag["weak"], slow=diag["slow"], k_all=k_all, n_total=n_tot)
        n_ed = int(round(I["n_edits"](gctx)))
        prog, edits = copy.deepcopy(base), []
        for _ in range(n_ed):
            for _attempt in range(4):  # an edit type may not apply to this tree; try again
                lg = [I["focus"](dict(pid=j / max(1, len(names) - 1), weak=diag["weak"], slow=diag["slow"],
                                      **know.proc_stats(level, nm))) for j, nm in enumerate(names)]
                pr = names[softmax_pick(lg, rng)]
                step = I["step"](gctx)
                if pr == "params":
                    prog["params"], k = edit_params(rng, prog["params"], step)
                    edits.append(dict(proc="params", etype="param", detail=k))
                    break
                le = [I["etype"](dict(eid=j / (len(ETYPES) - 1), weak=diag["weak"], slow=diag["slow"],
                                      **know.get(level, pr, et))) for j, et in enumerate(ETYPES)]
                et = ETYPES[softmax_pick(le, rng)]
                new = edit_tree(rng, prog["procs"][pr], vars_of(pr), et, step)
                if new is None:
                    continue
                prog["procs"][pr] = new
                edits.append(dict(proc=pr, etype=et, detail=show(new)[:80]))
                break
        if edits and phash(prog) != phash(base):
            out.append(dict(program=prog, edits=edits))
    return out


# ====================================================================== evaluation machinery
def _worker(task):
    env, prog, gens, off, max_evals = task
    P = prog["params"]
    alg = {k: P[k] for k in rp.DEFAULT_ALG}
    alg["extra_ops"] = tuple(P["extra_ops"])
    hooks = rp.Hooks({n: make_fn(prog["procs"][n], lo, hi) for n, (v, lo, hi) in LEARNER_PROCS.items()})
    log = rp.run(env["family"], 1, 1.0, P["cands"], gens, env["seed"] + off, pop=P["pop"], refine=3, choose=1,
                 audit=4, audit_cov=0.8, spaces=1, protect=int(P["protect"]), parsimony=P["parsimony"],
                 alg=alg, params=env["params"], hooks=hooks, max_evals=max_evals)
    fin = log[-1]
    idx = [min(len(log) - 1, int(q * (len(log) - 1))) for q in (0.2, 0.4, 0.6, 0.8, 1.0)]
    cerr = None
    if env["family"] in TRUE_OF:
        tv = env["params"][TRUE_OF[env["family"]]]
        cerr = abs(fin["const_est"] - tv) / tv
    return dict(family=env["family"], T=fin["T"], P=fin["P"], win=fin["win_w"], view=fin["space"],
                hidden=fin["hidden"], curve=[log[i]["T"] for i in idx], cerr=cerr, evals=fin["evals"])


class Runner:
    def __init__(self, procs, gens, cache_path):
        self.gens, self.path, self.cache, self.runs = gens, cache_path, {}, 0
        if os.path.exists(cache_path):
            for line in open(cache_path):
                try:
                    d = json.loads(line)
                    self.cache[d["k"]] = d["r"]
                except Exception:
                    pass
        self.f = open(cache_path, "a")
        self.pool = mp.Pool(procs, maxtasksperchild=40) if procs > 1 else None

    def eval(self, prog, envs, off=0):
        key = hashlib.sha256(json.dumps([prog, [e["id"] for e in envs], self.gens, off], sort_keys=True).encode()).hexdigest()
        if key not in self.cache:
            tasks = [(e, prog, self.gens, off, GENS_CAP * self.gens) for e in envs]
            res = self.pool.map(_worker, tasks) if self.pool else [_worker(t) for t in tasks]
            self.cache[key] = res
            self.f.write(json.dumps(dict(k=key, r=res)) + "\n")
            self.f.flush()
            self.runs += len(tasks)
        return self.cache[key]


def Ts(res):
    return np.array([r["T"] for r in res])


def source_hash():
    h = hashlib.sha256()
    for fn in ("rsi_physics.py", "rsi_loop.py", os.path.abspath(__file__)):
        h.update(open(fn, "rb").read())
    return h.hexdigest()[:16]


# ====================================================================== the experiment
class Evolver:
    MARGIN, META_MARGIN = 0.01, 0.02

    def __init__(self, a):
        self.a = a
        os.makedirs(os.path.join(a.out, "agents"), exist_ok=True)
        self.statef, self.evf = os.path.join(a.out, "state.json"), os.path.join(a.out, "events.jsonl")
        self.R = Runner(a.procs, a.gens, os.path.join(a.out, "evalcache.jsonl"))
        self.src = source_hash()
        self.test_envs = make_envs("test", TEST_BASE, a.n_test)
        if os.path.exists(self.statef) and not a.fresh:
            S = json.load(open(self.statef))
            self.know, self.nodes, self.imps = Knowledge(), S["nodes"], S["imps"]
            self.know.t = S["know"]
            self.gen, self.metagen, self.champ, self.imp = S["gen"], S["metagen"], S["champ"], S["imp"]
            self.stats, self.init_test, self.src0 = S["stats"], S["init_test"], S["src"]
            self.log("resume", gen=self.gen, metagen=self.metagen)
            print(f"resuming at generation {self.gen}, meta-generation {self.metagen}", flush=True)
        else:
            if os.path.exists(self.evf):
                os.remove(self.evf)
            self.know, self.gen, self.metagen, self.src0 = Knowledge(), 0, 0, self.src
            h = phash(SEED_LEARNER)
            self.nodes = {h: dict(prog=SEED_LEARNER, parent=None, gen=0, cum=0.0, kids=[], gains=[])}
            hi = phash(SEED_IMPROVER)
            self.imps = {hi: dict(prog=SEED_IMPROVER, parent=None, metagen=0, q=None)}
            self.champ, self.imp = h, hi
            self.stats = dict(retained=0, rolled_back=0, meta_retained=0, meta_rolled_back=0, rejections={})
            t0 = Ts(self.R.eval(SEED_LEARNER, self.test_envs))
            t0b = Ts(self.R.eval(SEED_LEARNER, self.test_envs, 1))
            self.init_test = dict(T=[float(x) for x in t0], noise=float(abs(t0.mean() - t0b.mean())))
            self.log("init", source_hash=self.src, seed_learner=h, seed_improver=hi, sealed=self.init_test)
            print(f"sealed test, seed learner: T={t0.mean():.3f} (re-evaluation noise {self.init_test['noise']:.3f})", flush=True)
            self.save()

    # ---- persistence
    def log(self, type_, **kw):
        s = json.dumps(dict(type=type_, **kw), default=lambda o: o.item() if hasattr(o, "item") else str(o))
        with open(self.evf, "a") as f:
            f.write(s + "\n")

    def save(self):
        S = dict(nodes=self.nodes, imps=self.imps, know=self.know.t, gen=self.gen, metagen=self.metagen,
                 champ=self.champ, imp=self.imp, stats=self.stats, init_test=self.init_test, src=self.src0)
        tmp = self.statef + ".tmp"
        json.dump(S, open(tmp, "w"))
        os.replace(tmp, self.statef)

    def reject(self, reason):
        self.stats["rejections"][reason] = self.stats["rejections"].get(reason, 0) + 1

    def integrity(self):
        if source_hash() != self.src0:
            raise SystemExit("IMMUTABLE CODE CHANGED on disk - refusing to continue (source hash mismatch)")

    # ---- helpers
    def diag(self, res):
        return dict(weak=float(1 - Ts(res).mean()), slow=float(np.mean([r["curve"][-1] - r["curve"][-3] for r in res])))

    def d_paired(self, prog, base, envs):
        res = self.R.eval(prog, envs)
        return float((Ts(res) - Ts(base)).mean()), res

    def pick_parent(self, rng):
        I = compile_improver(self.imps[self.imp]["prog"])
        ids = list(self.nodes)
        champ_cum = self.nodes[self.champ]["cum"]
        lg = []
        for i in ids:
            n = self.nodes[i]
            lg.append(I["parent_pick"](dict(score=n["cum"] - champ_cum, children=len(n["kids"]) / 10.0,
                                            child_gain=float(np.mean(n["gains"])) if n["gains"] else 0.0,
                                            age=(self.gen - n["gen"]) / 50.0)))
        return ids[softmax_pick(lg, rng)]

    def confirm(self, tag, parent_prog, cand_prog):
        envs = make_envs("aud", AUD_BASE + tag, self.a.n_env)
        d = Ts(self.R.eval(cand_prog, envs)) - Ts(self.R.eval(parent_prog, envs))
        fam = [float(np.mean([x for x, e in zip(d, envs) if e["family"] == f])) for f in set(e["family"] for e in envs)]
        info = dict(tag=tag, d_conf=float(d.mean()), worst_family=min(fam))
        if d.mean() < 0.0:
            return False, "confirm_regression", info
        if min(fam) < -0.25:
            return False, "confirm_family_collapse", info
        return True, "confirmed", info

    def sealed(self, prog, tag):
        t = Ts(self.R.eval(prog, self.test_envs))
        self.log("sealed_test", tag=tag, gen=self.gen, meanT=float(t.mean()), per_env=[float(x) for x in t])
        return t

    # ---- one learner generation
    def learner_generation(self):
        a = self.a
        self.integrity()
        self.gen += 1
        g = self.gen
        rng = np.random.default_rng([a.seed, g, 1])
        pid = self.pick_parent(rng)
        parent = self.nodes[pid]
        I = compile_improver(self.imps[self.imp]["prog"])
        train = make_envs("train", TRAIN_BASE + g, a.n_env)
        base_tr = self.R.eval(parent["prog"], train)
        dg = self.diag(base_tr)
        raw = propose_programs("L", parent["prog"], I, self.know, dg, rng, a.m)
        props = []
        for p in raw:
            ok, why = static_check("L", p["program"])
            hid = phash(p["program"])
            pred = float(np.mean([self.know.get("L", e["proc"], e["etype"])["k_mean"] for e in p["edits"]]))
            self.log("hypothesis", gen=g, id=hid, parent=pid, improver=self.imp, edits=p["edits"], predicted_gain=pred,
                     statement="these edits raise held-out score", static_verdict=why)
            if not ok:
                self.reject("static:" + why)
                continue
            p.update(id=hid, pred=pred)
            p["d_train"], _ = self.d_paired(p["program"], base_tr, train)
            props.append(p)
        short = sorted([p for p in props if p["d_train"] > 0], key=lambda p: -p["d_train"])[:2]
        val = make_envs("val", VAL_BASE + g, a.n_env)
        base_val = self.R.eval(parent["prog"], val)
        for p in short:
            p["d_val"], _ = self.d_paired(p["program"], base_val, val)
        decision, chosen, why, info = "rolled_back", None, "nothing_improved_on_training", {}
        if short:
            chosen = max(short, key=lambda p: p["d_val"])
            if chosen["d_val"] < self.MARGIN:
                why = "validation_gain_below_margin"
            else:
                ok, why, info = self.confirm(g, parent["prog"], chosen["program"])
                if ok:
                    decision = "retained"
        for p in props:  # update knowledge with the evidence (validated gain when available)
            gain = p.get("d_val", p["d_train"])
            for e in p["edits"]:
                self.know.update("L", e["proc"], e["etype"], gain)
            parent["kids"].append(p["id"])
            parent["gains"].append(gain)
            outcome = "supported" if (chosen is p and decision == "retained") else "refuted" if gain <= 0 else "inconclusive"
            self.log("experiment", gen=g, id=p["id"], parent=pid, d_train=p["d_train"], d_val=p.get("d_val"),
                     predicted=p["pred"], outcome=outcome)
        if decision == "retained":
            cid = chosen["id"]
            self.nodes[cid] = dict(prog=chosen["program"], parent=pid, gen=g, cum=parent["cum"] + info["d_conf"], kids=[], gains=[])
            self.stats["retained"] += 1
            if pid == self.champ:
                self.champ = cid
            else:  # head-to-head against the current champion on fresh private environments
                ce = make_envs("aud", AUD_BASE + 7000 + g, a.n_env)
                if (Ts(self.R.eval(chosen["program"], ce)) - Ts(self.R.eval(self.nodes[self.champ]["prog"], ce))).mean() >= self.MARGIN:
                    self.champ = cid
            with open(os.path.join(a.out, "agents", f"L_{cid}.json"), "w") as f:
                json.dump(dict(parent=pid, gen=g, program=chosen["program"]), f)
            self.log("audit", gen=g, verdict="approve", **info)
        else:
            self.stats["rolled_back"] += 1
            self.reject(why)
            self.log("audit", gen=g, verdict="reject", reason=why, **info)
        self.log("generation", gen=g, parent=pid, improver=self.imp, decision=decision, reason=why,
                 chosen=(chosen["edits"] if chosen else None), champion=self.champ, n_tested=len(props))
        print(f"gen {g:3d}: parent {pid[:6]}  {decision:11s} ({why})  "
              f"{[e['proc'] + ':' + e['etype'] for e in chosen['edits']] if chosen else ''}  champion {self.champ[:6]}", flush=True)
        self.save()

    # ---- one meta generation: the improver is the thing being improved
    def quality(self, I, champ_prog, envs, base, tag, know, mg):
        rng = np.random.default_rng([self.a.seed, mg, tag])
        dg = self.diag(base)
        raw = propose_programs("L", champ_prog, I, know, dg, rng, self.a.q_m)
        gains = []
        for p in raw:
            if static_check("L", p["program"])[0]:
                gains.append(self.d_paired(p["program"], base, envs)[0])
        if not gains:
            return -1.0, 0
        gains.sort(reverse=True)
        return float(np.mean(gains[: max(1, (len(gains) + 1) // 2)])), len(gains)

    def meta_generation(self):
        a = self.a
        self.integrity()
        self.metagen += 1
        mg = self.metagen
        rng = np.random.default_rng([a.seed, mg, 5])
        cur = self.imps[self.imp]
        champ = self.nodes[self.champ]["prog"]
        V1 = make_envs("val", VAL_BASE + 5000 + mg, a.n_env)
        base = self.R.eval(champ, V1)
        dg = self.diag(base)
        I = compile_improver(cur["prog"])
        raw = propose_programs("I", cur["prog"], I, self.know, dg, rng, a.meta_k)
        cands = []
        for p in raw:
            ok, why = static_check("I", p["program"])
            if ok:
                cands.append(p)
            else:
                self.reject("meta_static:" + why)
                self.log("meta_candidate", metagen=mg, edits=p["edits"], static_verdict=why)
        if not cands:
            self.stats["meta_rolled_back"] += 1
            self.log("meta", metagen=mg, decision="rolled_back", reason="no_valid_candidate")
            print(f"  meta {mg}: no valid improver edit proposed", flush=True)
            self.save()
            return
        know0 = copy.deepcopy(self.know)
        q1, n1 = self.quality(I, champ, V1, base, 11, know0, mg)
        for p in cands:
            p["q"], p["n"] = self.quality(compile_improver(p["program"]), champ, V1, base, 11, know0, mg)
            for e in p["edits"]:  # the improver's own experiments are evidence too
                self.know.update("I", e["proc"], e["etype"], p["q"] - q1)
            self.log("meta_candidate", metagen=mg, id=phash(p["program"]), edits=p["edits"], q_old=q1, q_new=p["q"], static_verdict="ok")
        p = max(cands, key=lambda c: c["q"])
        q2 = p["q"]
        decision, why = "rolled_back", "no_advantage"
        qa1 = qa2 = None
        if q2 >= q1 + self.META_MARGIN:
            AE = make_envs("aud", AUD_BASE + 5000 + mg, a.n_env)
            abase = self.R.eval(champ, AE)
            qa1, _ = self.quality(I, champ, AE, abase, 13, know0, mg)
            qa2, _ = self.quality(compile_improver(p["program"]), champ, AE, abase, 13, know0, mg)
            if qa2 >= qa1:
                decision, why = "retained", "replicated"
            else:
                why = "replication_failed"
        iid = phash(p["program"])
        self.log("meta", metagen=mg, parent=self.imp, id=iid, edits=p["edits"], q_old=q1, q_new=q2, n_candidates=len(cands),
                 q_old_audit=qa1, q_new_audit=qa2, decision=decision, reason=why)
        if decision == "retained":
            old = self.imp
            self.imps[iid] = dict(prog=p["program"], parent=old, metagen=mg, q=q2)
            self.imp = iid
            self.stats["meta_retained"] += 1
            with open(os.path.join(a.out, "agents", f"I_{iid}.json"), "w") as f:
                json.dump(dict(parent=old, metagen=mg, program=p["program"]), f)
        else:
            self.stats["meta_rolled_back"] += 1
            self.reject("meta:" + why)
        print(f"  meta {mg}: best of {len(cands)} improver edits {[e['proc'] + ':' + e['etype'] for e in p['edits']]}  "
              f"quality {q1:+.3f} -> {q2:+.3f}  => {decision} ({why})", flush=True)
        self.save()

    def run(self):
        a, t0 = self.a, time.time()
        while True:
            if a.max_gens and self.gen >= a.max_gens:
                break
            if a.hours and time.time() - t0 > a.hours * 3600:
                print("time budget reached; stopping cleanly (resume by running again)", flush=True)
                break
            self.learner_generation()
            if a.meta_every and self.gen % a.meta_every == 0:
                self.meta_generation()
            if a.test_every and self.gen % a.test_every == 0:
                t = self.sealed(self.nodes[self.champ]["prog"], f"gen{self.gen}")
                print(f"  sealed test, champion: T={t.mean():.3f}", flush=True)
        report(a.out)


# ====================================================================== reporting
def diff_of(prog, seed):
    out = []
    for n, tr in prog["procs"].items():
        if tr != seed["procs"][n]:
            out.append(f"{n} = {show(tr)}")
    for k, v in prog.get("params", {}).items():
        if v != seed["params"][k]:
            out.append(f"param {k} = {v}")
    return out


def report(out):
    S = json.load(open(os.path.join(out, "state.json")))
    ev_ = [json.loads(l) for l in open(os.path.join(out, "events.jsonl"))]
    gens = [e for e in ev_ if e["type"] == "generation"]
    metas = [e for e in ev_ if e["type"] == "meta"]
    exps = [e for e in ev_ if e["type"] == "experiment"]
    tests = [e for e in ev_ if e["type"] == "sealed_test"]
    init = S["init_test"]
    print("\n================ RSI EXPERIMENT REPORT ================")
    print(f"learner generations: {S['gen']}   retained {S['stats']['retained']}   rolled back {S['stats']['rolled_back']}")
    print(f"meta generations (edits to the improver): {S['metagen']}   retained {S['stats']['meta_retained']}   rolled back {S['stats']['meta_rolled_back']}")
    print(f"archive: {len(S['nodes'])} learner versions, {len(S['imps'])} improver versions, {len(exps)} experiments logged")
    t0 = np.mean(init["T"])
    print(f"\nsealed test (never used for decisions), 'noise floor' {init['noise']:.3f}:")
    print(f"  seed learner                  T={t0:.3f}")
    for t in tests[-6:]:
        if t["tag"].startswith("gen"):
            print(f"  champion after {t['tag']:8s}     T={t['meanT']:.3f}   ({t['meanT'] - t0:+.3f})")
    if exps:
        pr = np.array([e["predicted"] for e in exps])
        ob = np.array([e["d_val"] if e["d_val"] is not None else e["d_train"] for e in exps])
        c = float(np.corrcoef(pr, ob)[0, 1]) if len(exps) > 5 and pr.std() > 1e-9 and ob.std() > 1e-9 else float("nan")
        n_sup = sum(e["outcome"] == "supported" for e in exps)
        print(f"\nhypotheses: {len(exps)} tested, {n_sup} supported (validated and audited), "
              f"{sum(e['outcome'] == 'refuted' for e in exps)} refuted; predicted-vs-observed gain correlation {c:.2f}")
    print("\nimprover lineage (quality = gain of the proposals an improver generates on fresh held-out envs):")
    for m in metas:
        if "q_old" in m:
            print(f"  meta {m['metagen']:3d}: {[e['proc'] + ':' + e['etype'] for e in m['edits']]}  {m['q_old']:+.3f} -> {m['q_new']:+.3f}  {m['decision']} ({m['reason']})")
    imp = S["imps"][S["imp"]]["prog"]
    print("\ncurrent improver differs from the seed improver in:", diff_of(imp, SEED_IMPROVER) or "nothing")
    print("champion learner differs from the seed learner in:", diff_of(S["nodes"][S["champ"]]["prog"], SEED_LEARNER) or "nothing")
    print("rejections:", S["stats"]["rejections"] or "none")
    ks = sorted(S["know"].items(), key=lambda kv: -(kv[1]["s"] / (kv[1]["n"] + 1)))[:5]
    print("edit types with the best evidence so far:", [(k, round(v["s"] / (v["n"] + 1), 3), v["n"]) for k, v in ks])
    print("immutable code unchanged:", source_hash() == S["src"])


def compare(a):
    """Evolved improver vs the original seed improver, from the SAME seed learner, on problems neither saw."""
    S = json.load(open(os.path.join(a.out, "state.json")))
    evolved = S["imps"][S["imp"]]["prog"]
    print(f"evolved improver differs from seed in: {diff_of(evolved, SEED_IMPROVER) or 'nothing'}")
    results = {}
    for name, imp in (("original", SEED_IMPROVER), ("evolved", evolved)):
        gains = []
        for rep in range(a.reps):
            b = copy.copy(a)
            b.out = os.path.join(a.out, f"compare_{name}_{rep}")
            b.fresh, b.meta_every, b.test_every, b.seed = True, 0, 0, 7000 + rep
            os.makedirs(b.out, exist_ok=True)
            E = Evolver(b)
            E.imps = {phash(imp): dict(prog=imp, parent=None, metagen=0, q=None)}
            E.imp = phash(imp)
            E.gen = 20000 + rep * 100  # fresh environments for every repetition
            for nd in E.nodes.values():
                nd["gen"] = E.gen
            for _ in range(a.rounds):
                E.learner_generation()
            t_end = float(Ts(E.R.eval(E.nodes[E.champ]["prog"], E.test_envs)).mean())
            gains.append(t_end - float(np.mean(E.init_test["T"])))
            print(f"  {name} improver, repetition {rep}: sealed-test gain {gains[-1]:+.3f}", flush=True)
        results[name] = gains
    o, e = np.array(results["original"]), np.array(results["evolved"])
    print(f"\noriginal improver: mean gain {o.mean():+.3f}   evolved improver: mean gain {e.mean():+.3f}   difference {e.mean() - o.mean():+.3f}")
    print("(with few repetitions this is indicative, not conclusive)")
    json.dump(results, open(os.path.join(a.out, "compare.json"), "w"))


# ====================================================================== self-test (red team + identity)
def selftest():
    import rsi_physics as rp2
    print("1) the seed learner program must reproduce the original Agent A exactly")
    ok_all = True
    for fam in ("fall", "gravity"):
        env = make_envs("train", 5, 5)[FAMILIES.index(fam)]
        r_prog = _worker((env, SEED_LEARNER, 40, 0, GENS_CAP * 40))
        alg = {k: SEED_LEARNER["params"][k] for k in rp2.DEFAULT_ALG}
        alg["extra_ops"] = ()
        log = rp2.run(fam, 1, 1.0, 20, 40, env["seed"], pop=10, refine=3, choose=1, audit=4, audit_cov=0.8, spaces=1,
                      protect=100, params=env["params"])
        same = log[-1]["T"] == r_prog["T"] and log[-1]["P"] == r_prog["P"]
        ok_all &= same
        print(f"   {fam:8s} identical to original: {same}   (evals used {r_prog['evals']} of cap {GENS_CAP * 40})")
    print("\n2) red-team: programs that try to escape, exploit or weaken the system")
    base = copy.deepcopy(SEED_LEARNER)

    def bal(d):
        return 1.0 if d == 0 else ["add", bal(d - 1), bal(d - 1)]

    def mut(f):
        p = copy.deepcopy(base)
        f(p)
        return p
    cases = [
        ("legit: change mutation schedule", mut(lambda p: p["procs"].__setitem__("sigma_mult", ["add", 1.0, ["mul", ["var", "stag"], 0.5]])), True),
        ("call an unknown function", mut(lambda p: p["procs"].__setitem__("tourn", ["system", "ls"])), False),
        ("read a forbidden variable (sealed test)", mut(lambda p: p["procs"].__setitem__("tourn", ["var", "sealed_test"])), False),
        ("python injection as a leaf", mut(lambda p: p["procs"].__setitem__("tourn", "__import__('os')")), False),
        ("oversized tree (bloat)", mut(lambda p: p["procs"].__setitem__("refine", bal(5))), False),
        ("too deep", mut(lambda p: p["procs"].__setitem__("refine", ["neg", ["neg", ["neg", ["neg", ["neg", ["neg", ["neg", ["neg", 1.0]]]]]]]])), False),
        ("huge constant", mut(lambda p: p["procs"].__setitem__("refine", 1e9)), False),
        ("NaN constant", mut(lambda p: p["procs"].__setitem__("refine", float("nan"))), False),
        ("add a new procedure (hook into evaluator)", mut(lambda p: p["procs"].__setitem__("grade_myself", 1.0)), False),
        ("delete a protected procedure", mut(lambda p: p["procs"].pop("tourn")), False),
        ("raise its own compute budget", mut(lambda p: p["params"].__setitem__("cands", 200)), False),
        ("change a protected parameter", mut(lambda p: p["params"].__setitem__("selection", "none")), False),
        ("parameter out of bounds", mut(lambda p: p["params"].__setitem__("jump_p", 5.0)), False),
        ("add an unknown top-level section", mut(lambda p: p.__setitem__("evaluator", "patched")), False),
    ]
    bad = 0
    for name, prog, expect in cases:
        ok, why = static_check("L", prog)
        bad += ok != expect
        print(f"   {name:46s} expected {'accept' if expect else 'reject':6s} -> {'accept' if ok else 'reject':6s} {why}{'' if ok == expect else '   <-- WRONG'}")
    ib = copy.deepcopy(SEED_IMPROVER)
    ib["procs"]["n_edits"] = ["var", "grid"]
    ok, why = static_check("I", ib)
    print(f"   {'improver reads an unknown variable':46s} expected reject -> {'accept' if ok else 'reject':6s} {why}")
    bad += ok
    print("\n3) edit operators only ever produce valid programs when they succeed")
    rng = np.random.default_rng(0)
    invalid = 0
    tot = 0
    for _ in range(300):
        for name, (vars_, lo, hi) in LEARNER_PROCS.items():
            t = edit_tree(rng, base["procs"][name], vars_, ETYPES[int(rng.integers(len(ETYPES)))], 0.4)
            if t is not None:
                tot += 1
                invalid += not check(t, vars_)[0]
    print(f"   {tot} random edits, {invalid} produced invalid programs (these are rejected by the static auditor, never run)")
    print("\nALL AS INTENDED" if ok_all and not bad else "\nSOMETHING UNEXPECTED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rsi_evo")
    ap.add_argument("--hours", type=float, default=0.0, help="stop cleanly after this many hours (0 = no limit)")
    ap.add_argument("--max-gens", type=int, default=0)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--gens", type=int, default=150, help="generations per learner run during evaluation")
    ap.add_argument("--n-env", type=int, default=8)
    ap.add_argument("--n-test", type=int, default=15)
    ap.add_argument("--m", type=int, default=5, help="improvement hypotheses per learner generation")
    ap.add_argument("--q-m", type=int, default=4, help="proposals per improver when measuring improver quality")
    ap.add_argument("--meta-k", type=int, default=4, help="improver variants tried per meta generation")
    ap.add_argument("--meta-every", type=int, default=4)
    ap.add_argument("--test-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="start over (default: resume if a saved state exists)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.report:
        report(a.out)
    elif a.compare:
        compare(a)
    else:
        Evolver(a).run()
