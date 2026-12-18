#!/usr/bin/env python3
"""
ind_eval.py - INDEPENDENT evaluator for Agent A candidates (read-only on the engine and on ChatGPT's adapter; pure numpy).

Why: the overnight pilot judged candidates with the same engine, one environment, five generations (power ~ zero), and its
"auditor" was a second single run of that same engine. This tool measures candidates a different way:
  1. SECOND IMPLEMENTATION of the five physics tasks (pendulum via elliptic-integral quadrature, drop via RK4 integration of the
     equation of motion, ...) and of the genome predictor, written separately from the engine. `--mode agree` proves the two
     implementations agree (and would expose a bug in either).
  2. GENOME CAPTURE: the genome the learner actually ends with is captured by wrapping Evaluator.true_score in THIS process
     (the engine file and the candidate programs are untouched); its score is then recomputed on fresh samples drawn by the
     independent implementation with its own random streams. Candidate programs are safe-DSL expressions and cannot reach any of this.
  3. POWER: >= 20 held-out environments x 2 learner seeds x 150 generations by default (the pilot used 1 x 1 x 5).
  4. POSITIVE AND NEGATIVE CONTROLS: a protocol that cannot detect the known improvement (tourn ~ 1) is rejected; re-running the
     baseline with different learner seeds measures the false-positive rate.
  5. PRE-REGISTERED DECISION RULE (constants below) with Holm correction over every candidate tested.
Limits (stated, not hidden): the independent implementation follows the same task SPECIFICATION (variable ranges, scoring rule) and
was written by the same author as the engine's lineage; it checks code, not the specification. Held-out physics ranges are the
adapter's. Promotion to production remains a human decision - this tool only returns ACCEPT/REJECT evidence.

  python3 ind_eval.py --mode agree                           (seconds: do the two implementations agree?)
  python3 ind_eval.py --mode controls   --out ind_out        (positive/negative controls)
  python3 ind_eval.py --mode replicate  --k 24 --out ind_out (regenerate the top-K overnight winners from their seeds, re-test)
  python3 ind_eval.py --mode summary    --out ind_out        (safe any time)
"""
import argparse, copy, glob, hashlib, importlib.util, json, math, multiprocessing as mp, os, sys, time
import numpy as np

# ---------------- pre-registered decision rule (fixed BEFORE any candidate is evaluated) ----------------
MIN_GAIN, ALPHA, MAX_FAMILY_LOSS, PERMS = 0.01, 0.05, -0.03, 20000

# ---------------- 1. independent task definitions (spec constants; formulas derived separately) ----------------
G0, K0, GC0, EPS0 = 9.81, 0.001, 6.674, 0.3
RANGES = {"fall": [(0.0, 6.0)], "pendulum": [(0.2, 3.0), (0.05, 2.8)], "drop": [(0.5, 150.0), (0.0, 5.0), (0.2, 5.0)],
          "gravity": [(1.0, 10.0), (1.0, 10.0), (0.5, 10.0)], "orbit": [(0.5, 30.0)]}
_GX, _GW = np.polynomial.legendre.leggauss(96)


def ellipk(k):  # complete elliptic integral K(k) by Gauss-Legendre quadrature (the engine uses an arithmetic-geometric mean)
    phi, w = 0.25 * np.pi * (_GX + 1.0), 0.25 * np.pi * _GW
    return (w[None, :] / np.sqrt(1.0 - (k[:, None] ** 2) * (np.sin(phi) ** 2)[None, :])).sum(1)


def truth(fam, X, p):
    g = p.get("g", G0)
    if fam == "fall":
        return 0.5 * g * X[:, 0] ** 2
    if fam == "pendulum":  # exact period 4 sqrt(L/g) K(sin(theta0/2))
        return 4.0 * np.sqrt(X[:, 0] / g) * ellipk(np.sin(X[:, 1] / 2.0))
    if fam == "gravity":
        return p.get("Gc", GC0) * X[:, 0] * X[:, 1] / X[:, 2] ** 2
    if fam == "orbit":  # period with GM = 4 pi^2 and an extra short-range force: T = sqrt(r^3 / (1 + eps/r))
        return np.sqrt(X[:, 0] ** 3 / (1.0 + p.get("eps", EPS0) / X[:, 0]))
    h, v0, m = X[:, 0], X[:, 1], X[:, 2]  # drop: integrate d(v^2)/dh = 2g - 2(K/m) v^2 with RK4
    K, u, n = p.get("K", K0), X[:, 1] ** 2, 200
    dh, f = h / n, (lambda u_: 2 * g - 2 * (K / m) * u_)
    for _ in range(n):
        k1 = f(u); k2 = f(u + 0.5 * dh * k1); k3 = f(u + 0.5 * dh * k2); k4 = f(u + dh * k3)
        u = u + dh * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return np.sqrt(np.maximum(u, 0.0))


def sample(fam, n, rng):
    return np.column_stack([lo + (hi - lo) * rng.random(n) for lo, hi in RANGES[fam]])


def score(pred, y):
    err = np.mean(np.abs(pred - y) / (np.abs(y) + 0.05 * np.mean(np.abs(y))))
    return float(1.0 / (1.0 + 20.0 * err))


_ACT = {"id": lambda x: x, "sq": lambda x: x * x, "sqrt": lambda x: np.sqrt(np.abs(x)), "sin": np.sin,
        "exp": lambda x: np.exp(np.clip(x, -10, 10)), "log": lambda x: np.log(np.abs(x) + 1e-3),
        "inv": lambda x: 1.0 / np.where(np.abs(x) < 1e-3, 1e-3, x), "abs": np.abs, "cube": lambda x: x ** 3, "atan": np.arctan}


def genome_to_dict(g):
    return dict(n_in=int(g.n_in), out=int(g.out), nodes={str(k): dict(v) for k, v in g.nodes.items()},
                conns=[[int(s), int(d), float(w), bool(e)] for s, d, w, e in g.conns],
                meta={k: v for k, v in g.meta.items() if isinstance(v, (int, float)) or v is None})


def ind_predict(gd, X):
    space = int(gd["meta"].get("space", 0))
    if space == 3 and gd["meta"].get("inmask") is None:
        X = np.log(np.abs(X) + 1e-3)
    n, n_in = len(X), gd["n_in"]
    A = {i: X[:, i] for i in range(X.shape[1])}
    A[X.shape[1]] = np.ones(n)
    inc = {}
    for s, d, w, e in gd["conns"]:
        if e:
            inc.setdefault(d, []).append((s, w))
    nodes = {int(k): v for k, v in gd["nodes"].items()}
    with np.errstate(all="ignore"):
        for nid in sorted((k for k in nodes if k >= n_in), key=lambda k: nodes[k]["o"]):
            terms = [w * A[s] for s, w in inc.get(nid, [])]
            z = np.zeros(n) if not terms else (np.prod(terms, axis=0) if nodes[nid]["agg"] == "prod" else np.sum(terms, axis=0))
            z = _ACT.get(nodes[nid]["op"], np.tanh)(z)
            A[nid] = np.clip(np.nan_to_num(z, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
        out = A[gd["out"]]
        if space == 1: out = np.sqrt(np.maximum(out, 0.0))
        elif space == 2: out = np.clip(out, -1e3, 1e3) ** 2
        elif space == 3: out = np.exp(np.clip(out, -30, 30))
    return np.nan_to_num(out, nan=0.0, posinf=1e12, neginf=-1e12)


def ind_T(gd, env, key, n=4000):
    seed = int(hashlib.sha256(f"{key}|{env['id']}".encode()).hexdigest()[:12], 16)  # independent random stream per environment
    rng = np.random.default_rng(seed)
    if env["family"] == "formula":  # no independent implementation of random formulas: engine's noiseless truth on fresh full-range samples, scored with OUR predictor
        X, y = _S["engine"].World("formula", width=1.0, params=env["params"]).sample(rng, n, "true")
    else:
        X = sample(env["family"], n, rng)
        y = truth(env["family"], X, env["params"])
    if gd.get("model"): return score(_model_predict(gd["model"], X), y)
    if gd.get("feat"): X = np.column_stack([X, feat_apply(gd["feat"], X)])
    return score(ind_predict(gd, X), y)


# ---------------- 1b. safe interpreter for programs discovered by discovery/array_gp.py ----------------
import re


def parse_program(text):
    body, _, c = text.partition("consts=")
    consts = [float(x) for x in re.findall(r"[-+0-9.eE]+", c)] if c else [1e-6, 1e-3, 1.0]
    steps = []
    for st in [x.strip() for x in body.split(";") if x.strip()]:
        m = re.fullmatch(r"([a-z]\d+)\s*=\s*([A-Z]+)\(([^)]*)\)", st)
        if not m:
            raise ValueError("cannot parse step: " + st)
        steps.append((m.group(1), m.group(2), [a.strip() for a in m.group(3).split(",") if a.strip()]))
    return dict(steps=steps, consts=(consts + [1.0, 1.0, 1.0])[:3])


def exec_program(prog, M, t):
    """Run a discovered program; returns the last vector of length k, or None. Only whitelisted array operations exist."""
    R = {"M": M, "t": t, "c0": np.float64(prog["consts"][0]), "c1": np.float64(prog["consts"][1]), "c2": np.float64(prog["consts"][2])}
    k, last = M.shape[1], None
    with np.errstate(all="ignore"):
        for name, op, a in prog["steps"]:
            try:
                x = [R[v] for v in a]
                if op == "TR": r = x[0].T
                elif op in ("MM", "MV"): r = x[0] @ x[1]
                elif op == "GRAM": r = x[0].T @ x[0]
                elif op == "CORR": r = x[0].T @ x[1]
                elif op == "DOT": r = np.dot(x[0], x[1])
                elif op == "ADDI": r = x[0] + x[1] * np.eye(x[0].shape[0], x[0].shape[1])
                elif op == "SOLVE": r = np.linalg.solve(x[0], x[1])
                elif op == "INV": r = np.linalg.inv(x[0])
                elif op in ("SCALEV", "MULS", "MULV"): r = x[0] * x[1]
                elif op in ("ADDV", "ADDS"): r = x[0] + x[1]
                elif op == "SUBV": r = x[0] - x[1]
                elif op == "DIVV": r = x[0] / np.where(np.abs(x[1]) < 1e-12, 1e-12, x[1])
                elif op == "DIVS": r = x[0] / (x[1] if abs(x[1]) > 1e-12 else 1e-12)
                elif op == "DIAG": r = np.diag(x[0]).copy()
                elif op == "COLNORM": r = np.sqrt((x[0] ** 2).sum(0))
                elif op == "MEAN": r = np.mean(x[0])
                elif op == "NORM": r = np.linalg.norm(x[0])
                else: return None
            except Exception:
                return None
            if not np.all(np.isfinite(r)): return None
            R[name] = r
            if getattr(r, "shape", None) == (k,): last = r
    return last


def make_program_lsq(engine, text):
    """The engine's own lsq_ops, with ONLY the solving step replaced by the discovered program (same data, same view, same edits)."""
    prog = parse_program(text)

    def lsq_ops(g, X, y, ridge=1e-6):
        sp = engine.SPACES[int(g.meta.get("space", 0))]
        Xt = np.log(np.abs(X) + 1e-3) if (sp == "log" and g.meta.get("inmask") is None) else X
        cols = [i for i, c in enumerate(g.conns) if c[3] and c[1] == g.out]
        if not cols: return []
        A = engine.forward_all(g, Xt)
        M = np.column_stack([A[g.conns[i][0]] for i in cols])
        t = {"lin": y, "sq": y ** 2, "sqrt": np.sqrt(np.maximum(y, 0.0)), "log": np.log(np.maximum(y, 1e-6))}[sp]
        if not (np.all(np.isfinite(M)) and np.all(np.isfinite(t))): return []
        w = exec_program(prog, M, t)
        if w is None or w.shape != (len(cols),) or not np.all(np.isfinite(w)): return []
        w = np.clip(w, -1e3, 1e3)
        return [{"op": "w", "i": i, "d": float(wi - g.conns[i][2])} for i, wi in zip(cols, w)]
    return lsq_ops


# ---------------- 1c. engineered input features (level-2 programs from discovery/feature_gp.py) ----------------
_UN = ["NEG", "SQ", "SQRT", "LOG", "EXP", "INV", "SIN", "COS"]
_BI = ["ADD", "SUB", "MUL", "DIV"]
_OPS = _UN + _BI


def _fop(name, a, b):
    with np.errstate(all="ignore"):
        if name == "NEG": r = -a
        elif name == "SQ": r = a * a
        elif name == "SQRT": r = np.sqrt(np.abs(a))
        elif name == "LOG": r = np.log(np.abs(a) + 1e-6)
        elif name == "EXP": r = np.exp(np.clip(a, -20, 20))
        elif name == "INV": r = 1.0 / np.where(np.abs(a) < 1e-6, 1e-6, a)
        elif name == "SIN": r = np.sin(a)
        elif name == "COS": r = np.cos(a)
        elif name == "ADD": r = a + b
        elif name == "SUB": r = a - b
        elif name == "MUL": r = a * b
        else: r = a / np.where(np.abs(b) < 1e-6, 1e-6, b)
    return np.clip(np.nan_to_num(r, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)


def feat_apply(spec, X, k_out=4):
    """whitelisted column operations on the raw inputs; returns the last k_out created columns (same semantics as feature_gp.features)"""
    n = len(X)
    regs = [X[:, i] for i in range(X.shape[1])] + [np.full(n, c) for c in spec["consts"]]
    created = []
    for op, a, b in spec["code"]:
        r = _fop(_OPS[op % len(_OPS)], regs[a % len(regs)], regs[b % len(regs)])
        regs.append(r); created.append(r)
    return np.column_stack(created[-k_out:]) if created else np.zeros((n, 0))


def _design(spec, X):
    F = feat_apply(spec, X) if spec else np.zeros((len(X), 0))
    return np.column_stack([np.ones(len(X)), X, F])


def _fit(F, t, lam=1e-8):  # the discovered solver block: ridge normal equations on RMS-normalised columns
    s_ = np.sqrt((F ** 2).mean(0)) + 1e-12
    Fn = F / s_
    try:
        w = np.linalg.solve(Fn.T @ Fn + lam * np.eye(F.shape[1]), Fn.T @ t)
    except np.linalg.LinAlgError:
        return None
    return w / s_


def _val_error(spec, view, X, y):
    cut = int(0.6 * len(X))
    tv = (lambda v: v) if view == 0 else ((lambda v: v ** 2) if view == 1 else (lambda v: np.log(np.maximum(v, 1e-6))))
    w = _fit(_design(spec, X[:cut]), tv(y[:cut]))
    if w is None or not np.all(np.isfinite(w)): return 5.0
    p = np.nan_to_num(_design(spec, X[cut:]) @ w, nan=0.0, posinf=1e12, neginf=-1e12)
    p = p if view == 0 else (np.sqrt(np.maximum(p, 0.0)) if view == 1 else np.exp(np.clip(p, -30, 30)))
    yv = y[cut:]
    return float(min(np.mean(np.abs(p - yv) / (np.abs(yv) + 0.05 * np.mean(np.abs(yv)))), 5.0))


def raw_dim(engine, env):
    return engine.World(env["family"], width=1.0, params=env["params"]).d


def self_search(engine, env, offset, rows=600, budget=6000):
    """The agent builds its OWN feature program for THIS task: it searches (feature_gp) on 600 of its own full-range observations, 60% to fit, 40% held out."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (here, os.path.join(here, "..", "discovery"), "/root/Scratch-rsi/discovery"):
        if d not in sys.path: sys.path.insert(0, d)
    import feature_gp as FG
    w = engine.World(env["family"], width=1.0, params=env["params"])
    X, y = w.sample(np.random.default_rng(env["seed"] + 55555 + offset), rows, "proxy", (0.5, 1.0))
    cut = int(0.6 * rows)
    return FG.search([(X[:cut], y[:cut], X[cut:], y[cut:])], env["seed"] + offset, budget)


def select_spec(engine, prog, env, offset, rows=400, margin=0.8):
    """The learner's own decision: draw a small batch of ITS OWN observations (the agent-visible proxy channel), compare every library program and
    'no features' by held-out error on those observations, adopt a program only if it beats 'no features' by the pre-declared margin. No world label is used."""
    lib = prog["feature_library"]
    if lib == "self":  # no pre-made library: a one-program library from the agent's own search on this task
        found = self_search(engine, env, offset, budget=prog.get("search_budget", 6000))
        lib = [dict(world="self", n_raw=raw_dim(engine, env), prog=found)]
    w = engine.World(env["family"], width=1.0, params=env["params"])  # the engine's default width is 0.3 (a narrow slice that hides structure); use the learner's own full-range experiment
    X, y = w.sample(np.random.default_rng(env["seed"] + 77777 + offset), rows, "proxy", (0.5, 1.0))
    # 'no features' gets every view the learner itself has, including the log view with LOGGED inputs (which already solves power laws)
    e_none = min(min(_val_error(None, v, X, y) for v in range(3)), _val_error(None, 2, np.log(np.abs(X) + 1e-3), y))
    errs = []
    for ent in lib:
        try:
            errs.append(_val_error(ent["prog"], ent["prog"]["view"], X, y) if X.shape[1] == ent["n_raw"] else 9.0)  # a program written for another input count cannot apply
        except Exception:
            errs.append(9.0)
    j = int(np.argmin(errs)) if errs else -1
    if j >= 0 and errs[j] < margin * e_none and e_none - errs[j] >= 0.01:  # relative AND absolute improvement required (pre-declared)
        return lib[j]["prog"], j, dict(none=e_none, lib=errs)
    return None, -1, dict(none=e_none, lib=errs)


def _model_predict(m, X):
    p = np.nan_to_num(_design(m["spec"], X) @ np.array(m["w"]), nan=0.0, posinf=1e12, neginf=-1e12)
    v = m["view"]
    return p if v == 0 else (np.sqrt(np.maximum(p, 0.0)) if v == 1 else np.exp(np.clip(p, -30, 30)))


def final_select(engine, g, fspec, env, offset, rows=400, genome_has_features=True, margin=1.0):
    """Final-model choice by the learner's OWN held-out validation: a fresh batch of its own full-range observations; the feature regression is fitted on the first 60%,
    both models are scored on the last 40%; the regression becomes the final model only if its held-out error is strictly lower (then refitted on all rows)."""
    w = engine.World(env["family"], width=1.0, params=env["params"])
    X, y = w.sample(np.random.default_rng(env["seed"] + 99999 + offset), rows, "proxy", (0.5, 1.0))
    cut, view = int(0.6 * rows), fspec["view"]
    err_p = _val_error(fspec, view, X, y)
    pg = engine.predict(g, np.column_stack([X[cut:], feat_apply(fspec, X[cut:])]) if genome_has_features else X[cut:])
    yv = y[cut:]
    err_g = float(min(np.mean(np.abs(pg - yv) / (np.abs(yv) + 0.05 * np.mean(np.abs(yv)))), 5.0))
    if err_p < margin * err_g:
        tv = (lambda t: t) if view == 0 else ((lambda t: t ** 2) if view == 1 else (lambda t: np.log(np.maximum(t, 1e-6))))
        wts = _fit(_design(fspec, X), tv(y))
        if wts is not None and np.all(np.isfinite(wts)):
            return dict(spec=fspec, view=view, w=[float(x) for x in wts], err_program=err_p, err_genome=err_g)
    return None


def feat_spec(prog, family):
    f = prog.get("features")
    if not f: return None
    return f if "code" in f else f.get(family)  # one program for every world, or {world: program}


# ---------------- 2. harness: run a candidate program through the protected engine, capture its final genome ----------------
_S = {}


def install_heldout_ops(engine):
    """HELD-OUT OPERATIONS: random target functions built from operations that are NOT in the feature-search vocabulary (tanh, abs, cube, arctan, Gaussian bump, sigmoid,
    max, min, hypotenuse; add and mul kept so trees can combine). Only the engine's op lists and tree interpreter are swapped, from outside; the engine file is untouched."""
    engine.F_UN = ["tanh", "abs", "cube", "atan", "gauss", "sigm"]
    engine.F_BIN = ["max", "min", "hyp", "add", "mul"]

    def ev(t, X):
        k = t[0]
        if k == "x": return X[:, t[1]]
        if k == "c": return np.full(len(X), t[1])
        a = ev(t[1], X)
        with np.errstate(all="ignore"):
            if k == "tanh": return np.tanh(a)
            if k == "abs": return np.abs(a)
            if k == "cube": return np.clip(a ** 3, -1e6, 1e6)
            if k == "atan": return np.arctan(a)
            if k == "gauss": return np.exp(-np.clip(a * a, 0, 50))
            if k == "sigm": return 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))
            b = ev(t[2], X)
            if k == "max": return np.maximum(a, b)
            if k == "min": return np.minimum(a, b)
            if k == "hyp": return np.sqrt(a * a + b * b)
            if k == "add": return a + b
            return a * b
    engine.eval_formula = ev


def init(adapter_dir):
    sys.path.insert(0, adapter_dir)
    import agent_a_evo12 as A
    engine, digest = A.load_engine()  # refuses to run if the engine's SHA-256 is not the protected one
    _S.update(A=A, engine=engine, digest=digest)
    if os.environ.get("IND_EVAL_HELDOUT_OPS") == "1":  # set in the shell for the held-out-operations experiment; every worker inherits it
        install_heldout_ops(engine)


def run_capture(prog, env, offset, gens):
    A, engine = _S["A"], _S["engine"]
    P = prog["params"]
    alg = {k: P[k] for k in engine.DEFAULT_ALG}
    hooks = engine.Hooks({name: A.fn(prog["procs"][name], lo, hi) for name, (vars_, lo, hi) in A.PROCS.items()})
    chosen = None
    if prog.get("feature_library"):
        fspec, chosen, _rep = select_spec(engine, prog, env, offset)
    else:
        fspec = feat_spec(prog, env["family"])
    orig_sample, orig_evinit, orig_est, n_feat = engine.World.sample, engine.Evaluator.__init__, engine.estimate_constant, 0
    prog_only = bool(prog.get("program_only"))
    if fspec and not prog_only:
        n_feat = feat_apply(fspec, np.ones((3, raw_dim(engine, env)))).shape[1]

        def sample_aug(self, rng, n, mode, window=None):
            X, y = orig_sample(self, rng, n, mode, window)
            return np.column_stack([X, feat_apply(fspec, X)]), y  # engineered columns appended to the raw inputs

        def evinit_aug(self, world, *a_, **k_):
            orig_evinit(self, world, *a_, **k_)
            self.n_in += n_feat
        engine.World.sample, engine.Evaluator.__init__ = sample_aug, evinit_aug
        engine.estimate_constant = lambda world, g: 0.0  # logging-only diagnostic that feeds RAW rows to the genome; irrelevant to learning or scoring
    lsq = prog.get("lsq")  # None | {"kind": "engine"} | {"kind": "program", "text": ...}
    kw, orig_lsq = ({"refine_mode": "lsq"} if lsq else {}), engine.lsq_ops
    if lsq and lsq["kind"] == "program":
        engine.lsq_ops = make_program_lsq(engine, lsq["text"])
    elif lsq and lsq.get("ridge") is not None:
        engine.lsq_ops = (lambda g, X, y, _o=orig_lsq, _r=float(lsq["ridge"]): _o(g, X, y, ridge=_r))
    seen, orig = [], engine.Evaluator.true_score

    def capture(self, g):
        t = orig(self, g)
        seen.append((g.clone(), t))
        return t
    engine.Evaluator.true_score = capture
    try:  # identical call to the adapter's evaluate()
        log = engine.run(env["family"], 1, 1.0, P["cands"], gens, env["seed"] + offset, pop=P["pop"], refine=3, choose=1, audit=8,
                         spaces=1, protect=P["protect"], parsimony=P["parsimony"], alg=alg, params=env["params"], hooks=hooks,
                         max_evals=110 * gens, quiet=True, **kw)
    finally:
        engine.Evaluator.true_score = orig
        engine.lsq_ops = orig_lsq
        engine.World.sample, engine.Evaluator.__init__, engine.estimate_constant = orig_sample, orig_evinit, orig_est
    t_log = float(log[-1]["T"])
    g = next(g for g, t in reversed(seen) if t == t_log)  # the genome that produced the engine's reported final T
    gd = genome_to_dict(g)
    if fspec and prog.get("final_select"):
        fm = final_select(engine, g, fspec, env, offset, genome_has_features=not prog_only, margin=0.9 if prog_only else 1.0)  # engine patches are already restored here, so sampling is raw
        if fm: gd["model"] = fm
    if fspec and not prog_only: gd["feat"] = fspec  # the independent evaluator must build the same input columns from the raw inputs
    if chosen is not None: gd["chosen"] = chosen
    return t_log, gd


def task(args):
    name, prog, env, offset, gens, key = args
    t_eng, gd = run_capture(prog, env, offset, gens)
    return dict(name=name, env=env["id"], family=env["family"], offset=offset, gens=gens, T_engine=t_eng, T_ind=ind_T(gd, env, key), chosen=gd.get("chosen"), final=("program" if gd.get("model") else None))


# ---------------- 3. statistics and the decision rule ----------------
def boot_ci(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    return np.percentile([rng.choice(x, len(x)).mean() for _ in range(n)], [2.5, 97.5])


def perm_p(x, n=PERMS, seed=1):  # one-sided sign-flip test that the mean gain is > 0 (units = environments)
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    obs = x.mean()
    flips = rng.choice([-1.0, 1.0], size=(n, len(x)))
    return float(((flips * x).mean(1) >= obs - 1e-15).mean())


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.zeros(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def gains(rows, base="baseline", cand="x", field="T_ind"):
    """per-environment paired gain (mean over learner seeds) of candidate over baseline"""
    b, c = {}, {}
    for r in rows:
        if r["name"] == base: b.setdefault(r["env"], []).append(r[field])
        elif r["name"] == cand: c.setdefault(r["env"], []).append(r[field])
    envs = sorted(set(b) & set(c))
    return envs, np.array([np.mean(c[e]) - np.mean(b[e]) for e in envs])


def summary(out, gens=150, agree_ok=True):
    rows = [json.loads(l) for l in open(os.path.join(out, "runs.jsonl"))] if os.path.exists(os.path.join(out, "runs.jsonl")) else []
    rows = [r for r in rows if r.get("gens", gens) == gens]  # never mix results from different generation budgets
    names = sorted({r["name"] for r in rows if r["name"] != "baseline"})
    if not rows or not names:
        print("no candidate results yet"); return
    fam = {r["env"]: r["family"] for r in rows}
    res = []
    for nm in names:
        envs, d = gains(rows, cand=nm)
        _, de = gains(rows, cand=nm, field="T_engine")
        if len(d) < 3: continue
        ci = boot_ci(d)
        fm = {f: float(np.mean([x for e, x in zip(envs, d) if fam[e] == f])) for f in sorted({fam[e] for e in envs})}
        res.append(dict(name=nm, n=len(d), mean=float(d.mean()), lo=float(ci[0]), hi=float(ci[1]), p=perm_p(d), eng=float(de.mean()), fam=fm))
    CTL = ("null_rerun", "tourn_1", "lsq_engine", "lsq_ridge9", "lsq_ridge3")
    cand = [r for r in res if r["name"] not in CTL]
    adj_c = dict(zip([r["name"] for r in cand], holm([r["p"] for r in cand]) if cand else []))
    adj = [adj_c.get(r["name"], r["p"]) for r in res]
    print(f"{len(rows)} runs | decision rule: mean independent gain >= {MIN_GAIN}, bootstrap CI lower bound > 0, Holm-adjusted p < {ALPHA}, "
          f"no family mean below {MAX_FAMILY_LOSS}, engines agree\n")
    print(f"{'candidate':16s} {'envs':>4s} {'gain (independent)':>20s} {'95% CI':>20s} {'p':>7s} {'Holm p':>7s} {'engine gain':>11s}  verdict")
    n_acc = 0
    for r, a in zip(res, adj):
        why = []
        if r["mean"] < MIN_GAIN: why.append(f"gain < {MIN_GAIN}")
        if r["lo"] <= 0: why.append("CI includes 0")
        if a >= ALPHA: why.append("Holm p >= 0.05")
        if min(r["fam"].values()) < MAX_FAMILY_LOSS: why.append("family regression")
        if not agree_ok: why.append("engines disagree")
        is_ctl = r["name"] in CTL
        n_acc += (not why) and not is_ctl
        verdict = ("ACCEPT (evidence only; promotion needs a human)" if not why else "REJECT: " + ", ".join(why))
        if r["name"] == "tourn_1": verdict = ("CONTROL DETECTED - protocol has power" if not why else "CONTROL NOT DETECTED - protocol lacks power (" + ", ".join(why) + ")")
        if r["name"] in ("lsq_ridge9", "lsq_ridge3"): verdict = "ABLATION: engine fit with a different ridge value"
        if r["name"] == "lsq_engine": verdict = ("REFERENCE: hand-written analytic fit (known large gain) detected" if not why else "REFERENCE NOT DETECTED (" + ", ".join(why) + ")")
        if r["name"] == "null_rerun": verdict = ("CONTROL FALSE POSITIVE - protocol is too lenient" if not why else "control ok: no false positive")
        print(f"{r['name']:16s} {r['n']:4d} {r['mean']:+20.4f} {'[%+.4f, %+.4f]' % (r['lo'], r['hi']):>20s} {r['p']:7.3f} {a:7.3f} {r['eng']:+11.4f}  "
              + verdict)
    print(f"\n{n_acc} of {len(cand)} tested candidates meet the pre-registered rule (controls and the hand-written reference are excluded from the count and from the Holm family).")
    sel = [r for r in rows if r["name"] == "lsq_featsel"]
    if sel:  # routing audit: which library entry did the learner pick in each world?
        print("\nrouting by the learner's own validation (library index chosen; -1 = no features):")
        for f in sorted({r["family"] for r in sel}):
            c = {}
            for r in sel:
                if r["family"] == f: c[r["chosen"]] = c.get(r["chosen"], 0) + 1
            print(f"   {f:9s} {dict(sorted(c.items(), key=lambda kv: str(kv[0])))}")
    fmr = [r for r in rows if r["name"] == "lsq_featsel_fm"]
    if fmr:
        print("\nfinal model chosen by the learner's own held-out validation (program = feature regression replaced the evolved genome):")
        for f in sorted({r["family"] for r in fmr}):
            sub = [r for r in fmr if r["family"] == f]
            print(f"   {f:9s} program model in {sum(r.get('final') == 'program' for r in sub)}/{len(sub)} runs")
    for r in res:
        if abs(r["mean"]) >= 0.1:
            print(f"per-world mean gain, {r['name']}: " + ", ".join(f"{f} {v:+.3f}" for f, v in r["fam"].items()))
    present = {r["name"] for r in res}
    for disc in sorted(n for n in present if n.startswith("lsq_discovered") or n in ("lsq_feat", "lsq_featsel", "lsq_featsel_fm", "lsq_selfsearch_fm", "lsq_selfsearch_po")):
      for other in tuple(o for o in ("lsq_engine", "lsq_ridge9", "lsq_ridge3", "lsq_featsel") if o != disc) + tuple(n for n in sorted(present) if n.startswith("lsq_discovered") and n < disc):
        if {disc, other} <= present:
            e1, d1 = gains(rows, cand=disc); e2, d2 = gains(rows, cand=other)
            common = sorted(set(e1) & set(e2))
            if len(common) >= 3:
                diff = np.array([d1[e1.index(e)] - d2[e2.index(e)] for e in common])
                lo, hi = boot_ci(diff)
                print(f"{disc} minus {other} (paired over {len(common)} environments): {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                      + ("  -> no detectable difference" if lo <= 0 <= hi else ("  -> discovered better" if lo > 0 else "  -> discovered worse")))
    ctl = {r["name"]: r for r in res}
    if "null_rerun" in ctl: print(f"negative control (baseline re-run, different learner seeds): gain {ctl['null_rerun']['mean']:+.4f} - this is the noise floor of the protocol")
    if "tourn_1" in ctl: print(f"positive control (tourn = 1.0, known +0.04-0.06 at 150 generations in earlier work): gain {ctl['tourn_1']['mean']:+.4f}")


# ---------------- 4. agreement test ----------------
def agree(adapter_dir, gens=25):
    init(adapter_dir)
    A, engine = _S["A"], _S["engine"]
    print(f"engine sha256 verified: {_S['digest'][:16]}...")
    rng, worst = np.random.default_rng(5), {}
    for fam in RANGES:
        for _ in range(8):
            p = {k: float(v) for k, v in {"g": rng.uniform(8, 11), "Gc": rng.uniform(5, 8), "K": rng.uniform(5e-4, 2e-3), "eps": rng.uniform(.1, .5)}.items()}
            w = engine.World(fam, params=p)
            X = sample(fam, 500, rng)
            a, b = w.truth(X), truth(fam, X, p)
            worst[fam] = max(worst.get(fam, 0.0), float(np.max(np.abs(a - b) / (np.abs(a) + 1e-9))))
    print("truth functions, max relative difference engine vs independent (random parameters, 500 points each):")
    for fam, v in worst.items(): print(f"   {fam:9s} {v:.2e}")
    base = {"params": copy.deepcopy(A.BASE_PARAMS), "procs": copy.deepcopy(A.BASE_PROCS)}
    envs = A.make_envs("independent", 90000, 10)
    dpred, dT = [], []
    for e in envs:
        t_eng, gd = run_capture(base, e, 0, gens)
        w = engine.World(e["family"], params=e["params"])
        X, _ = w.sample(np.random.default_rng(3), 1000, "true")
        g = engine.Genome(gd["n_in"]); g.nodes = {int(k): v for k, v in gd["nodes"].items()}; g.conns = [list(c) for c in gd["conns"]]; g.meta = dict(gd["meta"]); g.out = gd["out"]
        dpred.append(float(np.max(np.abs(engine.predict(g, X) - ind_predict(gd, X)) / (np.abs(engine.predict(g, X)) + 1e-9))))
        dT.append(abs(t_eng - ind_T(gd, e, "agree")))
    print(f"genome predictor on captured genomes ({len(envs)} runs), max relative difference engine vs independent: {max(dpred):.2e}")
    print(f"final score: engine's own sample vs independent sample, mean |difference| {np.mean(dT):.4f}, max {np.max(dT):.4f} (sampling noise only)")
    ok = max(worst.values()) < 1e-6 and max(dpred) < 1e-6 and np.mean(dT) < 0.02
    print("AGREEMENT:", "PASS" if ok else "FAIL - do not trust either evaluator until explained")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["agree", "controls", "replicate", "discovered", "features", "featsel", "selfsearch", "summary"])
    ap.add_argument("--features-from", default=None, help="results.jsonl of discovery/feature_gp.py: best program per world")
    ap.add_argument("--search-budget", type=int, default=6000, help="evaluations of the per-task feature search (selfsearch mode)")
    ap.add_argument("--families", default=None, help="restrict to these worlds, e.g. drop,pendulum")
    ap.add_argument("--program", default=None, help="discovered program text (see discovery_out/results.jsonl)")
    ap.add_argument("--from-results", default=None, help="results.jsonl of discovery_run.py: use its lowest-regret L1 program")
    ap.add_argument("--adapter-dir", default="/root/Scratch-rsi/agent_a_evo12")
    ap.add_argument("--reports", default="/root/Scratch-rsi/agent_a_evo12/overnight_20261129")
    ap.add_argument("--out", default="ind_out")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--env-base", type=int, default=90000, help="use e.g. 95000 for a NEW set of environments (confirmation)")
    ap.add_argument("--tag", default="", help="name suffix for the program under test, e.g. exp -> lsq_discovered_exp (lets several discovered programs share one results folder)")
    ap.add_argument("--only", default=None, help="comma list of program names to run, e.g. baseline,lsq_engine,lsq_discovered")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "summary":
        return summary(a.out, a.gens)
    if a.mode == "agree":
        return agree(a.adapter_dir)
    init(a.adapter_dir)
    A = _S["A"]
    base = {"params": copy.deepcopy(A.BASE_PARAMS), "procs": copy.deepcopy(A.BASE_PROCS)}
    progs = {"baseline": (base, 0), "null_rerun": (base, 1000)}  # (program, learner-seed offset base)
    pos = copy.deepcopy(base); pos["procs"]["tourn"] = 1.0  # known improvement (earlier work: +0.04-0.06 at 150 generations)
    assert A.static_check(pos)
    progs["tourn_1"] = (pos, 0)
    if a.mode == "discovered":
        text = a.program
        if a.from_results:
            rows = [json.loads(l) for l in open(a.from_results)]
            rows = [r for r in rows if r["vocab"] == "L1"]
            text = min(rows, key=lambda r: (r["regret_hard"], r["regret"]))["program"]
        text = text or "v1 = CORR(M, t); m1 = GRAM(M); m2 = ADDI(m1, c0); v2 = SOLVE(m2, v1)   consts=['1e-08', '1e+03', '3.5e+02']"
        parse_program(text)  # fail early if it cannot be read
        print("discovered program under test:", text)
        eng = copy.deepcopy(base); eng["lsq"] = {"kind": "engine"}
        dis = copy.deepcopy(base); dis["lsq"] = {"kind": "program", "text": text}
        progs["lsq_engine"] = (eng, 0)
        for nm, rv in (("lsq_ridge9", 1e-9), ("lsq_ridge3", 1e-3)):  # same engine fit, different regulariser
            ab = copy.deepcopy(base); ab["lsq"] = {"kind": "engine", "ridge": rv}; progs[nm] = (ab, 0)
        progs["lsq_discovered" + (f"_{a.tag}" if a.tag else "")] = (dis, 0)
    if a.mode == "selfsearch":
        eng = copy.deepcopy(base); eng["lsq"] = {"kind": "engine"}
        ss = copy.deepcopy(eng); ss["feature_library"] = "self"; ss["final_select"] = True; ss["search_budget"] = a.search_budget
        po = copy.deepcopy(ss); po["program_only"] = True
        progs = {"baseline": (base, 0), "lsq_engine": (eng, 0), "lsq_selfsearch_fm": (ss, 0), "lsq_selfsearch_po": (po, 0)}
    if a.mode == "featsel":
        best = {}
        for l in open(a.features_from):
            r = json.loads(l)
            if r["world"] not in best or r["error"] < best[r["world"]]["error"]: best[r["world"]] = r
        lib = [dict(world=w, n_raw=len(RANGES[w]), prog=r["prog"]) for w, r in sorted(best.items())]
        print("feature library (selected per environment by the learner's own held-out validation, no world labels):")
        for e_ in lib: print(f"   [{e_['world']}-derived, expects {e_['n_raw']} raw inputs] {best[e_['world']]['program']}")
        eng = copy.deepcopy(base); eng["lsq"] = {"kind": "engine"}
        fs = copy.deepcopy(eng); fs["feature_library"] = lib
        fm_ = copy.deepcopy(fs); fm_["final_select"] = True
        progs = {"baseline": (base, 0), "lsq_engine": (eng, 0), "lsq_featsel": (fs, 0), "lsq_featsel_fm": (fm_, 0)}
    if a.mode == "features":
        best = {}
        for l in open(a.features_from):
            r = json.loads(l)
            if r["world"] not in best or r["error"] < best[r["world"]]["error"]: best[r["world"]] = r
        fm = {w: r["prog"] for w, r in best.items()}
        print("feature programs under test (best fresh-environment error per world):")
        for w, r in best.items(): print(f"   {w}: error {r['error']:.4f} vs raw {r['raw_error']:.4f} | {r['program']}")
        eng = copy.deepcopy(base); eng["lsq"] = {"kind": "engine"}
        ft = copy.deepcopy(eng); ft["features"] = fm
        progs = {"baseline": (base, 0), "lsq_engine": (eng, 0), "lsq_feat": (ft, 0)}
    if a.mode == "replicate":
        top = []
        for f in glob.glob(os.path.join(a.reports, "report_*.json")):
            r = json.load(open(f)); top.append((r["validation_gain"], int(os.path.basename(f)[7:-5]), r["candidate_hash"]))
        top.sort(reverse=True)
        kept, bad = 0, 0
        for gain, seed, h in top:
            if kept >= a.k: break
            cand = A.mutate(np.random.default_rng(seed), base)
            if A.program_hash(cand) != h:
                bad += 1; continue  # integrity: regenerated program must equal the one that was reported
            progs[f"cand_{seed}"] = (cand, 0); kept += 1
        print(f"regenerated {kept} top overnight candidates by seed ({bad} skipped: hash mismatch)")
    json.dump({k: v[0] for k, v in progs.items()}, open(os.path.join(a.out, "programs.json"), "w"), indent=1)
    if a.only:
        keep = set(a.only.split(","))
        progs = {k: v for k, v in progs.items() if k in keep}
    if a.mode == "selfsearch":  # random target functions the search has NEVER seen (1-3 variables, depth 2-5); one new formula per environment
        envs = [dict(id=f"formula-{a.env_base}-{k}", family="formula", seed=a.env_base + 100 * (k % 4) + k, params=dict(fseed=a.env_base + 7 * k, depth=2 + k % 4, nv=1 + (k // 4) % 3)) for k in range(a.envs)]
    elif a.families:
        fams = set(a.families.split(","))
        envs = [e for e in A.make_envs("independent", a.env_base, 8 * a.envs) if e["family"] in fams][:a.envs]
    else:
        envs = A.make_envs("independent", a.env_base, a.envs)
    path = os.path.join(a.out, "runs.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["name"], r["env"], r["offset"], r.get("gens")))
    jobs = [(nm, p, e, off + s, a.gens, "audit-v1") for nm, (p, off) in progs.items() for e in envs for s in range(a.seeds)
            if (nm, e["id"], off + s, a.gens) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already done) on {a.procs} processes; independent environments: {len(envs)}", flush=True)
    t0 = time.time()
    with mp.Pool(a.procs, initializer=init, initargs=(a.adapter_dir,)) as pool, open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(task, jobs), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 20 == 0: print(f"   {i}/{len(jobs)} runs, {time.time() - t0:.0f}s", flush=True)
    summary(a.out, a.gens)


if __name__ == "__main__":
    main()
