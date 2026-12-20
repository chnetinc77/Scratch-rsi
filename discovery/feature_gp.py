"""
feature_gp.py - LEVEL 2 discovery: can search construct the NONLINEAR STRUCTURE the learner is missing (drop, pendulum)?   (pure numpy; no LLM)

Level 1 (already verified) produced a weight-fitting procedure from generic array blocks. Level 2 USES it as a fixed building block:
  FIT(F, y) = ridge-normal-equations (ridge 1e-8) on RMS-normalised columns  - the discovered solver, applied per environment.
A candidate is a program of column operations on the raw inputs (unary: NEG SQ SQRT LOG EXP INV SIN COS; binary: ADD SUB MUL DIV; three evolvable
constants) plus a target view gene (lin / sq / log). Its last K registers become engineered features; the model is FIT([1, raw inputs, features], y_view).
Fitness = held-out mean relative absolute error (the engine's own error measure) over several environments of the same world; the program is shared by
the environments, the weights are fitted per environment. Final score = error on FRESH environments never used in search.
Honest scope: the operation vocabulary and the use of the solver block are human-chosen; this tests whether search can compose useful structure from them,
not whether it invents the vocabulary. Compounding is by construction (level 2 presupposes level 1) - the measurable question is whether level 2 succeeds.
"""
import argparse, json, os, sys, time
import numpy as np

UN = ["NEG", "SQ", "SQRT", "LOG", "EXP", "INV", "SIN", "COS"]
BI = ["ADD", "SUB", "MUL", "DIV"]
OPS = UN + BI
K_OUT = 4
ARITY = {n: 1 for n in UN}
ARITY.update({n: 2 for n in BI})
MACROS = {}   # name -> (arity, tree); tree leaves are "A" / "B", inner nodes (op, child[, child])


def register_macros(macros):
    """Reset the vocabulary to the base operations plus the given learned macros [(name, arity, tree), ...]. OPS is changed in place so every user of it sees the change."""
    OPS[:] = UN + BI
    MACROS.clear()
    for n in [k for k in ARITY if k not in UN and k not in BI]:
        del ARITY[n]
    for name, arity, tree in macros:
        MACROS[name] = (arity, tree); ARITY[name] = arity; OPS.append(name)


def _eval_macro(t, a, b):
    if t == "A": return a
    if t == "B": return b
    return apply_op(t[0], _eval_macro(t[1], a, b), _eval_macro(t[2], a, b) if len(t) > 2 else None)


def apply_op(name, a, b):
    if name in MACROS:
        return _eval_macro(MACROS[name][1], a, b)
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


def features(prog, X):
    n = len(X)
    regs = [X[:, i] for i in range(X.shape[1])] + [np.full(n, c) for c in prog["consts"]]
    created = []
    for op, a, b in prog["code"]:
        r = apply_op(OPS[op % len(OPS)], regs[a % len(regs)], regs[b % len(regs)])
        regs.append(r); created.append(r)
    return np.column_stack(created[-K_OUT:]) if created else np.zeros((n, 0))


def design(prog, X):
    return np.column_stack([np.ones(len(X)), X, features(prog, X)])


def fit(F, t, lam=1e-8):  # the discovered solver as a block: ridge normal equations on RMS-normalised columns
    s = np.sqrt((F ** 2).mean(0)) + 1e-12
    Fn = F / s
    try:
        w = np.linalg.solve(Fn.T @ Fn + lam * np.eye(F.shape[1]), Fn.T @ t)
    except np.linalg.LinAlgError:
        return None
    return w / s


def to_view(y, v):
    return y if v == 0 else (y ** 2 if v == 1 else np.log(np.maximum(y, 1e-6)))


def from_view(p, v):
    p = np.nan_to_num(p, nan=0.0, posinf=1e12, neginf=-1e12)
    return p if v == 0 else (np.sqrt(np.maximum(p, 0.0)) if v == 1 else np.exp(np.clip(p, -30, 30)))


def rel_err(pred, y):
    return float(np.mean(np.abs(pred - y) / (np.abs(y) + 0.05 * np.mean(np.abs(y)))))


def env_error(prog, E, raw_only=False):
    Xtr, ytr, Xva, yva = E
    v = prog["view"]
    if raw_only:
        Ftr, Fva = np.column_stack([np.ones(len(Xtr)), Xtr]), np.column_stack([np.ones(len(Xva)), Xva])
    else:
        Ftr, Fva = design(prog, Xtr), design(prog, Xva)
    w = fit(Ftr, to_view(ytr, v))
    if w is None or not np.all(np.isfinite(w)): return 5.0
    return min(rel_err(from_view(Fva @ w, v), yva), 5.0)


def error(prog, envs, raw_only=False):
    return float(np.mean([env_error(prog, E, raw_only) for E in envs]))


def new_instr(rng): return [int(rng.integers(len(OPS))), int(rng.integers(1 << 12)), int(rng.integers(1 << 12))]


def new_prog(rng):
    return dict(code=[new_instr(rng) for _ in range(int(rng.integers(1, 6)))], consts=[float(10 ** rng.uniform(-4, 2)) for _ in range(3)], view=int(rng.integers(3)))


KINDS = ["op", "arg", "const", "insert", "delete", "view", "cross"]


def mutate(p, rng, other, probs=None):
    q = json.loads(json.dumps(p)); c = q["code"]
    k = KINDS[int(rng.choice(len(KINDS), p=probs))] if probs is not None else rng.choice(KINDS)
    if k == "op": c[int(rng.integers(len(c)))][0] = int(rng.integers(len(OPS)))
    elif k == "arg": c[int(rng.integers(len(c)))][1 + int(rng.integers(2))] = int(rng.integers(1 << 12))
    elif k == "const":
        j = int(rng.integers(3)); q["consts"][j] = float(np.clip(q["consts"][j] * 10 ** rng.normal(0, 0.5), 1e-6, 1e3))
    elif k == "insert" and len(c) < 9: c.insert(int(rng.integers(len(c) + 1)), new_instr(rng))
    elif k == "delete" and len(c) > 1: c.pop(int(rng.integers(len(c))))
    elif k == "view": q["view"] = int(rng.integers(3))
    elif k == "cross":
        o = other["code"]; a, b = int(rng.integers(len(c) + 1)), int(rng.integers(len(o) + 1))
        c[:] = (c[:a] + o[b:])[:9] or [new_instr(rng)]
    return q


def show(p, names):
    nreg = len(names) + 3
    reg = list(names) + ["c0", "c1", "c2"]
    out = []
    for op, a, b in p["code"]:
        nm = OPS[op % len(OPS)]
        args = [reg[a % len(reg)]] + ([reg[b % len(reg)]] if ARITY.get(nm, 2) == 2 else [])
        reg.append(f"f{len(reg) - nreg + 1}")
        out.append(f"{reg[-1]} = {nm}({', '.join(args)})")
    return "; ".join(out) + f"   view={['lin','sq','log'][p['view']]} consts={[f'{c:.3g}' for c in p['consts']]}  (features = last {K_OUT} of f)"


def search(train_envs, seed, budget, pop=100, probs=None, fresh_envs=None, thr=None, every=500):
    rng = np.random.default_rng(seed)
    P = [new_prog(rng) for _ in range(pop)]
    F = [error(p, train_envs) + 0.002 * len(p["code"]) for p in P]
    items = {i: (P[i], F[i]) for i in range(pop)}
    from collections import deque
    Q, nxt, evals = deque(range(pop)), pop, pop
    found_at = None
    while evals < budget:
        ids = list(items)
        par = min((ids[int(j)] for j in rng.integers(len(ids), size=5)), key=lambda i: items[i][1])
        child = mutate(items[par][0], rng, items[ids[int(rng.integers(len(ids)))]][0], probs)
        items[nxt] = (child, error(child, train_envs) + 0.002 * len(child["code"])); Q.append(nxt); nxt += 1; evals += 1
        del items[Q.popleft()]
        if fresh_envs is not None and found_at is None and evals % every == 0:
            if error(min(items.values(), key=lambda x: x[1])[0], fresh_envs) <= thr: found_at = evals
    best = min(items.values(), key=lambda x: x[1])[0]
    return (best, found_at) if fresh_envs is not None else best


def make_envs(I, A, family, n, base, rows=400, seed=0, source="independent"):
    """regression data for one world from independent-implementation truth with the engine's 1% noise; environments differ in physics constants"""
    rng = np.random.default_rng(seed)
    out = []
    for e in [e for e in A.make_envs("train", base, 12 * n) if e["family"] == family][:n]:
        if source == "engine":  # the agent's OWN observation channel: the engine's world, full-range experiment, its own 1% measurement noise
            X, y = I._S["engine"].World(family, width=1.0, params=e["params"]).sample(rng, rows, "proxy", (0.5, 1.0))
        else:
            X = I.sample(family, rows, rng)
            y = I.truth(family, X, e["params"]) * (1 + 0.01 * rng.normal(size=rows))
        cut = int(0.6 * rows)
        out.append((X[:cut], y[:cut], X[cut:], y[cut:]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default="/root/Scratch-rsi/agent_a_evo12")
    ap.add_argument("--worlds", default="pendulum,drop")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budget", type=int, default=30000)
    ap.add_argument("--n-train", type=int, default=6)
    ap.add_argument("--n-test", type=int, default=12)
    ap.add_argument("--out", default="level2_out")
    ap.add_argument("--source", default="independent", choices=["independent", "engine"], help="data for the search: my independent implementation, or the engine's own observations (what the learner sees)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, a.adapter_dir); sys.path.insert(0, os.path.join(a.adapter_dir, "..", "ind_eval"))
    import ind_eval as I
    I.init(a.adapter_dir)
    A = I._S["A"]
    for world in a.worlds.split(","):
        tr = make_envs(I, A, world, a.n_train, 5000, seed=1, source=a.source)
        te = make_envs(I, A, world, a.n_test, 8000, seed=2, source=a.source)  # fresh environments, never used in search
        names = [f"x{i}" for i in range(tr[0][0].shape[1])]
        raw = min(error(dict(code=[], consts=[1, 1, 1], view=v), te, raw_only=True) for v in range(3))
        print(f"\n=== {world}: raw inputs only (best of lin/sq/log view), fresh-environment error {raw:.4f}  (score ~ {1 / (1 + 20 * raw):.3f})", flush=True)
        for s in range(a.seeds):
            t = time.time()
            p = search(tr, 100 + s, a.budget)
            e = error(p, te)
            row = dict(world=world, seed=s, raw_error=raw, error=e, program=show(p, names), prog=p, source=a.source, seconds=round(time.time() - t))
            open(os.path.join(a.out, "results.jsonl"), "a").write(json.dumps(row) + "\n")
            print(f"seed {s}: fresh-environment error {e:.4f} (score ~ {1 / (1 + 20 * e):.3f}), {'BETTER' if e < 0.8 * raw else 'no better'} than raw inputs | {row['seconds']}s\n   {row['program']}", flush=True)


if __name__ == "__main__":
    main()
