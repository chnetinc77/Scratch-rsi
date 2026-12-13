"""
array_gp.py - can Agent A DISCOVER an algorithm from generic building blocks?   (no LLM, no menu of solutions)

The only large gain found in this project (+0.2 true score) came from a NEW CAPABILITY: setting the output weights by
least squares instead of random perturbation. Constant-tuning sweeps (4,847 candidates overnight) found nothing. So
this is a test of the hypothesis that discovery needs a program space with real compositional power.

Task given to the search (hidden from it: what the answer looks like): from a training matrix M (rows = observations,
columns = the features feeding the output node) and a target vector t, produce a weight vector w that predicts
HELD-OUT rows well. Building blocks are generic array operations (transpose, matrix product, matrix-vector product,
dot, add-to-diagonal, linear solve, inverse, vector arithmetic, column norms, diagonal, mean, norm, scalar arithmetic)
plus three evolvable constants. A program is a straight-line sequence of such operations; the output is its last
vector of length k. Nothing says "normal equations", "ridge" or "scaling" - those would have to be composed.
Fitness is measured on validation rows of training problems; the final score is on fresh problems never used in search.
Regret = (err - err_ols) / (1 - err_ols): 0 = as good as ordinary least squares on held-out rows, 1 = no better than w = 0,
negative = better than OLS (e.g. through regularisation).
Search variants (the "improver" of this miniature world):
  RANDOM  - random programs, no evolution
  FIXED   - evolution with fixed variation-operator probabilities
  ADAPT   - evolution whose operator probabilities are learned from the outcomes of its own experiments
"""
import argparse, json, time
import numpy as np

OPS = {  # name: (argument types, result type)
    "TR": (("mat",), "mat"), "MM": (("mat", "mat"), "mat"), "MV": (("mat", "vec"), "vec"), "DOT": (("vec", "vec"), "sca"),
    "ADDI": (("mat", "sca"), "mat"), "SOLVE": (("mat", "vec"), "vec"), "INV": (("mat",), "mat"),
    "SCALEV": (("vec", "sca"), "vec"), "ADDV": (("vec", "vec"), "vec"), "SUBV": (("vec", "vec"), "vec"),
    "MULV": (("vec", "vec"), "vec"), "DIVV": (("vec", "vec"), "vec"), "DIAG": (("mat",), "vec"),
    "COLNORM": (("mat",), "vec"), "MEAN": (("vec",), "sca"), "NORM": (("vec",), "sca"),
    "MULS": (("sca", "sca"), "sca"), "DIVS": (("sca", "sca"), "sca"), "ADDS": (("sca", "sca"), "sca")}
OPNAMES = list(OPS)
L1_OPS = {"GRAM": (("mat",), "mat"), "CORR": (("mat", "vec"), "vec")}  # coarser building blocks: M'M and M't as single operations


def set_vocab(level):
    """L0 = fine-grained primitives only; L1 = also GRAM (M'M) and CORR (M't). Used to measure how discovery cost depends on granularity."""
    global OPNAMES
    for k in L1_OPS:
        OPS.pop(k, None)
    if level == "L1":
        OPS.update(L1_OPS)
    OPNAMES = list(OPS)


# ------------------------------------------------------------------ problems
def make_problem(rng, easy=False):
    k, d = (int(rng.integers(2, 4)), int(rng.integers(1, 3))) if easy else (int(rng.integers(2, 6)), int(rng.integers(1, 4)))
    n_tr, n_va = int(rng.integers(64, 160)), 128
    X = 0.5 + 2.5 * rng.random((n_tr + n_va, d))
    cols = []
    for _ in range(k):
        x = X[:, int(rng.integers(d))]
        kind = int(rng.integers(6))
        c = [x, x * x, np.sqrt(x), np.log(x), np.sin(2 * x), x * X[:, int(rng.integers(d))]][kind]
        cols.append(c * (1.0 if easy else 10 ** rng.uniform(-2, 2.5)))  # wildly different column scales (unless easy)
    M = np.column_stack(cols)
    if not easy and rng.random() < 0.4:  # near-collinear column
        M[:, -1] = M[:, 0] * rng.uniform(0.5, 2) + 1e-2 * M[:, 0].std() * rng.normal(size=len(M))
    w = rng.normal(size=k) / (M.std(0) + 1e-9)
    t = M @ w
    t = t + 0.02 * t.std() * rng.normal(size=len(t)) + 0.05 * t.std() * np.tanh(X[:, 0] - 1.5)  # noise + misspecification
    return M[:n_tr], t[:n_tr], M[n_tr:], t[n_tr:]


def rel_err(Mv, tv, w):
    if w is None or not np.all(np.isfinite(w)):
        return 1.0
    e = np.linalg.norm(Mv @ w - tv) / (np.linalg.norm(tv) + 1e-12)
    return float(min(e, 1.0)) if np.isfinite(e) else 1.0  # worse than predicting zero counts as predicting zero


def ols(M, t):
    return np.linalg.lstsq(M, t, rcond=None)[0]


# ------------------------------------------------------------------ programs
def new_instr(rng):
    return [int(rng.integers(len(OPNAMES))), int(rng.integers(1 << 16)), int(rng.integers(1 << 16))]


def new_program(rng, L=None):
    L = L or int(rng.integers(2, 9))
    return dict(code=[new_instr(rng) for _ in range(L)], consts=[float(10 ** rng.uniform(-6, 1)) for _ in range(3)])


def run_program(prog, M, t):
    regs = {"mat": [M], "vec": [t], "sca": [np.float64(c) for c in prog["consts"]]}
    k = M.shape[1]
    last = None
    with np.errstate(all="ignore"):
        for op, a, b in prog["code"]:
            name = OPNAMES[op % len(OPNAMES)]
            argt, rt = OPS[name]
            args = []
            for typ, sel in zip(argt, (a, b)):
                pool = regs[typ]
                args.append(pool[sel % len(pool)])
            try:
                if name == "TR": r = args[0].T
                elif name == "MM": r = args[0] @ args[1]
                elif name == "GRAM": r = args[0].T @ args[0]
                elif name == "CORR": r = args[0].T @ args[1]
                elif name == "MV": r = args[0] @ args[1]
                elif name == "DOT": r = np.dot(args[0], args[1])
                elif name == "ADDI": r = args[0] + args[1] * np.eye(args[0].shape[0], args[0].shape[1])
                elif name == "SOLVE": r = np.linalg.solve(args[0], args[1])
                elif name == "INV": r = np.linalg.inv(args[0])
                elif name == "SCALEV": r = args[0] * args[1]
                elif name == "ADDV": r = args[0] + args[1]
                elif name == "SUBV": r = args[0] - args[1]
                elif name == "MULV": r = args[0] * args[1]
                elif name == "DIVV": r = args[0] / np.where(np.abs(args[1]) < 1e-12, 1e-12, args[1])
                elif name == "DIAG": r = np.diag(args[0]).copy()
                elif name == "COLNORM": r = np.sqrt((args[0] ** 2).sum(0))
                elif name == "MEAN": r = np.mean(args[0])
                elif name == "NORM": r = np.linalg.norm(args[0])
                elif name == "MULS": r = args[0] * args[1]
                elif name == "DIVS": r = args[0] / (args[1] if abs(args[1]) > 1e-12 else 1e-12)
                else: r = args[0] + args[1]
            except Exception:
                return None
            if rt == "sca":
                r = np.float64(r)
                if not np.isfinite(r):
                    return None
            elif not np.all(np.isfinite(r)):
                return None
            regs[rt].append(r)
            if rt == "vec" and r.shape == (k,):
                last = r
    return last


def show(prog):
    names, lines = {"mat": ["M"], "vec": ["t"], "sca": ["c0", "c1", "c2"]}, []
    cnt = {"mat": 1, "vec": 1, "sca": 3}
    for op, a, b in prog["code"]:
        name = OPNAMES[op % len(OPNAMES)]
        argt, rt = OPS[name]
        ar = [names[typ][sel % len(names[typ])] for typ, sel in zip(argt, (a, b))]
        new = f"{rt[0]}{cnt[rt]}"
        cnt[rt] += 1
        names[rt].append(new)
        lines.append(f"{new} = {name}({', '.join(ar)})")
    return "; ".join(lines) + "   consts=" + str([f"{c:.2g}" for c in prog["consts"]])


# ------------------------------------------------------------------ search
class Bench:
    def __init__(self, seed, n_train=30, n_test=150, shape=False, easy=False):
        self.shape = shape
        rng = np.random.default_rng(seed)
        self.train = [make_problem(rng, easy) for _ in range(n_train)]
        rt = np.random.default_rng(10_000_000 + seed)  # fresh problems never used in search
        self.test = [make_problem(rt, easy) for _ in range(n_test)]
        self.ols_tr = np.mean([rel_err(Mv, tv, ols(M, t)) for M, t, Mv, tv in self.train])
        self.ols_te = np.array([rel_err(Mv, tv, ols(M, t)) for M, t, Mv, tv in self.test])

    @classmethod
    def from_problems(cls, train, test, shape=True):
        """A benchmark built from regression sub-problems HARVESTED from the learner's own runs (instead of my synthetic generator)."""
        b = cls.__new__(cls)
        b.shape, b.train, b.test = shape, train, test
        b.ols_tr = np.mean([rel_err(Mv, tv, ols(M, t)) for M, t, Mv, tv in train])
        b.ols_te = np.array([rel_err(Mv, tv, ols(M, t)) for M, t, Mv, tv in test])
        return b

    def err(self, prog, which="train", raw=False):
        P = self.train if which == "train" else self.test
        out = []
        for M, t, Mv, tv in P:
            w = run_program(prog, M, t)
            e = rel_err(Mv, tv, w)
            if self.shape and not raw and w is not None and np.all(np.isfinite(w)):
                u = M @ w  # fitness SHAPING: also credit the right direction, with the best single rescaling fitted on training rows
                a = float(u @ t / (u @ u + 1e-12))
                e = 0.5 * e + 0.5 * rel_err(Mv, tv, a * w)
            out.append(e)
        return np.array(out)

    def fitness(self, prog):
        return float(self.err(prog).mean() + 0.002 * len(prog["code"]))

    def regret(self, prog):
        """Mean per-problem SHORTFALL against ordinary least squares on held-out rows, measured on the raw weights (no shaping).
        Each term is (err - err_ols) / max(1 - err_ols, 0.05), clipped to [0, 1]: 0 = as good as OLS, 1 = as bad as predicting zero.
        Bounded and floored on purpose: the earlier unbounded version divided by ~1e-9 on the ~1% of harvested problems where OLS itself fails."""
        e = self.err(prog, "test", raw=True)
        return float(np.mean(np.clip((e - self.ols_te) / np.maximum(1.0 - self.ols_te, 0.05), 0.0, 1.0)))


MUT = ["op", "arg", "const", "insert", "delete", "crossover"]


def mutate(prog, kind, rng, other=None):
    p = json.loads(json.dumps(prog))
    c = p["code"]
    if kind == "op":
        i = int(rng.integers(len(c))); c[i][0] = int(rng.integers(len(OPNAMES)))
    elif kind == "arg":
        i = int(rng.integers(len(c))); c[i][1 + int(rng.integers(2))] = int(rng.integers(1 << 16))
    elif kind == "const":
        j = int(rng.integers(3)); p["consts"][j] = float(np.clip(p["consts"][j] * 10 ** rng.normal(0, 0.7), 1e-8, 1e3))
    elif kind == "insert" and len(c) < 12:
        c.insert(int(rng.integers(len(c) + 1)), new_instr(rng))
    elif kind == "delete" and len(c) > 1:
        c.pop(int(rng.integers(len(c))))
    elif kind == "crossover" and other is not None:
        o = other["code"]
        a, b = int(rng.integers(len(c) + 1)), int(rng.integers(len(o) + 1))
        c[:] = (c[:a] + o[b:])[:12] or [new_instr(rng)]
        p["consts"] = [x if rng.random() < 0.5 else y for x, y in zip(p["consts"], other["consts"])]
    return p


def search(variant, seed, budget=6000, pop=60, thr=0.05, every=3, shape=False):
    rng = np.random.default_rng(seed + 777)
    B = Bench(seed, shape=shape)
    stats = {m: [1.0, 2.0] for m in MUT}  # [successes+1, tries+2] - learned only in ADAPT
    evals, found_at, best_prog, best_fit = 0, None, None, 1e9
    history = []
    if variant == "RANDOM":
        while evals < budget:
            p = new_program(rng)
            f = B.fitness(p); evals += 1
            if f < best_fit:
                best_fit, best_prog = f, p
            if evals % (every * pop) == 0:
                r = B.regret(best_prog); history.append((evals, r))
                if found_at is None and r <= thr: found_at = evals
        return dict(found_at=found_at, regret=B.regret(best_prog), prog=best_prog, history=history, ols_err=float(B.ols_te.mean()))
    P = [new_program(rng) for _ in range(pop)]
    F = [B.fitness(p) for p in P]; evals += pop
    gen = 0
    while evals < budget:
        order = np.argsort(F)
        elite = [P[i] for i in order[:2]]
        newP = elite[:]
        newF = [F[i] for i in order[:2]]
        while len(newP) < pop and evals < budget:
            i = min(rng.integers(pop, size=3), key=lambda x: F[x]); parent = P[i]
            if variant == "ADAPT":
                pr = np.array([stats[m][0] / stats[m][1] for m in MUT]); pr = 0.9 * pr / pr.sum() + 0.1 / len(MUT)
            else:
                pr = np.full(len(MUT), 1 / len(MUT))
            kind = MUT[int(rng.choice(len(MUT), p=pr))]
            other = P[int(rng.integers(pop))]
            child = mutate(parent, kind, rng, other)
            f = B.fitness(child); evals += 1
            if variant == "ADAPT":
                stats[kind][1] += 1
                if f < F[i] - 1e-9: stats[kind][0] += 1
            newP.append(child); newF.append(f)
        P, F = newP, newF
        gen += 1
        b = int(np.argmin(F))
        if F[b] < best_fit - 1e-12:
            best_fit, best_prog = F[b], P[b]
        if gen % every == 0:
            r = B.regret(P[b]); history.append((evals, r))
            if found_at is None and r <= thr: found_at = evals
    learned = {m: round(stats[m][0] / stats[m][1], 3) for m in MUT} if variant == "ADAPT" else None
    return dict(found_at=found_at, regret=B.regret(best_prog), prog=best_prog, history=history, ols_err=float(B.ols_te.mean()), learned=learned)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="RANDOM,FIXED,ADAPT")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--shape", action="store_true", help="fitness shaping: credit direction as well as scale")
    ap.add_argument("--out", default="gp_results.json")
    a = ap.parse_args()
    res = {}
    for v in a.variants.split(","):
        res[v] = []
        t0 = time.time()
        for s in range(a.seeds):
            r = search(v, s, a.budget, thr=a.thr, shape=a.shape)
            res[v].append(dict(seed=s, found_at=r["found_at"], regret=r["regret"], prog=show(r["prog"]), learned=r.get("learned"), ols_err=r["ols_err"]))
            print(f"{v:6s} seed {s}: found(regret<={a.thr}) at eval {r['found_at']}   final test regret {r['regret']:+.3f}   {time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def search_aging(seed, budget=60000, pop=150, thr=0.05, easy=True, shape=True, every=2000, deadline=None, adapt=False, bench=None, rates=None):
    """Regularised (aging) evolution: the oldest individual dies, not the worst - protects diversity from collapse."""
    rng = np.random.default_rng(seed + 4242)
    B = bench if bench is not None else Bench(seed, shape=shape, easy=easy)
    P = [new_program(rng) for _ in range(pop)]
    F = [B.fitness(p) for p in P]
    evals, found_at, hist = pop, None, []
    from collections import deque
    Q = deque(range(pop))
    items = {i: (P[i], F[i]) for i in range(pop)}
    nxt = pop
    stats = {m: [1.0, 2.0] for m in MUT}  # [successes + 1, tries + 2]: credit assignment over variation operators (used only when adapt=True)
    while evals < budget and not (deadline and time.time() > deadline):
        ids = list(items)
        cand = [ids[int(j)] for j in rng.integers(len(ids), size=5)]
        par = min(cand, key=lambda i: items[i][1])
        if adapt:  # the improver learns from the outcomes of its own experiments which variation operators pay off
            pr = np.array([stats[m][0] / stats[m][1] for m in MUT]); pr = 0.9 * pr / pr.sum() + 0.1 / len(MUT)
            kind = MUT[int(rng.choice(len(MUT), p=pr))]
        elif rates is not None:  # fixed, externally chosen operator probabilities (outer-loop meta-search)
            kind = MUT[int(rng.choice(len(MUT), p=rates))]
        else:
            kind = MUT[int(rng.integers(len(MUT)))]
        other = items[ids[int(rng.integers(len(ids)))]][0]
        child = mutate(items[par][0], kind, rng, other)
        f = B.fitness(child); evals += 1
        if adapt:
            stats[kind][1] += 1
            if f < items[par][1] - 1e-9: stats[kind][0] += 1
        items[nxt] = (child, f); Q.append(nxt); nxt += 1
        del items[Q.popleft()]
        if evals % every == 0:
            best = min(items.values(), key=lambda x: x[1])[0]
            r = B.regret(best); hist.append((evals, r))
            if found_at is None and r <= thr:
                found_at = evals
    best = min(items.values(), key=lambda x: x[1])[0]
    return dict(found_at=found_at, regret=B.regret(best), prog=best, history=hist, bench=B, learned={m: round(stats[m][0] / stats[m][1], 3) for m in MUT} if adapt else None)
