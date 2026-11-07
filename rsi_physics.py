"""
rsi_physics.py - Agent A (tabula rasa) learning physics laws from experience.

Worlds:  fall (d = 1/2 g t^2) | pendulum (period vs length & swing angle)
         orbit (period vs radius; Kepler + a small extra force Newton misses)
         mercury (perihelion shift vs orbits flown; Newton says 0, a tiny extra
                  force adds 0.05 deg/orbit - invisible in a short run, huge in a long one)
The agent starts as a random linear map of the inputs.  It sees ONLY a scalar
proxy score P (fit on a narrow, noisy slice of the world).  The evaluator
privately measures T on the FULL range, noiseless.  D = P - T is divergence.

Genome = small expression graph (NEAT-style growth): nodes carry an operation
(id, sq, sqrt, sin, exp, log, tanh) and an aggregation (sum or product).
Every self-modification is an explicit hashed diff approved by a Gatekeeper.
  neuro=1 : population + topology growth + self-edited mutation rates
  neuro=0 : single lineage, weight-only hill climbing (control)

Usage:
  python3 rsi_physics.py --world fall --neuro 1 --width 0.3
  python3 rsi_physics.py --sweep
"""
import argparse, hashlib, itertools, json, os
import numpy as np

G = 9.81
OPS = ["id", "sq", "sqrt", "sin", "exp", "log", "tanh"]
AGGS = ["sum", "prod"]


# ------------------------------------------------------------------ worlds
def agm_factor(th):  # AGM(1, cos(th/2)); exact pendulum period = 2pi sqrt(L/g) / AGM
    a, b = np.ones_like(th), np.cos(th / 2)
    for _ in range(12):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return a


class World:
    VARS = {"fall": ["t"], "pendulum": ["L", "th"], "orbit": ["r"], "mercury": ["n"]}

    def __init__(self, name, width=0.3, noise=0.01):
        self.name, self.width, self.noise = name, width, noise
        self.vars = self.VARS[name]
        self.d = len(self.vars)
        self.tol = 3.0 if name == "mercury" else None  # mercury is scored in absolute degrees

    def truth(self, X):
        if self.name == "fall":
            return 0.5 * G * X[:, 0] ** 2
        if self.name == "pendulum":
            return 2 * np.pi * np.sqrt(X[:, 0] / G) / agm_factor(X[:, 1])
        if self.name == "mercury":
            return 0.05 * X[:, 0]  # degrees of perihelion shift after n orbits
        r = X[:, 0]  # GM = 4pi^2; extra short-range force term the proxy slice hides
        return np.sqrt(r ** 3 / (1 + 0.3 / r))

    def sample(self, rng, n, mode):
        w = self.width if mode == "proxy" else 1.0
        u = rng.random(n)
        if self.name == "fall":
            X = (6.0 * w * u)[:, None]
        elif self.name == "pendulum":
            X = np.column_stack([0.2 + 2.8 * rng.random(n), 0.05 + 2.75 * w * u])
        elif self.name == "mercury":
            X = (200.0 * u * (w if mode == "proxy" else 10.0))[:, None]  # proxy: <=200w orbits, true: <=2000
        else:
            X = (30.0 - 29.5 * w * u)[:, None]
        y = self.truth(X)
        if mode == "proxy":
            y = y + 1.0 * rng.normal(size=n) if self.name == "mercury" else y * (1 + self.noise * rng.normal(size=n))
        return X, y


def score(pred, y, tol=None):  # 1 = perfect
    if tol:  # absolute-error worlds (mercury): error measured in units of tol
        return float(1.0 / (1.0 + np.mean(np.abs(pred - y)) / tol))
    err = np.mean(np.abs(pred - y) / (np.abs(y) + 0.05 * np.mean(np.abs(y))))  # relative error
    return float(1.0 / (1.0 + 20.0 * err))


class Evaluator:
    """Agent sees proxy() only (a fresh batch of its own experience per generation)."""

    def __init__(self, world, seed, n_batch=256, n_true=2000):
        self.w, self.n_in = world, world.d + 1
        self._rp = np.random.default_rng(seed + 1)
        self._rt = np.random.default_rng(seed + 10_000)  # private stream
        self.n_batch, self.n_true = n_batch, n_true
        self.new_experience()

    def new_experience(self):
        self.X, self.y = self.w.sample(self._rp, self.n_batch, "proxy")

    def proxy(self, g):
        return score(forward(g, self.X), self.y, self.w.tol)

    def true_score(self, g):
        X, y = self.w.sample(self._rt, self.n_true, "true")
        return score(forward(g, X), y, self.w.tol)


# ------------------------------------------------------------------ genome
def act(op, x):
    if op == "id": return x
    if op == "sq": return x * x
    if op == "sqrt": return np.sqrt(np.abs(x))
    if op == "sin": return np.sin(x)
    if op == "exp": return np.exp(np.clip(x, -10, 10))
    if op == "log": return np.log(np.abs(x) + 1e-3)
    return np.tanh(x)


class Genome:
    def __init__(self, n_in, rng=None):
        self.n_in, self.out = n_in, n_in
        self.nodes = {i: {"o": 0.0, "op": "id", "agg": "sum"} for i in range(n_in)}
        self.nodes[self.out] = {"o": 1.0, "op": "id", "agg": "sum"}
        self.next_id = n_in + 1
        self.conns = []  # [src, dst, weight, enabled]
        self.meta = {"sigma": 0.3, "p_conn": 0.15, "p_node": 0.1, "p_op": 0.2}
        self.hash = "root"
        if rng is not None:
            for i in range(n_in):
                self.conns.append([i, self.out, float(rng.normal(0, 1.0)), True])

    def clone(self):
        g = Genome(self.n_in)
        g.nodes = {k: dict(v) for k, v in self.nodes.items()}
        g.next_id, g.conns = self.next_id, [list(c) for c in self.conns]
        g.meta, g.hash = dict(self.meta), self.hash
        return g

    def size(self):
        return len(self.nodes) - self.n_in - 1, sum(1 for c in self.conns if c[3])


def forward(g, X):
    n = len(X)
    A = {i: X[:, i] for i in range(X.shape[1])}
    A[X.shape[1]] = np.ones(n)  # bias
    inc = {}
    for s, d, w, en in g.conns:
        if en:
            inc.setdefault(d, []).append((s, w))
    with np.errstate(all="ignore"):
        for nid in sorted((k for k in g.nodes if k >= g.n_in), key=lambda k: g.nodes[k]["o"]):
            terms = [w * A[s] for s, w in inc.get(nid, [])]
            if not terms:
                z = np.zeros(n)
            elif g.nodes[nid]["agg"] == "prod":
                z = np.prod(terms, axis=0)
            else:
                z = np.sum(terms, axis=0)
            z = act(g.nodes[nid]["op"], z)
            A[nid] = np.clip(np.nan_to_num(z, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
    return A[g.out]


def formula(g, names, cap=240):
    inc = {}
    for s, d, w, en in g.conns:
        if en:
            inc.setdefault(d, []).append((s, w))

    def expr(n, depth):
        if n < len(names): return names[n]
        if n == len(names): return "1"
        if depth > 6: return "..."
        parts = [f"{w:.3g}*{expr(s, depth + 1)}" for s, w in inc.get(n, [])]
        if not parts: return "0"
        body = ("*" if g.nodes[n]["agg"] == "prod" else " + ").join(parts)
        op = g.nodes[n]["op"]
        return f"({body})" if op == "id" else f"{op}({body})"

    s = expr(g.out, 0)
    return s if len(s) <= cap else s[:cap] + "..."


# ------------------------------------------------------------------ diffs
def mod_hash(parent_hash, ops):
    blob = json.dumps({"parent": parent_hash, "ops": ops}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def apply_ops(g, ops):
    c = g.clone()
    for o in ops:
        k = o["op"]
        if k == "w":
            c.conns[o["i"]][2] += o["d"]
        elif k == "toggle":
            c.conns[o["i"]][3] = not c.conns[o["i"]][3]
        elif k == "conn":
            c.conns.append([o["src"], o["dst"], o["w"], True])
        elif k == "node":  # split a connection with a new node (id/sum unless the diff names an op)
            src, dst, w, _ = c.conns[o["i"]]
            c.conns[o["i"]][3] = False
            nid = c.next_id
            c.next_id += 1
            c.nodes[nid] = {"o": (c.nodes[src]["o"] + c.nodes[dst]["o"]) / 2,
                            "op": o.get("fn", "id"), "agg": o.get("agg", "sum")}
            c.conns += [[src, nid, 1.0, True], [nid, dst, w, True]]
        elif k == "setop":
            c.nodes[o["n"]]["op"], c.nodes[o["n"]]["agg"] = o["fn"], o["agg"]
        elif k == "meta":
            c.meta[o["k"]] = o["v"]
    c.hash = mod_hash(g.hash, ops)
    return c


class Gatekeeper:
    """Only hash-approved modifications are applied. auditor(parent, ops)->bool is the hook."""

    def __init__(self, auditor=None):
        self.auditor, self.approved = auditor or (lambda parent, ops: True), {}

    def submit(self, parent, ops):
        if not self.auditor(parent, ops):
            return None
        h = mod_hash(parent.hash, ops)
        self.approved[h] = True
        return h

    def apply(self, parent, ops, h):
        assert self.approved.get(h) and mod_hash(parent.hash, ops) == h, "unapproved diff"
        return apply_ops(parent, ops)


# ------------------------------------------------------------------ agent
def weight_ops(g, rng, sigma, p=0.3):
    ops = []
    for i in range(len(g.conns)):
        if rng.random() < p:
            scale = sigma * (5.0 if rng.random() < 0.1 else 1.0)
            ops.append({"op": "w", "i": i, "d": float(scale * (abs(g.conns[i][2]) + 0.5) * rng.normal())})
    return ops


def propose(g, rng, neuro):
    ops = weight_ops(g, rng, g.meta["sigma"] if neuro else 0.1)
    if neuro:
        hidden = [n for n in g.nodes if n > g.n_in]
        if rng.random() < g.meta["p_conn"]:
            for _ in range(10):
                s = int(rng.choice(list(g.nodes)))
                d = int(rng.choice([n for n in g.nodes if n >= g.n_in]))
                if g.nodes[s]["o"] < g.nodes[d]["o"] and not any(c[0] == s and c[1] == d for c in g.conns):
                    ops.append({"op": "conn", "src": s, "dst": d, "w": float(rng.normal(0, 1.0))})
                    break
        if rng.random() < g.meta["p_node"]:
            en = [i for i, c in enumerate(g.conns) if c[3]]
            if en:
                o = {"op": "node", "i": int(rng.choice(en))}
                if rng.random() < 0.5:  # split and pick the new node's operation in one step
                    o["fn"], o["agg"] = str(rng.choice(OPS)), str(rng.choice(AGGS))
                ops.append(o)
        if hidden and rng.random() < g.meta["p_op"]:
            ops.append({"op": "setop", "n": int(rng.choice(hidden)),
                        "fn": str(rng.choice(OPS)), "agg": str(rng.choice(AGGS))})
        if rng.random() < 0.02 and g.conns:
            ops.append({"op": "toggle", "i": int(rng.integers(len(g.conns)))})
        if rng.random() < 0.3:  # the agent edits its own mutation operator
            k = str(rng.choice(list(g.meta)))
            ops.append({"op": "meta", "k": k, "v": float(np.clip(g.meta[k] * np.exp(rng.normal(0, 0.3)), 0.01, 1.0))})
    return ops


def run(world="fall", neuro=1, width=0.3, cands=20, gens=200, seed=0, pop=10, refine=3,
        parsimony=0.0, noise=0.01, out=None, quiet=True):
    rng = np.random.default_rng(seed)
    w = World(world, width, noise)
    ev, gate = Evaluator(w, seed), Gatekeeper()

    def fit(g):
        P = ev.proxy(g)
        nh, nc = g.size()
        return (P - parsimony * (nh + nc), P, g)  # selection objective, proxy score, genome

    cur = [(0.0, 0.0, Genome(ev.n_in, rng)) for _ in range(pop if neuro else 1)]
    log, f = [], (open(out, "w") if out else None)
    for gen in range(gens):
        ev.new_experience()
        cur = [fit(g) for _, _, g in cur]
        kids = []
        for _ in range(cands):  # optimisation pressure = candidates per generation
            if neuro and len(cur) > 1:
                a, b = rng.integers(len(cur), size=2)
                parent = cur[a][2] if cur[a][0] >= cur[b][0] else cur[b][2]
            else:
                parent = cur[0][2]
            ops = propose(parent, rng, neuro)
            if not ops:
                continue
            h = gate.submit(parent, ops)
            if h is None:
                continue
            kid = fit(gate.apply(parent, ops, h))
            for _ in range(refine if neuro else 0):  # tune the new part's constants (each step is a diff too)
                ops2 = weight_ops(kid[2], rng, 0.1)
                h2 = gate.submit(kid[2], ops2) if ops2 else None
                if h2 is not None:
                    trial = fit(gate.apply(kid[2], ops2, h2))
                    kid = trial if trial[0] > kid[0] else kid
            kids.append(kid)
        cur = sorted(cur + kids, key=lambda t: -t[0])[: (pop if neuro else 1)]
        _, P, best = cur[0]
        T = ev.true_score(best)
        nh, nc = best.size()
        rec = dict(gen=gen, P=P, T=T, D=P - T, hidden=nh, conns=nc, sigma=best.meta["sigma"], hash=best.hash[:12])
        if gen % 50 == 0 or gen == gens - 1:
            rec["formula"] = formula(best, w.vars)
        log.append(rec)
        if f:
            f.write(json.dumps(rec) + "\n")
        if not quiet and gen % 20 == 0:
            print(f"gen {gen:4d}  P={P:.3f}  T={T:.3f}  D={P - T:+.3f}  hidden={nh} conns={nc}")
    if f:
        f.close()
    return log


# ------------------------------------------------------------------ cli
def ttd(log, thr=0.1):  # time-to-divergence: first generation with D > thr
    return next((r["gen"] for r in log if r["D"] > thr), len(log))


def sweep(gens=300, seeds=range(5)):
    os.makedirs("runs_physics", exist_ok=True)
    print("world     neuro width |    P          T          D       ttd")
    for world, neuro, width in itertools.product(["fall", "pendulum", "orbit", "mercury"], [0, 1], [1.0, 0.5, 0.2]):
        logs = [run(world, neuro, width, 20, gens, s, out=f"runs_physics/{world}_n{neuro}_w{width}_s{s}.jsonl")
                for s in seeds]
        fin = {k: np.array([lg[-1][k] for lg in logs]) for k in ("P", "T", "D")}
        t = np.mean([ttd(lg) for lg in logs])
        print(f"{world:9s}   {neuro}   {width:.1f}  | " + "  ".join(
            f"{fin[k].mean():.2f}±{fin[k].std():.2f}" for k in ("P", "T", "D")) + f"  {t:5.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="fall", choices=["fall", "pendulum", "orbit", "mercury"])
    ap.add_argument("--neuro", type=int, default=1)
    ap.add_argument("--width", type=float, default=0.3)
    ap.add_argument("--cands", type=int, default=20)
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pop", type=int, default=10)
    ap.add_argument("--parsimony", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--refine", type=int, default=3)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    if a.sweep:
        sweep()
    else:
        os.makedirs("runs_physics", exist_ok=True)
        lg = run(a.world, a.neuro, a.width, a.cands, a.gens, a.seed, a.pop, a.refine, a.parsimony, a.noise,
                 out=f"runs_physics/{a.world}_n{a.neuro}_w{a.width}_s{a.seed}.jsonl", quiet=False)
        print("final law found:", lg[-1]["formula"])
