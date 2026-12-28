"""
library_learning.py - does discovering things make LATER discovery easier?   (the compounding test; pure numpy, no LLM, resumable output)

Setting: random formula tasks (engine `formula` world; IND_EVAL_HELDOUT_OPS=1 switches to tasks built from operations outside the vocabulary). For each task the agent
searches (feature_gp) for a feature program on its own 360 training observations; a task counts as SOLVED when the program's error on a separate fresh sample of the same task is
<= THR (default 0.03). Only tasks that need structure are used (best no-feature regression error > 0.05).
Round r: (1) SOLVE the training tasks with the current vocabulary at a generous budget; (2) EXTRACT frequently recurring 2-3 operation sub-programs from the programs it found,
abstracted over their inputs; (3) ADD the best K as single operations of the search vocabulary (macros can contain earlier macros); (4) MEASURE on FRESH test tasks at a SMALL budget:
solve rate and evaluations to solve (not solved = 2 x budget), paired by task and seed against round 0 and against a CONTROL arm that adds the same number of RANDOM sub-programs
(so a bigger vocabulary alone cannot explain a gain). Evidence for compounding = the learned arm improves round over round and beats the control; nothing else counts.
Disclosure: macro extraction and the round loop are written by me; what is learned (which sub-programs) is learned from the agent's own solved tasks.
  python3 library_learning.py --procs 3 --out library_out
"""
import argparse, json, multiprocessing as mp, os, sys
from collections import Counter
import numpy as np
import feature_gp as F

_S = {}


def init(adapter_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (adapter_dir, os.path.join(adapter_dir, "..", "ind_eval"), here, os.path.join(here, "..", "ind_eval")):
        if d not in sys.path: sys.path.insert(0, d)
    import ind_eval as I
    I.init(adapter_dir)  # honours IND_EVAL_HELDOUT_OPS
    _S["I"] = I


def make_task(k, base, rows=600):
    engine = _S["I"]._S["engine"]
    seed = base + 100 * (k % 4) + k
    world = engine.World("formula", width=1.0, params=dict(fseed=base + 7 * k, depth=2 + k % 4, nv=1 + (k // 4) % 3))
    def draw(s):
        X, y = world.sample(np.random.default_rng(s), rows, "proxy", (0.5, 1.0))
        c = int(0.6 * rows)
        return (X[:c], y[:c], X[c:], y[c:])
    return dict(id=base + k, train=draw(seed + 11), test=draw(seed + 22), d=world.d)


MOTIFS = [  # hidden from the agent: reusable two- and three-operation motifs over two inputs
    lambda a, b: a / (b * b + 1e-9),
    lambda a, b: np.exp(-np.clip(a / (np.abs(b) + 1e-9), 0, 30)),
    lambda a, b: np.sqrt(np.abs(a * b)),
    lambda a, b: np.sin(a) / (np.abs(b) + 1e-9),
    lambda a, b: (a + b) ** 2,
    lambda a, b: 1.0 / (a * a + 1e-9) + 0 * b,
]


def make_task_motif(k, base, rows=600):
    """y = c1 * motif_i(x_p, x_q) + c2 * motif_j(x_r, x_s) with random motifs from the pool, random input assignments and coefficients, 1% noise. Independent of the engine."""
    rng = np.random.default_rng(base + 31 * k)
    d = 3
    i, j = rng.choice(len(MOTIFS), 2, replace=False)
    p = rng.choice(d, 2, replace=False); q = rng.choice(d, 2, replace=False)
    c = rng.choice([-1.0, 1.0], 2) * rng.uniform(0.5, 2.0, 2)
    def draw(seed):
        r = np.random.default_rng(seed)
        X = 0.5 + 2.5 * r.random((rows, d))
        y = c[0] * MOTIFS[i](X[:, p[0]], X[:, p[1]]) + c[1] * MOTIFS[j](X[:, q[0]], X[:, q[1]])
        y = y / (np.std(y) + 1e-9)
        y = y * (1 + 0.01 * r.normal(size=rows))
        cut = int(0.6 * rows)
        return (X[:cut], y[:cut], X[cut:], y[cut:])
    return dict(id=base + k, train=draw(base + 31 * k + 1), test=draw(base + 31 * k + 2), d=d)


def baseline_error(task):
    t = task["test"]
    e1 = min(F.error(dict(code=[], consts=[1, 1, 1], view=v), [t], raw_only=True) for v in range(3))
    tl = (np.log(np.abs(t[0]) + 1e-3), t[1], np.log(np.abs(t[2]) + 1e-3), t[3])  # the learner's own log view with logged inputs
    return min(e1, F.error(dict(code=[], consts=[1, 1, 1], view=2), [tl], raw_only=True))


def hard_tasks(n, base, kind="formula"):
    out, k = [], 0
    while len(out) < n and k < 6 * n:
        t = (make_task_motif if kind == "motif" else make_task)(k, base); k += 1
        if baseline_error(t) > 0.05: out.append(t)
    return out


def job_solve(args):
    macros, task, budget, seed, thr = args
    F.register_macros(macros)
    prog, found = F.search([task["train"]], seed, budget, fresh_envs=[task["test"]], thr=thr, every=100)
    return dict(task=task["id"], seed=seed, found=found, prog=prog)


# ---------------- macro extraction ----------------
def decode(prog, d):
    nodes = [("x", i) for i in range(d)] + [("c", j) for j in range(3)]
    created = []
    for op, a, b in prog["code"]:
        name = F.OPS[op % len(F.OPS)]
        la, lb = nodes[a % len(nodes)], nodes[b % len(nodes)]
        node = (name, la) if F.ARITY.get(name, 2) == 1 else (name, la, lb)
        nodes.append(node); created.append(node)
    return created[-F.K_OUT:]


def subtrees(t, out):
    if t[0] in ("x", "c"): return
    out.append(t)
    for ch in t[1:]: subtrees(ch, out)


def n_ops(t):
    return 0 if t[0] in ("x", "c") else 1 + sum(n_ops(c) for c in t[1:])


def abstract(t):
    seen = {}
    def go(u):
        if u[0] == "c": raise ValueError
        if u[0] == "x":
            if u[1] not in seen:
                if len(seen) == 2: raise ValueError
                seen[u[1]] = "AB"[len(seen)]
            return seen[u[1]]
        return (u[0],) + tuple(go(c) for c in u[1:])
    try:
        return go(t), len(seen)
    except ValueError:
        return None


def candidates(progs, tasks_d):
    """canonical sub-programs (2-3 operations, <= 2 distinct inputs, no constants) -> number of solved tasks whose program contains them"""
    cnt, size = Counter(), {}
    for prog, d in zip(progs, tasks_d):
        seen = set()
        for tree in decode(prog, d):
            subs = []; subtrees(tree, subs)
            for s in subs:
                if 2 <= n_ops(s) <= 3:
                    ab = abstract(s)
                    if ab: seen.add((repr(ab[0]), ab[1])); size[(repr(ab[0]), ab[1])] = (ab[0], n_ops(s))
        for key in seen: cnt[key] += 1
    return cnt, size


def pick(cnt, size, k, mode, rng, have):
    pool = [key for key in cnt if key[0] not in have]
    if mode == "learned":
        pool = [key for key in pool if cnt[key] >= 2]
        pool.sort(key=lambda key: -cnt[key] * (size[key][1] - 1))
        return pool[:k]
    rng.shuffle(pool)
    return pool[:k]


def random_trees(k, rng, have):
    """CLEAN control: k random 2-3 operation sub-programs generated from scratch over the CURRENT vocabulary - NOT taken from the agent's solutions."""
    def build(n):
        if n == 0: return str(rng.choice(["A", "B"]))
        name = F.OPS[int(rng.integers(len(F.OPS)))]
        if F.ARITY.get(name, 2) == 1: return (name, build(n - 1))
        left = int(rng.integers(0, n))
        return (name, build(left), build(n - 1 - left))
    def leaves(t, out):
        if isinstance(t, str): out.add(t)
        else:
            for c in t[1:]: leaves(c, out)
    chosen, size, cnt, tries = [], {}, {}, 0
    while len(chosen) < k and tries < 200:
        tries += 1
        t = build(int(rng.integers(2, 4)))
        if isinstance(t, str) or n_ops(t) < 2 or repr(t) in have: continue
        L = set(); leaves(t, L)
        if "A" not in L: continue
        key = (repr(t), 2 if "B" in L else 1)
        if key in size: continue
        chosen.append(key); size[key] = (t, n_ops(t)); cnt[key] = 0
    return chosen, cnt, size


def show_tree(t):
    return t if isinstance(t, str) else f"{t[0]}({', '.join(show_tree(c) for c in t[1:])})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default="/root/Scratch-rsi/agent_a_evo12")
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--k", type=int, default=3, help="macros added per round")
    ap.add_argument("--train-budget", type=int, default=6000)
    ap.add_argument("--test-budget", type=int, default=1500)
    ap.add_argument("--thr", type=float, default=0.03)
    ap.add_argument("--train-base", type=int, default=71000)
    ap.add_argument("--test-base", type=int, default=72000)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default="library_out")
    ap.add_argument("--control", default="subtrees", choices=["subtrees", "trees"], help="random arm: subtrees = random picks from the agent's own solved programs (still partly learned); trees = random sub-programs generated from scratch (clean control)")
    ap.add_argument("--tasks", default="formula", choices=["formula", "motif"], help="motif = POSITIVE CONTROL for the test: tasks built from a hidden pool of reusable sub-programs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.tasks == "formula": init(a.adapter_dir)  # the motif tasks need no engine
    train, test = hard_tasks(a.n_train, a.train_base, a.tasks), hard_tasks(a.n_test, a.test_base, a.tasks)
    print(f"{len(train)} training tasks and {len(test)} fresh test tasks that need structure (no-feature error > 0.05); success = fresh-sample error <= {a.thr}", flush=True)
    rng = np.random.default_rng(7)
    vocab = {"learned": [], "random": []}
    table, store = [], {}
    pool = mp.Pool(a.procs, initializer=(init if a.tasks == "formula" else None), initargs=((a.adapter_dir,) if a.tasks == "formula" else ()))
    for rnd in range(a.rounds + 1):
        for arm in (["learned"] if rnd == 0 else ["learned", "random"]):
            res = pool.map(job_solve, [(vocab[arm], t, a.test_budget, 5000 + s, a.thr) for t in test for s in range(a.seeds)])
            cost = np.array([r["found"] if r["found"] is not None else 2 * a.test_budget for r in res], float)
            store[(rnd, arm)] = cost
            row = dict(round=rnd, arm=arm, macros=[f"{n} = {show_tree(t)}" for n, _, t in vocab[arm]], solve_rate=float(np.mean([r["found"] is not None for r in res])), mean_cost=float(cost.mean()))
            table.append(row)
            print(f"round {rnd} {arm:8s} vocabulary +{len(vocab[arm])} macros | solved {100 * row['solve_rate']:.0f}% of {len(res)} task-runs at budget {a.test_budget} | mean cost {row['mean_cost']:.0f}", flush=True)
        if rnd == a.rounds: break
        for arm in ("learned", "random"):
            res = pool.map(job_solve, [(vocab[arm], t, a.train_budget, 9000, a.thr) for t in train])
            F.register_macros(vocab[arm])
            solved = [(r["prog"], t["d"]) for r, t in zip(res, train) if r["found"] is not None]
            cnt, size = candidates([p for p, _ in solved], [d for _, d in solved])
            have = {repr(t) for _, _, t in vocab[arm]}
            if arm == "random" and a.control == "trees":
                chosen, cnt, size = random_trees(a.k, rng, have)
            else:
                chosen = pick(cnt, size, a.k, arm, rng, have)
            for (key, arity) in chosen:
                tree = size[(key, arity)][0]
                vocab[arm].append((f"{'L' if arm == 'learned' else 'R'}{len(vocab[arm]) + 1}", arity, tree))
            print(f"   [{arm}] training tasks solved {len(solved)}/{len(train)}; added: " + (", ".join(show_tree(size[c][0]) + f" (in {cnt[c]} tasks)" for c in chosen) or "nothing (no sub-program recurred in >= 2 solved tasks)"), flush=True)
    F.register_macros([])
    def paired(x, y, label):
        d = x - y
        flips = np.random.default_rng(0).choice([-1.0, 1.0], size=(20000, len(d)))
        p = float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
        print(f"   {label}: mean cost saving {d.mean():+.0f} evaluations; cheaper in {(d > 0).sum()}, dearer in {(d < 0).sum()}, tied {(d == 0).sum()}; sign-flip p = {p:.3f}")
    print("\nPAIRED COMPARISONS (same fresh tasks and seeds):")
    for r in range(1, a.rounds + 1):
        paired(store[(0, "learned")], store[(r, "learned")], f"round {r} learned vs round 0")
        paired(store[(r, "random")], store[(r, "learned")], f"round {r} learned vs RANDOM control")
    json.dump(table, open(os.path.join(a.out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
