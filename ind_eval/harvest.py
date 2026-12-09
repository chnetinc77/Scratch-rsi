"""
harvest.py - collect the regression sub-problems Agent A's learner actually faces (read-only on engine/adapter; pure numpy).
Runs the baseline learner on TRAINING-range environments (never the independent evaluation environments), wraps the engine's analytic-fit hook
in this process to RECORD (activation matrix M, target t) without changing the run, and writes harvest.pkl: train problems from the first 70% of
environments, test problems from the rest; each problem is split into training rows and held-out rows.
  python3 harvest.py --envs 60 --gens 100 --out harvest.pkl
"""
import argparse, copy, pickle
import numpy as np
import ind_eval as I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default="/root/Scratch-rsi/agent_a_evo12")
    ap.add_argument("--envs", type=int, default=60)
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--per-run", type=int, default=12)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--out", default="harvest.pkl")
    a = ap.parse_args()
    I.init(a.adapter_dir)
    A, engine = I._S["A"], I._S["engine"]
    base = {"params": copy.deepcopy(A.BASE_PARAMS), "procs": copy.deepcopy(A.BASE_PROCS)}
    P = base["params"]
    alg = {k: P[k] for k in engine.DEFAULT_ALG}
    hooks = engine.Hooks({name: A.fn(base["procs"][name], lo, hi) for name, (v, lo, hi) in A.PROCS.items()})
    envs = A.make_envs("train", a.seed_base, a.envs)  # training ranges and seeds, disjoint from the independent evaluation set
    cur, orig = [], engine.lsq_ops

    def recorder(g, X, y, ridge=1e-6):
        sp = engine.SPACES[int(g.meta.get("space", 0))]
        Xt = np.log(np.abs(X) + 1e-3) if (sp == "log" and g.meta.get("inmask") is None) else X
        cols = [i for i, c in enumerate(g.conns) if c[3] and c[1] == g.out]
        if len(cols) >= 2:
            A_ = engine.forward_all(g, Xt)
            M = np.column_stack([A_[g.conns[i][0]] for i in cols])
            t = {"lin": y, "sq": y ** 2, "sqrt": np.sqrt(np.maximum(y, 0.0)), "log": np.log(np.maximum(y, 1e-6))}[sp]
            if np.all(np.isfinite(M)) and np.all(np.isfinite(t)) and len(M) >= 40:
                cur.append((M.copy(), t.copy()))
        return []  # no edit: the run proceeds as the baseline would (one refinement step skipped)

    engine.lsq_ops = recorder
    per_env = []
    try:
        for e in envs:
            cur.clear()
            engine.run(e["family"], 1, 1.0, P["cands"], a.gens, e["seed"], pop=P["pop"], refine=3, choose=1, audit=8, spaces=1, protect=P["protect"],
                       parsimony=P["parsimony"], alg=alg, params=e["params"], hooks=hooks, max_evals=110 * a.gens, quiet=True, refine_mode="lsq")
            pick = np.linspace(0, len(cur) - 1, min(a.per_run, len(cur))).astype(int) if cur else []
            probs = []
            for j in pick:
                M, t = cur[j]
                n = int(0.7 * len(M))
                probs.append((M[:n], t[:n], M[n:], t[n:]))
            per_env.append((e["family"], probs))
    finally:
        engine.lsq_ops = orig
    cut = int(0.7 * len(per_env))
    train = [p for _, ps in per_env[:cut] for p in ps]
    test = [p for _, ps in per_env[cut:] for p in ps]
    fams = sorted({f for f, _ in per_env})
    pickle.dump(dict(train=train, test=test, families=fams), open(a.out, "wb"))
    print(f"harvested {len(train)} training and {len(test)} held-out problems from {len(per_env)} environments ({', '.join(fams)}); "
          f"columns per problem: {sorted({p[0].shape[1] for p in train + test})}")


if __name__ == "__main__":
    main()
