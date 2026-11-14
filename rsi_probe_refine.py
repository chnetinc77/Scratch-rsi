"""
rsi_probe_refine.py - is the learner's CORE search procedure where the headroom is?   (read-only probe)

The headroom probe showed that the champion at 150 generations matches the seed at ~1200 generations: one simple
change was worth roughly 8x compute, and the editable parts we exposed are now exhausted. The constant-refinement
step (3 random small perturbations per child, fixed size 0.1) is NOT editable and drives most weight tuning.
Test, at EQUAL evaluation budget, whether a smarter refinement (step size that grows after success and shrinks
after failure) beats it. Hand-written on purpose: this tests whether the core is worth opening up.

  A champion, random refinement          (the current best)
  B champion, adaptive refinement        (same budget)
  C champion, adaptive refinement, 5 refinement steps and 13 candidates per generation (cost 88 vs 90)
  D seed learner, random refinement
  E seed learner, adaptive refinement

Needs rsi_physics3.py. Writes only to --out.   python3 rsi_probe_refine.py --src rsi_evo --out probe_refine --procs 4
"""
import argparse, copy, json, multiprocessing as mp, os
import numpy as np
import rsi_evolve2 as E
import rsi_physics3 as rp3
from rsi_loop import make_envs, boot_ci, TEST_BASE


def worker(task):
    env, prog, gens, off, mode, cands = task
    P = prog["params"]
    alg = {k: P[k] for k in rp3.DEFAULT_ALG}
    alg["extra_ops"] = tuple(P["extra_ops"])
    hooks = rp3.Hooks({n: E.make_fn(prog["procs"][n], lo, hi) for n, (v, lo, hi) in E.LEARNER_PROCS.items()})
    refine_hook = int(round(prog["procs"]["refine"])) if not isinstance(prog["procs"]["refine"], list) else 3
    log = rp3.run(env["family"], 1, 1.0, cands or P["cands"], gens, env["seed"] + off, pop=P["pop"], refine=3, choose=1, audit=4,
                  audit_cov=0.8, spaces=1, protect=int(P["protect"]), parsimony=P["parsimony"], alg=alg,
                  params=env["params"], hooks=hooks, max_evals=E.GENS_CAP * gens, refine_mode=mode)
    return float(log[-1]["T"]), int(log[-1]["evals"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rsi_evo")
    ap.add_argument("--out", default="probe_refine")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--n-env", type=int, default=45)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(os.path.join(a.src, "state.json")))
    champ = E.migrate(S["nodes"][S["champ"]]["prog"])
    seed = copy.deepcopy(E.SEED_LEARNER)
    champ5 = copy.deepcopy(champ)
    champ5["procs"]["refine"] = 5.0
    arms = {"A champion, random refinement": (champ, "random", None),
            "B champion, adaptive refinement": (champ, "adaptive", None),
            "C champion, adaptive, 5 steps x 13 candidates": (champ5, "adaptive", 13),
            "D seed, random refinement": (seed, "random", None),
            "E seed, adaptive refinement": (seed, "adaptive", None)}
    envs = make_envs("test", TEST_BASE + 8484, a.n_env)  # fresh set used by nothing else
    pool = mp.Pool(a.procs, maxtasksperchild=40)
    res, evals = {}, {}
    for name, (prog, mode, cands) in arms.items():
        out = pool.map(worker, [(e, prog, a.gens, o, mode, cands) for o in range(a.seeds) for e in envs])
        T = np.array([x[0] for x in out]).reshape(a.seeds, a.n_env)
        res[name], evals[name] = T.mean(0), float(np.mean([x[1] for x in out]))
        print(f"{name:48s} mean T {res[name].mean():.3f}   (evaluations per run: {evals[name]:.0f})", flush=True)
    names = list(arms)

    def cmp(x, y, label):
        d = res[x] - res[y]
        lo, hi = boot_ci(d)
        v = "better" if lo > 0 else "worse" if hi < 0 else "no detectable difference"
        print(f"{label:52s} {d.mean():+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  {v}")

    print(f"\n=== paired over {a.n_env} fresh environments x {a.seeds} learner seeds ===")
    cmp(names[1], names[0], "adaptive vs random refinement (champion)")
    cmp(names[2], names[0], "adaptive, 5 steps x 13 cands vs champion")
    cmp(names[4], names[3], "adaptive vs random refinement (seed)")
    cmp(names[0], names[3], "champion vs seed (reference)")
    json.dump({k: v.tolist() for k, v in res.items()}, open(os.path.join(a.out, "result.json"), "w"))
    print("\nIf adaptive refinement wins at equal budget, the core search procedure has headroom and should become editable.")
