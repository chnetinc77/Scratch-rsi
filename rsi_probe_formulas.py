"""
rsi_probe_formulas.py - is there real headroom on a harder, unlimited task family?   (read-only probe)

The five physics worlds are nearly saturated for this learner (fall 1.00, orbit flat at 0.81, others
0.85-0.9 at 8x compute), so any self-improvement there is tiny next to the evaluation noise. This probe uses
the new procedurally generated 'formula' tasks (random target functions of 1-3 variables, complexity depth
2-5, unlimited unseen tasks) and measures, for the SEED learner and the CHAMPION (found on physics only):
  1. how far below the ceiling the learner is (headroom),
  2. whether more search effort keeps helping (150 -> 600 generations),
  3. whether the champion's improvement TRANSFERS to a task family it never saw.
Needs rsi_physics4.py. Writes only to --out.
  python3 rsi_probe_formulas.py --src rsi_evo --out probe_formulas --procs 4
"""
import argparse, json, multiprocessing as mp, os
import numpy as np
import rsi_evolve2 as E
import rsi_physics4 as rp4
from rsi_loop import boot_ci


def worker(task):
    env, prog, gens, off = task
    P = prog["params"]
    alg = {k: P[k] for k in rp4.DEFAULT_ALG}
    alg["extra_ops"] = tuple(P["extra_ops"])
    hooks = rp4.Hooks({n: E.make_fn(prog["procs"][n], lo, hi) for n, (v, lo, hi) in E.LEARNER_PROCS.items()})
    log = rp4.run("formula", 1, 1.0, P["cands"], gens, env["seed"] + off, pop=P["pop"], refine=3, choose=1, audit=4,
                  audit_cov=0.8, spaces=1, protect=int(P["protect"]), parsimony=P["parsimony"], alg=alg,
                  params=env["params"], hooks=hooks, max_evals=E.GENS_CAP * gens)
    return float(log[-1]["T"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rsi_evo")
    ap.add_argument("--out", default="probe_formulas")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--n-per-depth", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--gens-list", default="150,600")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(os.path.join(a.src, "state.json")))
    progs = {"seed": E.SEED_LEARNER, "champion": E.migrate(S["nodes"][S["champ"]]["prog"])}
    envs = [dict(depth=d, seed=900000 + 100 * d + i, params=dict(fseed=7000 + 100 * d + i, depth=d, nv=(i % 3) + 1))
            for d in (2, 3, 4, 5) for i in range(a.n_per_depth)]
    pool = mp.Pool(a.procs, maxtasksperchild=40)
    res = {}
    for g in [int(x) for x in a.gens_list.split(",")]:
        for k, p in progs.items():
            out = pool.map(worker, [(e, p, g, o) for o in range(a.seeds) for e in envs])
            res[(k, g)] = np.array(out).reshape(a.seeds, len(envs)).mean(0)
            by = [float(res[(k, g)][[i for i, e in enumerate(envs) if e["depth"] == d]].mean()) for d in (2, 3, 4, 5)]
            print(f"{k:9s} {g:5d} generations: mean T {res[(k, g)].mean():.3f}   by depth 2/3/4/5: " + "  ".join(f"{x:.2f}" for x in by), flush=True)
    gl = [int(x) for x in a.gens_list.split(",")]

    def cmp(x, y, label):
        d = res[x] - res[y]
        lo, hi = boot_ci(d)
        v = "better" if lo > 0 else "worse" if hi < 0 else "no detectable difference"
        print(f"{label:58s} {d.mean():+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  {v}")

    print(f"\n=== {len(envs)} unseen formula tasks x {a.seeds} learner seeds, paired ===")
    for g in gl:
        cmp(("champion", g), ("seed", g), f"TRANSFER: champion vs seed at {g} generations")
    if len(gl) > 1:
        cmp(("seed", gl[-1]), ("seed", gl[0]), f"more search: seed {gl[-1]} vs {gl[0]} generations")
        cmp(("champion", gl[-1]), ("champion", gl[0]), f"more search: champion {gl[-1]} vs {gl[0]} generations")
    json.dump({f"{k}_{g}": v.tolist() for (k, g), v in res.items()}, open(os.path.join(a.out, "result.json"), "w"))
    print("\nHeadroom = distance of T from 1.0 that extra search does not close. Transfer = champion beating seed here.")
