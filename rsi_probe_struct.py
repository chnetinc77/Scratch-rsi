"""
rsi_probe_struct.py - does GUIDED structural search beat random structural search?   (read-only probe)

Every earlier probe showed that the programs we made editable (selection, step sizes, schedules, state) are
exhausted. What is still random in the learner is WHERE it grows its expression graph. This probe makes that
programmable (rsi_physics5.py: split_score, setop_score, op_pref, wprob_mult - they see only the network's own
internal state, never the target values) and tests hand-written policies against the champion's random choices,
on 48 unseen formula tasks and 20 unseen physics tasks.

  A champion (random structural choices)
  B split the connections with the biggest weights
  C perturb small-weight connections more often
  D split connections that come from highly active nodes
  E re-operate highly active nodes

If any guided policy clearly wins, the substrate has real value and the self-improvement loop should be pointed
at it. If none does, this part of the learner is not where improvement lives either.
Needs rsi_physics5.py. Writes only to --out.
  python3 rsi_probe_struct.py --src rsi_evo --out probe_struct --procs 4
"""
import argparse, copy, json, multiprocessing as mp, os
import numpy as np
import rsi_evolve2 as E
import rsi_physics5 as rp5
from rsi_loop import make_envs, boot_ci, TEST_BASE

NEW = {
    "B": {"split_score": ["mul", ["var", "wabs"], 3.0]},
    "C": {"wprob_mult": ["sub", 1.6, ["mul", ["var", "wabs"], 1.2]]},
    "D": {"split_score": ["mul", ["var", "src_var"], 4.0]},
    "E": {"setop_score": ["mul", ["var", "avar"], 4.0]},
}
RANGE = {"split_score": (-10, 10), "setop_score": (-10, 10), "op_pref": (-10, 10), "wprob_mult": (0.2, 5)}


def worker(task):
    env, prog, extra, gens, off = task
    P = prog["params"]
    alg = {k: P[k] for k in rp5.DEFAULT_ALG}
    alg["extra_ops"] = tuple(P["extra_ops"])
    fns = {}
    for n, (v, lo, hi) in E.LEARNER_PROCS.items():
        f = E.make_fn(prog["procs"][n], lo, hi)
        f.const = not isinstance(prog["procs"][n], list)
        fns[n] = f
    for n, tree in extra.items():
        f = E.make_fn(tree, *RANGE[n])
        f.const = not isinstance(tree, list)
        fns[n] = f
    log = rp5.run(env["family"], 1, 1.0, P["cands"], gens, env["seed"] + off, pop=P["pop"], refine=3, choose=1, audit=4,
                  audit_cov=0.8, spaces=1, protect=int(P["protect"]), parsimony=P["parsimony"], alg=alg,
                  params=env["params"], hooks=rp5.Hooks(fns), max_evals=E.GENS_CAP * gens)
    return float(log[-1]["T"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rsi_evo")
    ap.add_argument("--out", default="probe_struct")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--n-per-depth", type=int, default=12)
    ap.add_argument("--n-phys", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(os.path.join(a.src, "state.json")))
    champ = E.migrate(S["nodes"][S["champ"]]["prog"])
    forms = [dict(family="formula", seed=950000 + 100 * d + i, params=dict(fseed=11000 + 100 * d + i, depth=d, nv=(i % 3) + 1))
             for d in (2, 3, 4, 5) for i in range(a.n_per_depth)]
    phys = make_envs("test", TEST_BASE + 9595, a.n_phys)
    pool = mp.Pool(a.procs, maxtasksperchild=40)
    res = {}
    for arm, extra in [("A", {})] + list(NEW.items()):
        for setname, envs in (("formula", forms), ("physics", phys)):
            out = pool.map(worker, [(e, champ, extra, a.gens, o) for o in range(a.seeds) for e in envs])
            res[(arm, setname)] = np.array(out).reshape(a.seeds, len(envs)).mean(0)
        print(f"arm {arm}: formula tasks mean T {res[(arm, 'formula')].mean():.3f}   physics tasks mean T {res[(arm, 'physics')].mean():.3f}", flush=True)
    print(f"\n=== paired against A: {len(forms)} formula tasks, {len(phys)} physics tasks, {a.seeds} learner seeds ===")
    desc = {"B": "split biggest-weight connections", "C": "perturb small weights more", "D": "split from active nodes", "E": "re-operate active nodes"}
    for arm in NEW:
        for setname in ("formula", "physics"):
            d = res[(arm, setname)] - res[("A", setname)]
            lo, hi = boot_ci(d)
            v = "better" if lo > 0 else "worse" if hi < 0 else "no detectable difference"
            print(f"{arm} {desc[arm]:34s} {setname:8s} {d.mean():+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  {v}")
    json.dump({f"{k[0]}_{k[1]}": v.tolist() for k, v in res.items()}, open(os.path.join(a.out, "result.json"), "w"))
    print("\nA guided policy that wins on BOTH task sets means the substrate has real value for the improvement loop.")
