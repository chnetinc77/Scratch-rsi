"""
rsi_probe_lsq.py - how much headroom is in USING the agent's own observations?   (read-only probe)

Every search-procedure variant tested so far (state, schedules, refinement, guided structure) was a null. This
probe tests a different KIND of change: a capability. In one of a child's refinement steps, the weights into
the output node are solved analytically (least squares on the agent's own observed outcomes, in the view it
chose) instead of being perturbed at random. Same evaluation budget (one analytic step replaces one random one).
NOTE: this uses the measured outcomes of the agent's own experiments, not only the scalar score. That relaxes
the 'reward only' rule the learner has followed so far, so treat it as a measurement of potential, not yet as
part of Agent A.

  A champion, random refinement          B champion, one analytic refinement step
Needs rsi_physics6.py. Writes only to --out.   python3 rsi_probe_lsq.py --src rsi_evo --out probe_lsq --procs 4
"""
import argparse, json, multiprocessing as mp, os
import numpy as np
import rsi_evolve2 as E
import rsi_physics6 as rp6
from rsi_loop import make_envs, boot_ci, TEST_BASE


def worker(task):
    env, prog, mode, gens, off = task
    P = prog["params"]
    alg = {k: P[k] for k in rp6.DEFAULT_ALG}
    alg["extra_ops"] = tuple(P["extra_ops"])
    fns = {}
    for n, (v, lo, hi) in E.LEARNER_PROCS.items():
        f = E.make_fn(prog["procs"][n], lo, hi)
        f.const = not isinstance(prog["procs"][n], list)
        fns[n] = f
    log = rp6.run(env["family"], 1, 1.0, P["cands"], gens, env["seed"] + off, pop=P["pop"], refine=3, choose=1, audit=4,
                  audit_cov=0.8, spaces=1, protect=int(P["protect"]), parsimony=P["parsimony"], alg=alg,
                  params=env["params"], hooks=rp6.Hooks(fns), max_evals=E.GENS_CAP * gens, refine_mode=mode)
    return float(log[-1]["T"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rsi_evo")
    ap.add_argument("--out", default="probe_lsq")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--n-per-depth", type=int, default=12)
    ap.add_argument("--n-phys", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(os.path.join(a.src, "state.json")))
    champ = E.migrate(S["nodes"][S["champ"]]["prog"])
    forms = [dict(family="formula", seed=960000 + 100 * d + i, params=dict(fseed=13000 + 100 * d + i, depth=d, nv=(i % 3) + 1))
             for d in (2, 3, 4, 5) for i in range(a.n_per_depth)]
    phys = make_envs("test", TEST_BASE + 7777, a.n_phys)
    pool = mp.Pool(a.procs, maxtasksperchild=40)
    res = {}
    for arm, mode in (("A random refinement", "random"), ("B analytic refinement step", "lsq")):
        for setname, envs in (("formula", forms), ("physics", phys)):
            out = pool.map(worker, [(e, champ, mode, a.gens, o) for o in range(a.seeds) for e in envs])
            res[(arm, setname)] = np.array(out).reshape(a.seeds, len(envs)).mean(0)
        print(f"{arm:28s} formula tasks mean T {res[(arm, 'formula')].mean():.3f}   physics tasks mean T {res[(arm, 'physics')].mean():.3f}", flush=True)
    print(f"\n=== B minus A, paired: {len(forms)} formula tasks, {len(phys)} physics tasks, {a.seeds} learner seeds ===")
    for setname in ("formula", "physics"):
        d = res[("B analytic refinement step", setname)] - res[("A random refinement", setname)]
        lo, hi = boot_ci(d)
        v = "better" if lo > 0 else "worse" if hi < 0 else "no detectable difference"
        print(f"{setname:8s} {d.mean():+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  {v}   (B better on {int((d > 0).sum())}/{len(d)} tasks)")
    json.dump({f"{k[0]}_{k[1]}": v.tolist() for k, v in res.items()}, open(os.path.join(a.out, "result.json"), "w"))
    print("\nA large gain means the headroom is in new capabilities (new ways of using data), not in tuning the search.")
