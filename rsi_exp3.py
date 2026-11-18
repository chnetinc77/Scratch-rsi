"""
rsi_exp3.py - EXPERIMENT 3: can the self-improvement loop DISCOVER a new capability on its own?
(needs rsi_evolve3.py, rsi_physics7.py, rsi_loop.py)

The learner can fit its output weights analytically on its own observations (worth about +0.2 T when forced on,
see rsi_probe_lsq.py), but in the seed program the capability is OFF (lsq_gate = 0). Nothing tells the loop it
exists or that it helps. Starting from the seed learner, with an equal compute budget:
  F  frozen improver            (the loop can only edit the learner)
  M  improver edits itself too   (random candidates, behaviourally identical edits skipped)
Measured per loop: (1) did a retained learner switch the capability on, and in which generation; (2) the gain of
the final champion over the seed on a large fresh mixed test set. Reference: the same capability forced on from
generation 0 ("oracle"), which shows how much of the available gain a loop captures.
The capability is a primitive I wrote; what is being tested is whether the loop finds and adopts it unaided.
Same seeds across conditions. Resumable (rerun the same command). Writes only to --out.

  python3 rsi_exp3.py --out exp3 --procs 4          |          python3 rsi_exp3.py --out exp3 --analyse
"""
import argparse, copy, hashlib, json, os, time
import numpy as np
import rsi_evolve3 as E
from rsi_loop import boot_ci, TEST_BASE

CONDS = {"F": dict(stateful=1, meta_mode="none"), "M": dict(stateful=1, meta_mode="random")}
PROBE_ENV = {v: 0.5 for v in E.FEAT2}


def gate_on(prog):
    return E.make_fn(prog["procs"]["lsq_gate"], -10.0, 10.0)(PROBE_ENV) > 0.5


def perm_p(x, y):
    import itertools
    z = np.array(list(x) + list(y), dtype=float)
    n = len(x)
    obs = abs(np.mean(x) - np.mean(y))
    cnt = tot = 0
    for idx in itertools.combinations(range(len(z)), n):
        m = np.zeros(len(z), bool)
        m[list(idx)] = True
        cnt += abs(z[m].mean() - z[~m].mean()) >= obs - 1e-12
        tot += 1
    return cnt / tot


def analyse(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))] if os.path.exists(os.path.join(out, "results.jsonl")) else []
    orc = os.path.join(out, "oracle.json")
    if os.path.exists(orc):
        o = json.load(open(orc))
        print(f"\nREFERENCE: capability forced on from generation 0 -> gain over the seed {o['gain']:+.3f}  (95% CI [{o['ci'][0]:+.3f}, {o['ci'][1]:+.3f}])")
    if not rows:
        print("no finished loops yet")
        return
    print(f"\n{len(rows)} finished loops\n")
    print("cond seed  capability found?   at generation   champion has it on   gain over seed   learner/meta gens")
    for r in sorted(rows, key=lambda r: (r["cond"], r["seed"])):
        print(f"{r['cond']:4s} {r['seed']:3d}   {'YES' if r['found_gen'] is not None else 'no ':3s}                "
              f"{str(r['found_gen']) if r['found_gen'] is not None else '-':>6s}         {'yes' if r['champion_on'] else 'no ':3s}                  "
              f"{r['gain']:+.3f}            {r['gens']}/{r['metagens']}")
    byc = {}
    for r in rows:
        byc.setdefault(r["cond"], []).append(r)
    print()
    for c in sorted(byc):
        g = [r["gain"] for r in byc[c]]
        f = [r["found_gen"] for r in byc[c] if r["found_gen"] is not None]
        print(f"{c}: found the capability in {len(f)}/{len(byc[c])} loops" + (f" (median generation {np.median(f):.0f})" if f else "") + f"; mean gain {np.mean(g):+.3f}")
    if "F" in byc and "M" in byc:
        print(f"\nimprover editing itself (M) vs frozen (F): gain difference {np.mean([r['gain'] for r in byc['M']]) - np.mean([r['gain'] for r in byc['F']]):+.3f}, "
              f"loop-level permutation p = {perm_p([r['gain'] for r in byc['M']], [r['gain'] for r in byc['F']]):.2f} "
              f"({len(byc['M'])} vs {len(byc['F'])} loops; with 2 vs 2 the smallest possible p is 0.33)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp3")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--conds", default="F,M")
    ap.add_argument("--budget", type=int, default=3000, help="logical learner evaluations per loop (equal for all conditions)")
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--n-env", type=int, default=8)
    ap.add_argument("--n-test", type=int, default=15)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--q-m", type=int, default=4)
    ap.add_argument("--meta-k", type=int, default=4)
    ap.add_argument("--meta-every", type=int, default=5)
    ap.add_argument("--test-n", type=int, default=45)
    ap.add_argument("--test-seeds", type=int, default=3)
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.analyse:
        analyse(a.out)
        return
    os.makedirs(os.path.join(a.out, "loops"), exist_ok=True)
    start = copy.deepcopy(E.SEED_LEARNER)
    start_path = os.path.join(a.out, "start_seed_learner.json")
    json.dump(start, open(start_path, "w"), indent=1)
    cache = os.path.join(a.out, "evalcache_shared.jsonl")
    test_envs = E.make_envs("test", TEST_BASE + 4343, a.test_n)  # fresh mixed set used by nothing else
    R = E.Runner(a.procs, a.gens, cache)
    on = copy.deepcopy(start)
    on["procs"]["lsq_gate"] = 1.0
    orc = os.path.join(a.out, "oracle.json")
    if not os.path.exists(orc):
        t0 = np.mean([E.Ts(R.eval(start, test_envs, o)) for o in range(a.test_seeds)], axis=0)
        t1 = np.mean([E.Ts(R.eval(on, test_envs, o)) for o in range(a.test_seeds)], axis=0)
        lo, hi = boot_ci(t1 - t0)
        json.dump(dict(gain=float((t1 - t0).mean()), ci=[float(lo), float(hi)]), open(orc, "w"))
        print(f"reference: capability forced on -> gain over seed {(t1 - t0).mean():+.3f}  CI [{lo:+.3f}, {hi:+.3f}]", flush=True)
    resf = os.path.join(a.out, "results.jsonl")
    done = {(json.loads(l)["cond"], json.loads(l)["seed"]) for l in open(resf)} if os.path.exists(resf) else set()
    conds = [c for c in a.conds.split(",") if c in CONDS]
    t00 = time.time()
    for seed in range(a.seeds):
        for cond in list(np.random.default_rng(seed).permutation(conds)):
            if (cond, seed) in done:
                continue
            if a.hours and time.time() - t00 > a.hours * 3600:
                print("time limit reached; run the same command again to continue", flush=True)
                return
            print(f"\n=== loop {cond} seed {seed} ===", flush=True)
            ns = argparse.Namespace(out=os.path.join(a.out, "loops", f"{cond}_s{seed}"), hours=0.0, max_gens=0, procs=a.procs,
                                    gens=a.gens, n_env=a.n_env, n_test=a.n_test, m=a.m, q_m=a.q_m, meta_k=a.meta_k,
                                    meta_every=a.meta_every, test_every=0, seed=2000 + seed, fresh=False, screen_n=120,
                                    max_runs=a.budget, start=start_path, cache=cache, replay_src=None, **CONDS[cond])
            ev = E.Evolver(ns)
            ev.run()
            fin = ev.nodes[ev.champ]["prog"]
            t_start = np.mean([E.Ts(ev.R.eval(start, test_envs, o)) for o in range(a.test_seeds)], axis=0)
            t_final = np.mean([E.Ts(ev.R.eval(fin, test_envs, o)) for o in range(a.test_seeds)], axis=0)
            found = sorted(n["gen"] for n in ev.nodes.values() if gate_on(n["prog"]))
            row = dict(cond=cond, seed=seed, gain=float(t_final.mean() - t_start.mean()), found_gen=found[0] if found else None,
                       champion_on=bool(gate_on(fin)), gens=ev.gen, metagens=ev.metagen, runs_used=ev.used(),
                       champion_diff=E.diff_of(fin, start), start=t_start.tolist(), final=t_final.tolist())
            open(resf, "a").write(json.dumps(row) + "\n")
            print(f"--> {cond} seed {seed}: capability found at generation {row['found_gen']}; champion test T {t_start.mean():.3f} -> {t_final.mean():.3f} (gain {row['gain']:+.3f})", flush=True)
    print("\nall loops finished")
    analyse(a.out)


if __name__ == "__main__":
    main()
