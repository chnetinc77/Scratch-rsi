"""
rsi_exp2.py - EXPERIMENT 2: does a richer, stateful substrate plus a better research process produce more
learner improvement at EQUAL compute?   (needs rsi_evolve2.py, rsi_physics2.py, rsi_loop.py; reads the v1 run)

Every loop starts from the same learner (--start-from seed [default] or the v1 champion) and gets the same compute
budget, counted in logical learner evaluations:
  C0  stateless learner programs, frozen improver      = ordinary learner optimisation (the v1 setting)
  C1  stateful learner programs,  frozen improver      = does richer substrate matter?
  C2  stateful, improver edits itself, random candidates (neutral edits skipped)
  C3  stateful, improver edits itself, candidates screened offline on the research history (replay)
Same seeds across conditions (same environments). The measured outcome is the champion's mean T on a large
fresh test set (never seen by any loop) before vs after, paired per environment.

  python3 rsi_exp2.py --src rsi_evo --out exp2 --procs 4          # run (resumable; Ctrl-C safe)
  python3 rsi_exp2.py --out exp2 --analyse                        # results so far, with confidence intervals
Nothing in --src is ever written.
"""
import argparse, glob, hashlib, json, os, time
import numpy as np
import rsi_evolve2 as E
from rsi_loop import make_envs, boot_ci, TEST_BASE

CONDS = {"C0": dict(stateful=0, meta_mode="none"), "C1": dict(stateful=1, meta_mode="none"),
         "C2": dict(stateful=1, meta_mode="random"), "C3": dict(stateful=1, meta_mode="replay")}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


STATE_VARS = ("succ", "succ_s", "last_gain", "r0", "r1", "r2", "r3")


def uses_state(prog):
    """Does a learner program actually read or write the new state features? (Else 'stateful' did nothing.)"""
    txt = json.dumps({k: v for k, v in prog["procs"].items() if not k.startswith("reg")})
    reads = any(f'"{v}"' in txt for v in STATE_VARS)
    writes = any(prog["procs"].get(f"reg{i}", 0.0) != 0.0 for i in range(4))
    return reads or writes


def perm_p(x, y):
    """Exact two-sided permutation test on the difference of means, treating each LOOP as one observation."""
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
    rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
    if not rows:
        print("no finished loops yet")
        return
    print(f"\n{len(rows)} finished loops\n")
    print("condition  loops  gain in test T per loop                  mean gain   learner/meta gens   improver edits kept")
    byc = {}
    for r in rows:
        byc.setdefault(r["cond"], []).append(r)
    for c in sorted(byc):
        g = [r["gain"] for r in byc[c]]
        print(f"{c:9s}  {len(g):3d}    {' '.join(f'{x:+.3f}' for x in g):38s}  {np.mean(g):+.3f}     "
              f"{np.mean([r['gens'] for r in byc[c]]):4.0f}/{np.mean([r['metagens'] for r in byc[c]]):3.0f}"
              f"              {sum(r['meta_retained'] for r in byc[c])}")
    def per_env(c):
        a = np.array([np.array(r["final"]) - np.array(r["start"]) for r in byc[c]])
        return a.mean(0)
    print("\nCAUTION: the confidence intervals below bootstrap over test ENVIRONMENTS only. They do not include")
    print("loop-to-loop (seed) variation, so with few loops they are over-confident. The loop-level p-value is the")
    print("conservative check (each loop is one observation; with 2 loops per group the smallest possible p is 0.33).")
    print("\npaired comparisons over the fresh test environments (bootstrap over environments, loop seeds averaged):")
    for name, x, y in (("richer substrate        (C1 - C0)", "C1", "C0"), ("improver edits itself   (C2 - C1)", "C2", "C1"),
                       ("replay screening        (C3 - C2)", "C3", "C2"), ("full system vs v1 setting (C3 - C0)", "C3", "C0")):
        if x in byc and y in byc:
            d = per_env(x) - per_env(y)
            lo, hi = boot_ci(d)
            v = "better" if lo > 0 else "worse" if hi < 0 else "no detectable difference"
            pl = perm_p([r["gain"] for r in byc[x]], [r["gain"] for r in byc[y]])
            print(f"  {name}: {d.mean():+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   -> {v}   | loop-level permutation p = {pl:.2f} "
                  f"({len(byc[x])} vs {len(byc[y])} loops)")
    # does the offline replay score predict real improver quality?
    pairs = []
    for ev in glob.glob(os.path.join(out, "loops", "C3_*", "events.jsonl")):
        for line in open(ev):
            e = json.loads(line)
            if e.get("type") == "meta_candidate" and e.get("replay") is not None:
                pairs.append((e["replay"], e["q_new"] - e["q_old"]))
    if len(pairs) >= 8:
        p = np.array(pairs)
        c = float(np.corrcoef(p[:, 0], p[:, 1])[0, 1]) if p[:, 0].std() > 1e-9 and p[:, 1].std() > 1e-9 else float("nan")
        print(f"\noffline replay score vs measured improver-quality change: correlation {c:.2f} over {len(p)} candidates")
    print()
    for c in sorted(byc):
        for r in byc[c]:
            flag = "?"
            sp = os.path.join(out, "loops", f"{c}_s{r['seed']}", "state.json")
            if os.path.exists(sp):
                S_ = json.load(open(sp))
                flag = "YES" if uses_state(S_["nodes"][S_["champ"]]["prog"]) else "no"
            print(f"  {c} seed {r['seed']}: gain {r['gain']:+.3f}   champion uses state features: {flag}   "
                  f"changes: {r['champion_diff'] or 'none'}   improver changes: {r['improver_diff'] or 'none'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rsi_evo", help="finished v1 run (read only): its champion is the starting point")
    ap.add_argument("--out", default="exp2")
    ap.add_argument("--start-from", choices=["seed", "champion"], default="seed",
                    help="seed = the original seed learner (there is headroom to improve); champion = the v1 champion")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--conds", default="C0,C1,C2,C3")
    ap.add_argument("--budget", type=int, default=3000, help="logical learner evaluations per loop (equal for all conditions)")
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--n-env", type=int, default=8)
    ap.add_argument("--n-test", type=int, default=15)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--q-m", type=int, default=4)
    ap.add_argument("--meta-k", type=int, default=4)
    ap.add_argument("--meta-every", type=int, default=5)
    ap.add_argument("--screen-n", type=int, default=120)
    ap.add_argument("--test-n", type=int, default=45, help="fresh test environments for the final measurement")
    ap.add_argument("--test-seeds", type=int, default=3)
    ap.add_argument("--hours", type=float, default=0.0, help="do not start a new loop after this many hours")
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.analyse:
        analyse(a.out)
        return
    if os.path.abspath(a.out) == os.path.abspath(a.src):
        raise SystemExit("--out must differ from --src")
    os.makedirs(os.path.join(a.out, "loops"), exist_ok=True)
    S = json.load(open(os.path.join(a.src, "state.json")))  # read only
    start = E.migrate(S["nodes"][S["champ"]]["prog"]) if a.start_from == "champion" else E.SEED_LEARNER
    start_path = os.path.join(a.out, "start_champion.json")
    json.dump(start, open(start_path, "w"), indent=1)
    man = os.path.join(a.out, "MANIFEST.json")
    if not os.path.exists(man):
        files = [f for f in ("rsi_physics.py", "rsi_loop.py", "rsi_evolve.py", "rsi_compare.py", "rsi_champion_test.py",
                             "rsi_physics2.py", "rsi_evolve2.py", "rsi_exp2.py") if os.path.exists(f)]
        json.dump(dict(preserved_v1_state_hash=sha(os.path.join(a.src, "state.json")), v1_champion_id=S["champ"],
                       v1_improver_id=S["imp"], file_hashes={f: sha(f) for f in files}, args=vars(a)), open(man, "w"), indent=1)
    cache = os.path.join(a.out, "evalcache_shared.jsonl")
    done = set()
    resf = os.path.join(a.out, "results.jsonl")
    if os.path.exists(resf):
        for l in open(resf):
            r = json.loads(l)
            done.add((r["cond"], r["seed"]))
    test_envs = make_envs("test", TEST_BASE + 4242, a.test_n)
    conds = [c for c in a.conds.split(",") if c in CONDS]
    t0 = time.time()
    print(f"conditions {conds}, {a.seeds} seeds, budget {a.budget} evaluations per loop, start = "
          f"{'v1 champion ' + S['champ'] if a.start_from == 'champion' else 'the seed learner'}", flush=True)
    for seed in range(a.seeds):
        order = list(np.random.default_rng(seed).permutation(conds))  # balanced, so a partial run is still fair
        for cond in order:
            if (cond, seed) in done:
                continue
            if a.hours and time.time() - t0 > a.hours * 3600:
                print("time limit reached; run the same command again to continue", flush=True)
                return
            print(f"\n=== loop {cond} seed {seed} ===", flush=True)
            ns = argparse.Namespace(out=os.path.join(a.out, "loops", f"{cond}_s{seed}"), hours=0.0, max_gens=0, procs=a.procs,
                                    gens=a.gens, n_env=a.n_env, n_test=a.n_test, m=a.m, q_m=a.q_m, meta_k=a.meta_k,
                                    meta_every=a.meta_every, test_every=0, seed=1000 + seed, fresh=False, screen_n=a.screen_n,
                                    max_runs=a.budget, start=start_path, cache=cache, replay_src=a.src, **CONDS[cond])
            ev = E.Evolver(ns)
            ev.run()
            fin = ev.nodes[ev.champ]["prog"]
            t_start = np.mean([E.Ts(ev.R.eval(start, test_envs, o)) for o in range(a.test_seeds)], axis=0)
            t_final = np.mean([E.Ts(ev.R.eval(fin, test_envs, o)) for o in range(a.test_seeds)], axis=0)
            row = dict(cond=cond, seed=seed, start=t_start.tolist(), final=t_final.tolist(), gain=float(t_final.mean() - t_start.mean()),
                       runs_used=ev.used(), gens=ev.gen, metagens=ev.metagen, retained=ev.stats["retained"],
                       meta_retained=ev.stats["meta_retained"], neutral_skipped=ev.stats.get("neutral_skipped", 0),
                       champion_diff=E.diff_of(fin, start), improver_diff=E.diff_of(ev.imps[ev.imp]["prog"], E.SEED_IMPROVER))
            open(resf, "a").write(json.dumps(row) + "\n")
            print(f"--> {cond} seed {seed}: champion test T {t_start.mean():.3f} -> {t_final.mean():.3f}  (gain {row['gain']:+.3f})", flush=True)
    print("\nall loops finished")
    analyse(a.out)


if __name__ == "__main__":
    main()
