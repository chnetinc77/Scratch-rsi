"""
rsi_compare.py - does the evolved improver beat the original improver?   (read-only on the main run)

Reads the finished (or still running) experiment in --src and writes ONLY to --out. It imports
rsi_evolve.py and rsi_loop.py without changing them.

Why not rsi_evolve.py --compare?  That test started both improvers with an EMPTY knowledge table, but the
evolved improver's advantage comes from using the knowledge table (which edit types succeeded before).
With no knowledge both behave identically. Here both improvers get the SAME knowledge from the main run.

Test A (main test)   Quality head-to-head. On fresh held-out environments neither improver has seen, each
                     improver proposes edits to the same starting learner (same random numbers, same
                     knowledge). Quality = gain of its proposals. Paired differences, bootstrap CI.
Test B (optional)    --rounds N: full improvement rounds from the seed learner with each improver, same
                     knowledge, fresh problems; compares the learner each ends with on the sealed test.

Usage:  python3 rsi_compare.py --src rsi_evo --out compare_out --procs 4
"""
import argparse, copy, json, os
import numpy as np
import rsi_evolve as E
from rsi_loop import make_envs, boot_ci, VAL_BASE

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="rsi_evo")
ap.add_argument("--out", default="compare_out")
ap.add_argument("--procs", type=int, default=2)
ap.add_argument("--gens", type=int, default=150)
ap.add_argument("--n-env", type=int, default=8)
ap.add_argument("--n-test", type=int, default=15)
ap.add_argument("--q-m", type=int, default=4)
ap.add_argument("--m", type=int, default=5)
ap.add_argument("--sets", type=int, default=6, help="fresh environment sets for Test A")
ap.add_argument("--rounds", type=int, default=0, help="Test B rounds per repetition (0 = skip)")
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--seed", type=int, default=31337)
a = ap.parse_args()
a.hours, a.max_gens, a.meta_k, a.meta_every, a.test_every, a.fresh = 0.0, 0, 4, 0, 0, True

if os.path.abspath(a.out) == os.path.abspath(a.src):
    raise SystemExit("--out must be a different folder from --src (this tool never writes to the main run)")
S = json.load(open(os.path.join(a.src, "state.json")))  # read only
evolved = S["imps"][S["imp"]]["prog"]
champion = S["nodes"][S["champ"]]["prog"]
know = copy.deepcopy(S["know"])
print("evolved improver differs from the seed improver in:", E.diff_of(evolved, E.SEED_IMPROVER) or "nothing")
print(f"shared knowledge table: {sum(v['n'] for v in know.values())} recorded experiments\n", flush=True)

os.makedirs(a.out, exist_ok=True)
EV = E.Evolver(a)
K = E.Knowledge()
K.t = copy.deepcopy(know)
I0, I1 = E.compile_improver(E.SEED_IMPROVER), E.compile_improver(evolved)

# ---------------- Test A
rows = []
for k in range(a.sets):
    envs = make_envs("val", VAL_BASE + 90000 + k, a.n_env)  # fresh: the main run never used these
    for name, prog in (("seed learner", E.SEED_LEARNER), ("champion learner", champion)):
        base = EV.R.eval(prog, envs)
        q0, n0 = EV.quality(I0, prog, envs, base, 21 + k, K, k)
        q1, n1 = EV.quality(I1, prog, envs, base, 21 + k, K, k)
        rows.append((name, q0, q1))
        print(f"set {k} {name:17s} original {q0:+.3f}   evolved {q1:+.3f}   difference {q1 - q0:+.3f}", flush=True)
q0s, q1s = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
d = q1s - q0s
lo, hi = boot_ci(d)
print("\n=== TEST A: improver quality on fresh held-out environments (same knowledge, same randomness) ===")
print(f"original improver  mean quality {q0s.mean():+.3f}")
print(f"evolved improver   mean quality {q1s.mean():+.3f}")
print(f"paired difference  {d.mean():+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   ({len(d)} paired comparisons)")
verdict = ("the evolved improver is better" if lo > 0 else "the evolved improver is worse" if hi < 0 else
           "no detectable difference (the interval includes zero)")
print("verdict:", verdict)
res = dict(test_a=dict(original=q0s.tolist(), evolved=q1s.tolist(), diff=float(d.mean()), ci=[float(lo), float(hi)], verdict=verdict))

# ---------------- Test B
if a.rounds > 0:
    gains = {}
    for name, imp in (("original", E.SEED_IMPROVER), ("evolved", evolved)):
        gains[name] = []
        for rep in range(a.reps):
            b = copy.copy(a)
            b.out, b.seed = os.path.join(a.out, f"B_{name}_{rep}"), 7000 + rep
            os.makedirs(b.out, exist_ok=True)
            T = E.Evolver(b)
            T.imps = {E.phash(imp): dict(prog=imp, parent=None, metagen=0, q=None)}
            T.imp = E.phash(imp)
            T.know.t = copy.deepcopy(know)
            T.gen = 20000 + rep * 100
            for nd in T.nodes.values():
                nd["gen"] = T.gen
            for _ in range(a.rounds):
                T.learner_generation()
            t_end = float(E.Ts(T.R.eval(T.nodes[T.champ]["prog"], T.test_envs)).mean())
            gains[name].append(t_end - float(np.mean(T.init_test["T"])))
            print(f"  Test B, {name} improver, repetition {rep}: sealed-test gain {gains[name][-1]:+.3f}", flush=True)
    o, e = np.array(gains["original"]), np.array(gains["evolved"])
    print(f"\n=== TEST B: original mean gain {o.mean():+.3f}   evolved mean gain {e.mean():+.3f}   difference {e.mean() - o.mean():+.3f}")
    res["test_b"] = gains
json.dump(res, open(os.path.join(a.out, "compare.json"), "w"), indent=1)
print(f"\nsaved {os.path.join(a.out, 'compare.json')}")
