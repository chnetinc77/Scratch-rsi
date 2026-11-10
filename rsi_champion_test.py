"""
rsi_champion_test.py - did the learner really improve?   (read-only on the main run)

Compares the seed learner with the evolved champion learner on a LARGE set of fresh held-out physics
environments (different from the sealed test and from everything the run used), several learner seeds per
environment, with a paired bootstrap confidence interval. Writes only to --out.

Usage:  python3 rsi_champion_test.py --src rsi_evo --out champion_test --procs 4
"""
import argparse, json, os
import numpy as np
import rsi_evolve as E
from rsi_loop import make_envs, boot_ci, TEST_BASE, FAMILIES

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="rsi_evo")
ap.add_argument("--out", default="champion_test")
ap.add_argument("--procs", type=int, default=2)
ap.add_argument("--gens", type=int, default=150)
ap.add_argument("--n-env", type=int, default=45)
ap.add_argument("--seeds", type=int, default=3, help="learner random seeds per environment")
a = ap.parse_args()
if os.path.abspath(a.out) == os.path.abspath(a.src):
    raise SystemExit("--out must differ from --src")
S = json.load(open(os.path.join(a.src, "state.json")))  # read only
champ = S["nodes"][S["champ"]]["prog"]
print("champion differs from the seed learner in:", E.diff_of(champ, E.SEED_LEARNER) or "nothing")
os.makedirs(a.out, exist_ok=True)
R = E.Runner(a.procs, a.gens, os.path.join(a.out, "evalcache.jsonl"))
envs = make_envs("test", TEST_BASE + 777, a.n_env)  # fresh set, never used by the run
seed_T = np.zeros((a.seeds, a.n_env))
champ_T = np.zeros((a.seeds, a.n_env))
for off in range(a.seeds):
    seed_T[off] = E.Ts(R.eval(E.SEED_LEARNER, envs, off))
    champ_T[off] = E.Ts(R.eval(champ, envs, off))
    print(f"seed {off}: seed learner T={seed_T[off].mean():.3f}   champion T={champ_T[off].mean():.3f}", flush=True)
s, c = seed_T.mean(0), champ_T.mean(0)  # average over learner seeds, one number per environment
d = c - s
lo, hi = boot_ci(d)
print(f"\n=== {a.n_env} fresh environments x {a.seeds} learner seeds ===")
print(f"seed learner   mean T {s.mean():.3f}")
print(f"champion       mean T {c.mean():.3f}")
print(f"paired gain    {d.mean():+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   champion better in {int((d > 0).sum())}/{a.n_env} environments")
fam = {}
for f in FAMILIES:
    idx = [i for i, e in enumerate(envs) if e["family"] == f]
    fam[f] = (float(s[idx].mean()), float(c[idx].mean()))
    print(f"  {f:9s} {fam[f][0]:.2f} -> {fam[f][1]:.2f}")
print("verdict:", "the champion learner is better" if lo > 0 else "the champion learner is worse" if hi < 0 else "no detectable difference (the interval includes zero)")
json.dump(dict(seed=s.tolist(), champion=c.tolist(), gain=float(d.mean()), ci=[float(lo), float(hi)], per_family=fam),
          open(os.path.join(a.out, "result.json"), "w"), indent=1)
