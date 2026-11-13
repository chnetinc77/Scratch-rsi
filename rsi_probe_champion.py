"""
rsi_probe_champion.py - WHICH change made the v1 champion better?   (read-only probe)

The state probe showed the champion beats the seed (+0.063, CI excludes zero) while hand-written variants of
"small steps / random parent" do not clearly beat it. So something specific in the champion matters. This probe
takes the champion apart: for every procedure or parameter where it differs from the seed it builds
  seed + that change only      and      champion with that change reverted
and measures all of them on fresh held-out physics. Writes only to --out.

  python3 rsi_probe_champion.py --src rsi_evo --out probe_champion --procs 4
"""
import argparse, copy, json, os
import numpy as np
import rsi_evolve2 as E
from rsi_loop import make_envs, boot_ci, TEST_BASE

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="rsi_evo")
ap.add_argument("--out", default="probe_champion")
ap.add_argument("--procs", type=int, default=2)
ap.add_argument("--gens", type=int, default=150)
ap.add_argument("--n-env", type=int, default=45)
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
S = json.load(open(os.path.join(a.src, "state.json")))
champ = E.migrate(S["nodes"][S["champ"]]["prog"])
seed = copy.deepcopy(E.SEED_LEARNER)
parts = [("procs", k) for k in seed["procs"] if champ["procs"][k] != seed["procs"][k]] + \
        [("params", k) for k in seed["params"] if champ["params"][k] != seed["params"][k]]
label = lambda p: f"{p[1]} = {E.show(champ['procs'][p[1]])}" if p[0] == "procs" else f"param {p[1]} = {champ['params'][p[1]]:.4g}"
print("the champion differs from the seed in:", [label(p) for p in parts], flush=True)


def with_only(parts_on):
    p = copy.deepcopy(seed)
    for sec, k in parts_on:
        p[sec][k] = copy.deepcopy(champ[sec][k])
    return p


progs = {"seed": seed, "champion": champ}
for p in parts:
    progs[f"seed + only [{label(p)}]"] = with_only([p])
    rest = [q for q in parts if q != p]
    progs[f"champion without [{label(p)}]"] = with_only(rest)
R = E.Runner(a.procs, a.gens, os.path.join(a.out, "evalcache.jsonl"))
envs = make_envs("test", TEST_BASE + 6262, a.n_env)  # fresh set used by nothing else
res = {}
for name, prog in progs.items():
    assert E.static_check("L", prog)[0], name
    res[name] = np.mean([E.Ts(R.eval(prog, envs, o)) for o in range(a.seeds)], axis=0)
    print(f"{name[:78]:78s} mean T {res[name].mean():.3f}", flush=True)


def cmp(x, y, text):
    d = res[x] - res[y]
    lo, hi = boot_ci(d)
    v = "better" if lo > 0 else "worse" if hi < 0 else "no detectable difference"
    print(f"{text:70s} {d.mean():+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  {v}")


print(f"\n=== {a.n_env} fresh environments x {a.seeds} learner seeds, paired ===")
cmp("champion", "seed", "champion vs seed")
for p in parts:
    cmp(f"seed + only [{label(p)}]", "seed", f"ONLY this change vs seed: {label(p)[:40]}")
for p in parts:
    cmp(f"champion without [{label(p)}]", "champion", f"champion WITHOUT it vs champion: {label(p)[:40]}")
json.dump({k: v.tolist() for k, v in res.items()}, open(os.path.join(a.out, "result.json"), "w"))
print("\nA change that helps alone AND hurts when removed is carrying the gain; one that does neither is along for the ride.")
