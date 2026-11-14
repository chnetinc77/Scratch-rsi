"""
rsi_probe_state.py - is there ANYTHING for the search to find in the new state machinery?   (read-only probe)

In Experiment 2b no champion used a state feature, so the C1-vs-C0 gap cannot be credited to state. This probe
asks the direct question: do hand-written stateful mechanisms beat matched STATELESS programs on fresh
held-out physics?  (Hand-written on purpose: this is a test of the SUBSTRATE, not of discovery.)

  P0  seed learner
  P1  small steps, random parent        (what v1 and every 2b champion converged to; stateless)
  P2  P1 + success-rule step control    (sigma_mult follows a running success rate kept in register r0; STATEFUL)
  P3  P1 + stagnation-driven steps      (sigma_mult grows when progress stalls; uses stag, stateless)
  P4  P1 + success-driven structure     (pnode_mult follows the same running success rate; STATEFUL)
  P5  the v1 champion                   (if --src has one)

The two comparisons that matter: P2 vs P1 and P4 vs P1 (state vs matched stateless).
Writes only to --out.   python3 rsi_probe_state.py --src rsi_evo --out probe_state --procs 4
"""
import argparse, copy, json, os
import numpy as np
import rsi_evolve2 as E
from rsi_loop import make_envs, boot_ci, TEST_BASE, FAMILIES

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="rsi_evo")
ap.add_argument("--out", default="probe_state")
ap.add_argument("--procs", type=int, default=2)
ap.add_argument("--gens", type=int, default=150)
ap.add_argument("--n-env", type=int, default=45)
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

base = copy.deepcopy(E.SEED_LEARNER)
P = {"P0 seed learner": base}
p1 = copy.deepcopy(base); p1["procs"]["tourn"] = 1.0; p1["procs"]["sigma_mult"] = 0.2
P["P1 small steps, random parent"] = p1
ema = ["add", ["mul", ["var", "r0"], 0.8], ["mul", ["var", "succ"], 0.2]]  # running success rate
p2 = copy.deepcopy(p1); p2["procs"]["reg0"] = ema
p2["procs"]["sigma_mult"] = ["add", 1.0, ["mul", ["sub", ["var", "r0"], 0.2], 4.0]]  # 1/5 success rule
P["P2 + success-rule steps (state)"] = p2
p3 = copy.deepcopy(p1); p3["procs"]["sigma_mult"] = ["add", 0.2, ["mul", ["var", "stag"], 1.5]]
P["P3 + stagnation steps (stateless)"] = p3
p4 = copy.deepcopy(p1); p4["procs"]["reg0"] = ema
p4["procs"]["pnode_mult"] = ["add", 0.6, ["mul", ["max", ["sub", 0.2, ["var", "r0"]], 0.0], 8.0]]  # more structure when stuck
P["P4 + success-driven structure (state)"] = p4
sp = os.path.join(a.src, "state.json")
if os.path.exists(sp):
    S = json.load(open(sp))
    P["P5 v1 champion"] = E.migrate(S["nodes"][S["champ"]]["prog"])
for k, v in P.items():
    ok, why = E.static_check("L", v)
    assert ok, (k, why)

R = E.Runner(a.procs, a.gens, os.path.join(a.out, "evalcache.jsonl"))
envs = make_envs("test", TEST_BASE + 5151, a.n_env)  # fresh set used by nothing else
res = {}
for name, prog in P.items():
    res[name] = np.mean([E.Ts(R.eval(prog, envs, o)) for o in range(a.seeds)], axis=0)
    print(f"{name:42s} mean T {res[name].mean():.3f}", flush=True)
print(f"\n=== paired differences over {a.n_env} fresh environments x {a.seeds} learner seeds ===")
names = list(P)


def cmp(x, y, label):
    d = res[x] - res[y]
    lo, hi = boot_ci(d)
    v = "better" if lo > 0 else "worse" if hi < 0 else "no detectable difference"
    print(f"{label:48s} {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  {v}")


cmp(names[1], names[0], "small steps vs seed (the common finding)")
cmp(names[2], names[1], "STATE success-rule vs matched stateless")
cmp(names[3], names[1], "stagnation steps (stateless) vs small steps")
cmp(names[4], names[1], "STATE success-driven structure vs stateless")
if len(names) > 5:
    cmp(names[5], names[0], "v1 champion vs seed")
json.dump({k: v.tolist() for k, v in res.items()}, open(os.path.join(a.out, "result.json"), "w"))
print("\nIf the state programs do not beat the stateless ones, the substrate has no obvious value for this learner and")
print("the problem is the substrate, not the search. If they do, the search failed to find what was findable.")
