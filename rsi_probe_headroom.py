"""
rsi_probe_headroom.py - WHERE is the headroom?   (read-only probe)

The ablation shows the champion's gain is about one simple change (almost no parent-selection pressure), and
nothing else the search edited mattered. So the programs we made editable have little left to give. Before
building anything else, measure the ceiling: give the SAME learner (seed and champion) 8x, 16x more search
effort and see whether it keeps improving.
  - T keeps rising with effort  -> search-limited: a better search algorithm has real room to win.
  - T flattens out              -> representation-limited: the learner cannot express more; improving it needs
                                   new building blocks (operations, views, structure), not tuning.
Writes only to --out.   python3 rsi_probe_headroom.py --src rsi_evo --out probe_headroom --procs 4
"""
import argparse, json, os
import numpy as np
import rsi_evolve2 as E
from rsi_loop import make_envs, TEST_BASE, FAMILIES

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="rsi_evo")
ap.add_argument("--out", default="probe_headroom")
ap.add_argument("--procs", type=int, default=2)
ap.add_argument("--gens-list", default="75,150,300,600,1200")
ap.add_argument("--n-env", type=int, default=20)
ap.add_argument("--seeds", type=int, default=2)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
S = json.load(open(os.path.join(a.src, "state.json")))
progs = {"seed": E.SEED_LEARNER, "champion": E.migrate(S["nodes"][S["champ"]]["prog"])}
envs = make_envs("test", TEST_BASE + 7373, a.n_env)  # fresh set used by nothing else
fam = [e["family"] for e in envs]
rows = []
print(f"{'search effort (generations)':28s} {'seed':>6s} {'champion':>9s}   champion by world: " + "  ".join(f"{f[:5]:>5s}" for f in FAMILIES), flush=True)
for g in [int(x) for x in a.gens_list.split(",")]:
    R = E.Runner(a.procs, g, os.path.join(a.out, f"cache_{g}.jsonl"))
    T = {k: np.mean([E.Ts(R.eval(p, envs, o)) for o in range(a.seeds)], axis=0) for k, p in progs.items()}
    byf = [float(np.mean([t for t, f in zip(T["champion"], fam) if f == fw])) for fw in FAMILIES]
    rows.append((g, float(T["seed"].mean()), float(T["champion"].mean()), byf))
    print(f"{g:28d} {T['seed'].mean():6.3f} {T['champion'].mean():9.3f}   " + "  ".join(f"{x:5.2f}" for x in byf), flush=True)
    del R
print("\nchange per doubling of search effort (champion):")
for (g0, _, c0, _), (g1, _, c1, _) in zip(rows, rows[1:]):
    print(f"  {g0:5d} -> {g1:5d} generations: {c1 - c0:+.3f}")
json.dump(rows, open(os.path.join(a.out, "result.json"), "w"))
print("\nRising steadily = search-limited. Flat after the first doublings = representation-limited.")
