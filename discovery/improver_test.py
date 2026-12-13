"""
improver_test.py - IMPROVER-LEVEL test on the discovery benchmark (pure numpy; safe; resumable).

Question: does a search procedure that LEARNS from the outcomes of its own experiments (credit assignment over its variation operators)
discover a weight-fitting algorithm faster than the same procedure with fixed operator rates? Everything else is identical and PAIRED:
same problems, same random streams, same vocabulary (L1: adds GRAM = M'M and CORR = M't), same budget. The metric is evaluations until the
best program's held-out regret vs ordinary least squares is <= 0.05 (runs that never get there count as 2x the budget).
Honest scope: the adaptive operator rates are one hand-designed learning rule - this tests whether learning inside the search helps, it is not
yet an improver that rewrites its own learning rule. Nothing here touches Agent A, the engine, or any service. Writes only to --out.
  nohup python3 improver_test.py --seeds 24 --procs 3 --out improver_out > improver.txt 2>&1 &
  python3 improver_test.py --out improver_out --summary
"""
import argparse, json, multiprocessing as mp, os, time
import numpy as np
import array_gp as G


def job(a):
    variant, seed, budget, out = a
    G.set_vocab("L1")
    t = time.time()
    r = G.search_aging(seed, budget=budget, easy=True, shape=True, every=1000, adapt=(variant == "ADAPT"))
    row = dict(variant=variant, seed=seed, budget=budget, found_at=r["found_at"], regret=r["regret"], seconds=round(time.time() - t), learned=r.get("learned"), program=G.show(r["prog"]))
    with open(os.path.join(out, "results.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def summary(out):
    p = os.path.join(out, "results.jsonl")
    rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    by = {}
    for r in rows:
        by.setdefault((r["variant"], r["seed"]), r)  # one result per (variant, seed): repeats are the same experiment
    seeds = sorted({s for (_, s) in by if ("FIXED", s) in by and ("ADAPT", s) in by})
    if not seeds:
        print("no complete (FIXED, ADAPT) pairs yet"); return
    budget = by[("FIXED", seeds[0])]["budget"]
    cost = lambda r: r["found_at"] if r["found_at"] is not None else 2 * budget
    print(f"{len(seeds)} paired seeds, budget {budget} evaluations per run; cost = evaluations to reach regret <= 0.05 (not reached = {2 * budget})\n")
    for v in ("FIXED", "ADAPT"):
        R = [by[(v, s)] for s in seeds]
        f = [r["found_at"] for r in R if r["found_at"] is not None]
        print(f"{v:6s}: reached {len(f)}/{len(R)} | median cost {int(np.median([cost(r) for r in R]))} | median evaluations among those reached {int(np.median(f)) if f else 'n/a'}"
              f" | median final regret {np.median([r['regret'] for r in R]):+.3f}")
    d = np.array([cost(by[("FIXED", s)]) - cost(by[("ADAPT", s)]) for s in seeds], float)  # positive = ADAPT cheaper
    rng = np.random.default_rng(0)
    flips = rng.choice([-1.0, 1.0], size=(20000, len(d)))
    p = float(((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12)).mean())
    print(f"\npaired difference in cost (FIXED - ADAPT): mean {d.mean():+.0f} evaluations; ADAPT cheaper in {(d > 0).sum()}/{len(d)} seeds, dearer in {(d < 0).sum()}; "
          f"sign-flip permutation p = {p:.3f} (two-sided)")
    L = [by[("ADAPT", s)]["learned"] for s in seeds if by[("ADAPT", s)].get("learned")]
    if L:
        print("operator success rates learned by ADAPT (mean over seeds):", {m: round(float(np.mean([l[m] for l in L])), 3) for m in L[0]})
    print("\nReading: a p-value above 0.05 means no detectable benefit of learning the operator rates at this sample size.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--seed-base", type=int, default=7000)
    ap.add_argument("--budget", type=int, default=150000)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default="improver_out")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary:
        summary(a.out)
    else:
        done = set()
        p = os.path.join(a.out, "results.jsonl")
        if os.path.exists(p):
            done = {(json.loads(l)["variant"], json.loads(l)["seed"]) for l in open(p)}
        jobs = [(v, a.seed_base + i, a.budget, a.out) for i in range(a.seeds) for v in ("FIXED", "ADAPT") if (v, a.seed_base + i) not in done]
        print(f"{len(jobs)} runs to do on {a.procs} processes", flush=True)
        with mp.Pool(a.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
                print(f"   {i}/{len(jobs)}  {r['variant']} seed {r['seed']}: found at {r['found_at']}  regret {r['regret']:+.3f}  {r['seconds']}s", flush=True)
        summary(a.out)
