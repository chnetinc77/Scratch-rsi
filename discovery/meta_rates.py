"""
meta_rates.py - IMPROVER-LEVEL test with the TRUE meta-objective (pure numpy; safe; resumable).

Motivation (measured on the VPS, 16 paired seeds): search that LEARNED its operator rates from immediate fitness improvements ('ADAPT') found the
level-1 solver in 0/16 runs versus 6/16 for fixed uniform rates (all 6 informative pairs favoured uniform, sign test p = 0.031). The improver's own proxy
(immediate success of an operator) diverged from its true objective (discovering the solver). Here the OUTER loop judges each candidate operator-rate vector
by its actual discovery outcome on TRAINING seeds, keeps the best, and tests it against uniform rates on FRESH seeds (paired: same problems, same random streams).
Outer score per run = evaluations until the best program is within 0.05 of least squares (not reached = 2x budget); ties broken by final regret.
Honest scope: this tunes six numbers (the operator rates) by search against the real objective - it is meta-optimisation, not an improver that rewrites its own rules.
  nohup env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 meta_rates.py --procs 3 --out meta_out > meta.txt 2>&1 &
  python3 meta_rates.py --out meta_out --summary
"""
import argparse, json, multiprocessing as mp, os, time
import numpy as np
import array_gp as G


def job(a):
    cid, rates, seed, budget, out, phase = a
    G.set_vocab("L1")
    t = time.time()
    r = G.search_aging(seed, budget=budget, easy=True, shape=True, every=1000, rates=rates)
    row = dict(phase=phase, cid=cid, rates=[round(float(x), 4) for x in rates], seed=seed, budget=budget, found_at=r["found_at"], regret=r["regret"], seconds=round(time.time() - t))
    with open(os.path.join(out, "results.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def load(out):
    p = os.path.join(out, "results.jsonl")
    seen, rows = set(), []
    for l in (open(p) if os.path.exists(p) else []):
        r = json.loads(l)
        if (r["phase"], r["cid"], r["seed"]) not in seen:
            seen.add((r["phase"], r["cid"], r["seed"])); rows.append(r)
    return rows


def cost(r): return r["found_at"] if r["found_at"] is not None else 2 * r["budget"]


def summary(out, best_override=None):
    rows = load(out)
    tr = [r for r in rows if r["phase"] == "train"]
    if not tr and best_override is None:
        print("no results yet"); return
    if tr: print(f"operator order: {G.MUT}\n\nPHASE 1 - candidates judged on TRAINING seeds (lower mean cost = better)")
    C = {}
    for r in tr: C.setdefault(r["cid"], []).append(r)
    ranked = sorted(C.items(), key=lambda kv: (np.mean([cost(r) for r in kv[1]]), np.mean([r["regret"] for r in kv[1]])))
    for cid, R in ranked[:8]:
        print(f"  cand {cid:2d} rates {R[0]['rates']}  reached {sum(r['found_at'] is not None for r in R)}/{len(R)}  mean cost {np.mean([cost(r) for r in R]):8.0f}  mean final regret {np.mean([r['regret'] for r in R]):+.3f}")
    te = [r for r in rows if r["phase"] == "test"]
    if te:
        best = best_override if best_override is not None else ranked[0][0]
        U = {r["seed"]: r for r in te if r["cid"] == 0}
        B = {r["seed"]: r for r in te if r["cid"] == best}
        seeds = sorted(set(U) & set(B))
        if seeds:
            d = np.array([cost(U[s]) - cost(B[s]) for s in seeds], float)  # positive = tuned rates cheaper
            flips = np.random.default_rng(0).choice([-1.0, 1.0], size=(20000, len(d)))
            p = float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
            print(f"\nPHASE 2 - FRESH seeds, paired: uniform vs tuned (cand {best}, rates {B[seeds[0]]['rates']})")
            print(f"  uniform reached {sum(U[s]['found_at'] is not None for s in seeds)}/{len(seeds)}, tuned reached {sum(B[s]['found_at'] is not None for s in seeds)}/{len(seeds)}")
            print(f"  mean cost difference (uniform - tuned): {d.mean():+.0f} evaluations; tuned cheaper in {(d > 0).sum()}, dearer in {(d < 0).sum()}; sign-flip p = {p:.3f} (two-sided)")
            print("  verdict:", "tuned rates beat uniform on fresh seeds (improver-level gain from meta-search against the true objective)" if (p < 0.05 and d.mean() > 0)
                  else "no detectable benefit of the tuned rates on fresh seeds" if p >= 0.05 else "tuned rates are WORSE than uniform on fresh seeds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, default=10)
    ap.add_argument("--train-seeds", type=int, default=8)
    ap.add_argument("--test-seeds", type=int, default=16)
    ap.add_argument("--budget", type=int, default=40000)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default="meta_out")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--best", type=int, default=None, help="REPLICATION: skip training, test this candidate index (from the original run) against uniform on NEW seeds")
    ap.add_argument("--test-base", type=int, default=30000, help="first seed of the test set (use e.g. 40000 for a fresh replication)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary:
        summary(a.out, a.best); raise SystemExit
    rng = np.random.default_rng(12345)
    cands = [np.full(len(G.MUT), 1.0 / len(G.MUT))]  # candidate 0 = uniform (the reference)
    for _ in range(a.candidates):
        v = rng.dirichlet(np.ones(len(G.MUT))) * 0.88 + 0.02  # every operator keeps at least 2%
        cands.append(v / v.sum())
    done = {(r["phase"], r["cid"], r["seed"]) for r in load(a.out)}
    jobs = [] if a.best is not None else [(c, cands[c], 20000 + s, a.budget, a.out, "train") for c in range(len(cands)) for s in range(a.train_seeds) if ("train", c, 20000 + s) not in done]
    print(f"phase 1: {len(jobs)} runs on {a.procs} processes", flush=True)
    with mp.Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            if i % 10 == 0: print(f"   {i}/{len(jobs)}", flush=True)
        C = {}
        for r in load(a.out):
            if r["phase"] == "train": C.setdefault(r["cid"], []).append(r)
        if a.best is not None:
            best = a.best
            print(f"REPLICATION on new seeds {a.test_base}..{a.test_base + a.test_seeds - 1}: candidate {best} {[round(float(x), 4) for x in cands[best]]} vs uniform", flush=True)
        else:
            best = min(C, key=lambda c: (np.mean([cost(r) for r in C[c]]), np.mean([r["regret"] for r in C[c]])))
            print(f"best on training seeds: candidate {best} {C[best][0]['rates']} (uniform = candidate 0)", flush=True)
        jobs = [(c, cands[c], a.test_base + s, a.budget, a.out, "test") for c in sorted({0, best}) for s in range(a.test_seeds) if ("test", c, a.test_base + s) not in done]
        print(f"phase 2: {len(jobs)} runs on FRESH seeds", flush=True)
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            if i % 10 == 0: print(f"   {i}/{len(jobs)}", flush=True)
    summary(a.out)
