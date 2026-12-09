"""
discover_from_experience.py - discovery grounded in Agent A's OWN experience (pure numpy; safe; resumable).

Until now the search was trained on regression problems made by MY generator. Here the problems are harvested from the learner's own runs
(`ind_eval/harvest.py`): each is the output-weight fitting sub-problem the learner actually faced (activation matrix M and target t, split into
training and held-out rows). Search never sees the physics, the evaluator, or my generator. Held-out problems come from different environments.
Regret: 0 = as good as ordinary least squares on held-out rows of unseen problems.
  nohup python3 discover_from_experience.py --harvest ../ind_eval/harvest.pkl --seeds 6 --procs 3 --out exp_out > exp.txt 2>&1 &
  python3 discover_from_experience.py --out exp_out --summary
"""
import argparse, json, multiprocessing as mp, os, pickle, time
import numpy as np
import array_gp as G


def job(a):
    harvest, vocab, seed, budget, out, n_fit = a
    D = pickle.load(open(harvest, "rb"))
    G.set_vocab(vocab)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(D["train"]))[:n_fit]
    B = G.Bench.from_problems([D["train"][i] for i in idx], D["test"], shape=True)
    t = time.time()
    r = G.search_aging(seed, budget=budget, bench=B, every=1000)
    row = dict(vocab=vocab, seed=seed, found_at=r["found_at"], regret=r["regret"], ols_err=float(B.ols_te.mean()), n_train=len(idx), n_test=len(D["test"]),
               seconds=round(time.time() - t), program=G.show(r["prog"]))
    with open(os.path.join(out, "results.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def summary(out):
    p = os.path.join(out, "results.jsonl")
    rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    seen, U = set(), []
    for r in rows:
        if (r["vocab"], r["seed"]) not in seen:
            seen.add((r["vocab"], r["seed"])); U.append(r)
    if not U:
        print("no finished runs yet"); return
    print(f"{len(U)} runs; held-out problems from environments the search never saw\n")
    for v in sorted({r["vocab"] for r in U}):
        R = [r for r in U if r["vocab"] == v]
        rg = np.array([r["regret"] for r in R])
        print(f"{v}: runs {len(R)} | reached regret <= 0.05: {sum(r['found_at'] is not None for r in R)}/{len(R)} | regret median {np.median(rg):+.3f}, best {rg.min():+.3f}, worst {rg.max():+.3f} | OLS held-out error {R[0]['ols_err']:.3f}")
        b = min(R, key=lambda r: r["regret"])
        print(f"   best program (regret {b['regret']:+.3f}): {b['program']}")
    best = min(U, key=lambda r: r["regret"])
    print("\nTo test the best program inside Agent A's real learner with the independent evaluator:")
    print(f"   cd ~/Scratch-rsi/ind_eval && nohup nice -n 10 python3 ind_eval.py --mode discovered --program \"{best['program']}\" --out ind_out --procs 4 --envs 30 --seeds 2 > exp_discovered.txt 2>&1 &")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="../ind_eval/harvest.pkl")
    ap.add_argument("--vocabs", default="L1")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seed-base", type=int, default=9100)
    ap.add_argument("--budget", type=int, default=150000)
    ap.add_argument("--fit-problems", type=int, default=40, help="harvested problems used for fitness per run")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default="exp_out")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary:
        summary(a.out)
    else:
        p = os.path.join(a.out, "results.jsonl")
        done = {(json.loads(l)["vocab"], json.loads(l)["seed"]) for l in open(p)} if os.path.exists(p) else set()
        jobs = [(a.harvest, v, a.seed_base + i, a.budget, a.out, a.fit_problems) for i in range(a.seeds) for v in a.vocabs.split(",") if (v, a.seed_base + i) not in done]
        print(f"{len(jobs)} runs on {a.procs} processes", flush=True)
        with mp.Pool(a.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
                print(f"   {i}/{len(jobs)} {r['vocab']} seed {r['seed']}: found {r['found_at']} regret {r['regret']:+.3f} {r['seconds']}s", flush=True)
        summary(a.out)
