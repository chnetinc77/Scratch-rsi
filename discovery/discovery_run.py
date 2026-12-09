"""
discovery_run.py - the 45-minute, pure-numpy DISCOVERY experiment (safe: no LLM, no network, no source editing, no code execution).

Question: can evolutionary search, from generic array building blocks and with no human-supplied solution, REDISCOVER a
weight-fitting algorithm (ordinary least squares / ridge) that beats random perturbation - the one capability that gave
Agent A +0.2? Two vocabularies are compared on identical problems: L0 (fine-grained primitives) and L1 (adds GRAM = M'M
and CORR = M't). Every run is judged on fresh problems the search never saw (regret vs OLS; 0 = as good as OLS).
Workers run independent seeds in parallel until the time is up. Nothing here touches Agent A, the physics engine, the
overnight experiment folder, or any service. Output goes only to --out.

  python3 discovery_run.py --minutes 45 --procs 5 --out discovery_out        (launch with nohup)
  python3 discovery_run.py --out discovery_out --summary                     (safe to run any time)
"""
import argparse, json, multiprocessing as mp, os, time
import numpy as np
import array_gp as G


def worker(args):
    wid, vocab, minutes, budget, out, easy, base = args
    deadline = time.time() + minutes * 60
    seed = base + 1000 * (wid + 1)  # --seed-base keeps a second launch from repeating the first launch's problems and search seeds
    while time.time() < deadline - 20:
        G.set_vocab(vocab)
        t0 = time.time()
        r = G.search_aging(seed, budget=budget, easy=easy, shape=True, every=2000, deadline=deadline - 5)
        hard = G.Bench(seed, shape=False, easy=False).regret(r["prog"])  # does it also work on the hard family it never trained on?
        row = dict(vocab=vocab, seed=seed, found_at=r["found_at"], regret=r["regret"], regret_hard=hard, family="easy" if easy else "hard", evals_done=r["history"][-1][0] if r["history"] else 0,
                   seconds=round(time.time() - t0), program=G.show(r["prog"]), trajectory=r["history"][::10])
        with open(os.path.join(out, "results.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        seed += 1
    return wid


def summary(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))] if os.path.exists(os.path.join(out, "results.jsonl")) else []
    seen, uniq = set(), []
    for r in rows:  # a repeated (vocabulary, seed) is the same experiment twice, not two independent runs
        if (r["vocab"], r["seed"]) not in seen:
            seen.add((r["vocab"], r["seed"])); uniq.append(r)
    if len(uniq) < len(rows): print(f"note: {len(rows) - len(uniq)} repeated (vocabulary, seed) runs ignored")
    rows = uniq
    if not rows:
        print("no finished runs yet")
        return
    print(f"{len(rows)} finished runs\n")
    for v in sorted({r["vocab"] for r in rows}):
        R = [r for r in rows if r["vocab"] == v]
        rg = np.array([r["regret"] for r in R]); f = [r["found_at"] for r in R if r["found_at"] is not None]
        print(f"{v}: runs {len(R)} | reached regret <= 0.05 (as good as OLS on fresh problems): {len(f)}/{len(R)}"
              + (f" (median evaluations {int(np.median(f))})" if f else "") +
              f" | final regret: median {np.median(rg):+.3f}, best {rg.min():+.3f}, worst {rg.max():+.3f}"
              f" | on the HARD family: median {np.median([r['regret_hard'] for r in R]):+.3f}, best {min(r['regret_hard'] for r in R):+.3f}"
              f" | mean evals per run {int(np.mean([r['evals_done'] for r in R]))}")
        best = min(R, key=lambda r: r["regret"])
        print(f"   best program (regret {best['regret']:+.3f}): {best['program']}")
    print("\nHonest reading: 'reached' means the search composed a working weight-fitting procedure from generic blocks on its own.")
    print("It is evidence about DISCOVERABILITY at this vocabulary level, not yet about improving Agent A's physics learner.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--vocabs", default="L0,L1")
    ap.add_argument("--budget", type=int, default=400000, help="evaluations per run")
    ap.add_argument("--family", default="easy", choices=["easy", "hard"], help="problems the search trains on (it is always also tested on the hard family)")
    ap.add_argument("--seed-base", type=int, default=0, help="use e.g. 500000 for a second launch so seeds do not repeat")
    ap.add_argument("--out", default="discovery_out")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary:
        summary(a.out)
    else:
        v = a.vocabs.split(",")
        jobs = [(i, v[i % len(v)], a.minutes, a.budget, a.out, a.family == "easy", a.seed_base) for i in range(a.procs)]
        with open(os.path.join(a.out, "START.json"), "w") as f:
            json.dump(dict(started=time.time(), args=vars(a)), f)
        with mp.Pool(a.procs) as p:
            p.map(worker, jobs)
        summary(a.out)
