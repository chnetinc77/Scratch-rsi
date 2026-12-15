"""
feature_transfer.py - does the meta-searched improver TRANSFER to a different search task?   (pure numpy; safe; resumable)

`meta_rates.py` tuned six operator probabilities on ONE task (level-1: discovering a weight-fitting program). Here the SAME numbers are used, unchanged, in the
level-2 feature search (`feature_gp.py`, a different task with different data, vocabulary and fitness) and compared with uniform operator rates, paired by seed.
Mapping: the six tuned rates go to op/arg/const/insert/delete/cross; the extra level-2 operator 'view' gets their mean; all renormalised.
Outcome per run: evaluations until the best program's error on FRESH environments reaches the structure threshold (pendulum 0.0090, drop 0.0120; the structures found
earlier reach 0.0079 and 0.0109); not reached = 2 x budget. Paired sign-flip permutation test over all (world, seed) pairs.
Disclosure: transfer to a different task family is the test; same worlds and the same operator vocabulary type, so it is near transfer, not far transfer.
  nohup env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 feature_transfer.py --rates-from meta_out/results.jsonl --procs 3 --out transfer_out > transfer.txt 2>&1 &
  python3 feature_transfer.py --out transfer_out --summary
"""
import argparse, json, multiprocessing as mp, os, sys, time
import numpy as np
import feature_gp as F



def _patch_feature_gp(F):
    """Self-contained: if the folder still has the OLD feature_gp.py, install the new operator-probability search from here (no second upload needed)."""
    if hasattr(F, "KINDS"):
        return False
    from collections import deque
    F.KINDS = ["op", "arg", "const", "insert", "delete", "view", "cross"]

    def mutate(p, rng, other, probs=None):
        q = json.loads(json.dumps(p)); c = q["code"]
        k = F.KINDS[int(rng.choice(len(F.KINDS), p=probs))] if probs is not None else rng.choice(F.KINDS)
        if k == "op": c[int(rng.integers(len(c)))][0] = int(rng.integers(len(F.OPS)))
        elif k == "arg": c[int(rng.integers(len(c)))][1 + int(rng.integers(2))] = int(rng.integers(1 << 12))
        elif k == "const":
            j = int(rng.integers(3)); q["consts"][j] = float(np.clip(q["consts"][j] * 10 ** rng.normal(0, 0.5), 1e-6, 1e3))
        elif k == "insert" and len(c) < 9: c.insert(int(rng.integers(len(c) + 1)), F.new_instr(rng))
        elif k == "delete" and len(c) > 1: c.pop(int(rng.integers(len(c))))
        elif k == "view": q["view"] = int(rng.integers(3))
        elif k == "cross":
            o = other["code"]; a_, b_ = int(rng.integers(len(c) + 1)), int(rng.integers(len(o) + 1))
            c[:] = (c[:a_] + o[b_:])[:9] or [F.new_instr(rng)]
        return q

    def search(train_envs, seed, budget, pop=100, probs=None, fresh_envs=None, thr=None, every=500):
        rng = np.random.default_rng(seed)
        P = [F.new_prog(rng) for _ in range(pop)]
        Fit = [F.error(p, train_envs) + 0.002 * len(p["code"]) for p in P]
        items = {i: (P[i], Fit[i]) for i in range(pop)}
        Q, nxt, evals, found_at = deque(range(pop)), pop, pop, None
        while evals < budget:
            ids = list(items)
            par = min((ids[int(j)] for j in rng.integers(len(ids), size=5)), key=lambda i: items[i][1])
            child = mutate(items[par][0], rng, items[ids[int(rng.integers(len(ids)))]][0], probs)
            items[nxt] = (child, F.error(child, train_envs) + 0.002 * len(child["code"])); Q.append(nxt); nxt += 1; evals += 1
            del items[Q.popleft()]
            if fresh_envs is not None and found_at is None and evals % every == 0:
                if F.error(min(items.values(), key=lambda x: x[1])[0], fresh_envs) <= thr: found_at = evals
        best = min(items.values(), key=lambda x: x[1])[0]
        return (best, found_at) if fresh_envs is not None else best

    F.mutate, F.search = mutate, search
    return True


THR = {"pendulum": 0.0090, "drop": 0.0120}
_S = {}


def init(adapter_dir):
    _patch_feature_gp(F)
    sys.path.insert(0, adapter_dir); sys.path.insert(0, os.path.join(adapter_dir, "..", "ind_eval"))
    import ind_eval as I
    I.init(adapter_dir)
    _S["I"], _S["A"] = I, I._S["A"]


def job(a):
    world, seed, variant, probs, budget, out = a
    I, A = _S["I"], _S["A"]
    tr = F.make_envs(I, A, world, 6, 5000, seed=1)
    fresh = F.make_envs(I, A, world, 12, 8000, seed=2)
    t = time.time()
    p, found = F.search(tr, 100 + seed, budget, probs=probs, fresh_envs=fresh, thr=THR[world])
    row = dict(world=world, seed=seed, variant=variant, budget=budget, found_at=found, final_error=F.error(p, fresh), seconds=round(time.time() - t))
    with open(os.path.join(out, "results.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def summary(out):
    p = os.path.join(out, "results.jsonl")
    rows = {}
    for l in (open(p) if os.path.exists(p) else []):
        r = json.loads(l); rows.setdefault((r["world"], r["seed"], r["variant"]), r)
    pairs = sorted({(w, s) for (w, s, v) in rows if (w, s, "uniform") in rows and (w, s, "tuned") in rows})
    if not pairs:
        print("no complete pairs yet"); return
    budget = rows[(pairs[0][0], pairs[0][1], "uniform")]["budget"]
    cost = lambda r: r["found_at"] if r["found_at"] is not None else 2 * budget
    print(f"{len(pairs)} paired runs, budget {budget} evaluations (not reached = {2 * budget})\n")
    for w in sorted({w for w, _ in pairs}):
        for v in ("uniform", "tuned"):
            R = [rows[(w, s, v)] for ww, s in pairs if ww == w]
            f = [r["found_at"] for r in R if r["found_at"] is not None]
            print(f"{w:9s} {v:8s} reached {len(f)}/{len(R)} | median cost {int(np.median([cost(r) for r in R]))} | median final fresh error {np.median([r['final_error'] for r in R]):.4f}")
    d = np.array([cost(rows[(w, s, "uniform")]) - cost(rows[(w, s, "tuned")]) for w, s in pairs], float)  # positive = tuned cheaper
    flips = np.random.default_rng(0).choice([-1.0, 1.0], size=(20000, len(d)))
    pv = float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
    print(f"\npaired cost difference (uniform - tuned): mean {d.mean():+.0f} evaluations; tuned cheaper in {(d > 0).sum()}, dearer in {(d < 0).sum()}, tied {(d == 0).sum()}; sign-flip p = {pv:.3f} (two-sided)")
    print("verdict:", "tuned rates transfer: faster structure discovery on a different task" if (pv < 0.05 and d.mean() > 0) else "no detectable transfer" if pv >= 0.05 else "tuned rates are WORSE on the new task")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates-from", default="meta_out/results.jsonl")
    ap.add_argument("--adapter-dir", default="/root/Scratch-rsi/agent_a_evo12")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default="transfer_out")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if _patch_feature_gp(F): print("note: feature_gp.py in this folder is the old version; using the built-in operator-probability search instead", flush=True)
    if a.summary:
        summary(a.out); raise SystemExit
    C = {}
    for l in open(a.rates_from):
        r = json.loads(l)
        if r["phase"] == "train": C.setdefault(r["cid"], {})[r["seed"]] = r
    cost = lambda r: r["found_at"] if r["found_at"] is not None else 2 * r["budget"]
    best = min(C, key=lambda c: (np.mean([cost(r) for r in C[c].values()]), np.mean([r["regret"] for r in C[c].values()])))
    r6 = np.array(next(iter(C[best].values()))["rates"], float)  # op arg const insert delete crossover
    tuned = np.array([r6[0], r6[1], r6[2], r6[3], r6[4], r6.mean(), r6[5]]); tuned /= tuned.sum()  # KINDS order: op arg const insert delete view cross
    uniform = np.full(len(F.KINDS), 1.0 / len(F.KINDS))
    print(f"tuned rates taken from candidate {best}: {dict(zip(F.KINDS, np.round(tuned, 3)))}", flush=True)
    p = os.path.join(a.out, "results.jsonl")
    done = {(json.loads(l)["world"], json.loads(l)["seed"], json.loads(l)["variant"]) for l in open(p)} if os.path.exists(p) else set()
    jobs = [(w, s, v, pr, a.budget, a.out) for w in ("pendulum", "drop") for s in range(a.seeds) for v, pr in (("uniform", uniform), ("tuned", tuned)) if (w, s, v) not in done]
    print(f"{len(jobs)} runs on {a.procs} processes", flush=True)
    with mp.Pool(a.procs, initializer=init, initargs=(a.adapter_dir,)) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            if i % 6 == 0: print(f"   {i}/{len(jobs)}", flush=True)
    summary(a.out)
