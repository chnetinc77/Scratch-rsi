"""
rl_improver.py - does REINFORCEMENT LEARNING of the improver help?  A pre-registered, equal-training-budget comparison (pure numpy; no LLM; checkpointed).

The improver's decision: at every step of the feature search, which variation operator to try next (op, arg, const, insert, delete, view, cross).
Task family: hidden-motif regression tasks (library_learning.make_task_motif; no engine needed). Success = error <= THR on a fresh sample; budget 1500 evaluations.
Reward of an episode (one search run) = 0 if unsolved, else 1 - 0.5 * found_at / budget  (earlier success is better).
Improvers compared on the SAME fresh held-out tasks and seeds:
  uniform      equal probability for every operator (reference)
  bandit       online credit assignment on immediate fitness improvement (the variant that was worse than uniform before)
  metasearch   best of N random operator-rate vectors, chosen on training episodes, N x E = the SAME number of training episodes as RL
  rl_cf        REINFORCE, context-free softmax over operators (learned across episodes from the TRUE outcome)
  rl_ctx       REINFORCE, softmax whose logits depend on progress, relative best fitness and stagnation
Each trained method is trained REPEATS times from scratch (different seeds) to expose training variance; the unit of analysis is the TASK (costs averaged over repeats and seeds).
Pre-registered rule: RL "works" iff rl_cf or rl_ctx beats uniform AND beats metasearch, each with a paired sign-flip p < 0.05 over the fresh tasks (positive saving).
Honest scope: operator selection in one search procedure on a constructed task family - a mechanism test, not evidence about general RSI.
  nohup env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 rl_improver.py --procs 3 --out rl_out > rl.txt 2>&1 &
"""
import argparse, json, multiprocessing as mp, os, time
from collections import deque
import numpy as np
import feature_gp as F
import library_learning as LL

NK = len(F.KINDS)
FLOOR = 0.02


def softmax(z):
    z = z - z.max(); p = np.exp(z); return p / p.sum()


def mix(p):  # keep every operator reachable
    return (1 - NK * FLOOR) * p + FLOOR


def reward(found, budget):
    return 0.0 if found is None else 1.0 - 0.5 * found / budget


def run_episode(a):
    task, seed, budget, thr, mode, param = a
    rng = np.random.default_rng(seed)
    train, test = [task["train"]], [task["test"]]
    pop = 100
    P = [F.new_prog(rng) for _ in range(pop)]
    fit = [F.error(p, train) + 0.002 * len(p["code"]) for p in P]
    items = {i: (P[i], fit[i]) for i in range(pop)}
    Q, nxt, evals = deque(range(pop)), pop, pop
    init_best = best = min(fit); best_prog = P[int(np.argmin(fit))]
    last_imp, found = evals, None
    phis, acts = [], []
    succ, tries = np.ones(NK), np.full(NK, 2.0)
    while evals < budget:
        phi = np.array([1.0, evals / budget, best / (init_best + 1e-9), min((evals - last_imp) / 200.0, 1.0)])
        if mode == "fixed":
            probs = param
        elif mode == "policy":
            probs = mix(softmax(param @ phi))
        else:  # bandit
            probs = 0.9 * (succ / tries) / (succ / tries).sum() + 0.1 / NK
        k = int(rng.choice(NK, p=probs))
        if mode == "policy": phis.append(phi); acts.append(k)
        ids = list(items)
        par = min((ids[int(j)] for j in rng.integers(len(ids), size=5)), key=lambda i: items[i][1])
        onehot = np.zeros(NK); onehot[k] = 1.0
        child = F.mutate(items[par][0], rng, items[ids[int(rng.integers(len(ids)))]][0], onehot)
        f = F.error(child, train) + 0.002 * len(child["code"]); evals += 1
        if mode == "bandit":
            tries[k] += 1
            if f < items[par][1] - 1e-9: succ[k] += 1
        items[nxt] = (child, f); Q.append(nxt); nxt += 1
        del items[Q.popleft()]
        if f < best:
            best, best_prog, last_imp = f, child, evals
        if found is None and evals % 100 == 0 and F.error(best_prog, test) <= thr:
            found = evals
    out = dict(found=found)
    if mode == "policy": out.update(phis=np.array(phis), acts=np.array(acts))
    return out


def grad_of(results, R, theta, cf):
    base = R.mean()
    g = np.zeros_like(theta)
    for r, Ri in zip(results, R):
        phis, acts = r["phis"], r["acts"]
        S = np.array([softmax(theta @ ph) for ph in phis])
        oh = np.zeros_like(S); oh[np.arange(len(acts)), acts] = 1.0
        g += (Ri - base) * (((oh - S)[:, :, None]) * phis[:, None, :]).mean(0)
    g /= len(results)
    if cf: g[:, 1:] = 0.0
    return g


def train_rl(pool, tasks, a, seed, cf):
    theta = np.zeros((NK, 4))
    for it in range(a.iters):
        jobs = [(tasks[(it * a.batch + b) % len(tasks)], 1_000_000 * (seed + 1) + it * a.batch + b, a.budget, a.thr, "policy", theta) for b in range(a.batch)]
        res = pool.map(run_episode, jobs)
        R = np.array([reward(r["found"], a.budget) for r in res])
        g = grad_of(res, R, theta, cf)
        theta = theta + a.step * g / (np.linalg.norm(g) + 1e-9)
        print(f"      iter {it + 1}/{a.iters} mean reward {R.mean():.3f} solved {np.mean([r['found'] is not None for r in res]):.2f}", flush=True)
    return theta


def metasearch(pool, tasks, a, seed):
    rng = np.random.default_rng(555 + seed)
    n_ep = a.iters * a.batch
    per = max(1, n_ep // a.cands)
    best, best_r = None, -1.0
    for c in range(a.cands):
        v = rng.dirichlet(np.ones(NK)); v = mix(v)
        jobs = [(tasks[(c * per + b) % len(tasks)], 2_000_000 * (seed + 1) + c * per + b, a.budget, a.thr, "fixed", v) for b in range(per)]
        r = np.mean([reward(x["found"], a.budget) for x in pool.map(run_episode, jobs)])
        if r > best_r: best, best_r = v, r
    return best


def evaluate(pool, tasks, a, mode, param):
    jobs = [(t, 5000 + s, a.budget, a.thr, mode, param) for t in tasks for s in range(a.seeds)]
    res = pool.map(run_episode, jobs)
    cost = np.array([r["found"] if r["found"] is not None else 2 * a.budget for r in res], float).reshape(len(tasks), a.seeds)
    rew = np.array([reward(r["found"], a.budget) for r in res]).reshape(len(tasks), a.seeds)
    return cost, rew


def paired(x, y):  # per-task cost arrays; positive = y cheaper
    d = x - y
    flips = np.random.default_rng(0).choice([-1.0, 1.0], size=(20000, len(d)))
    p = float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
    return d.mean(), int((d > 0).sum()), int((d < 0).sum()), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--thr", type=float, default=0.03)
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--step", type=float, default=0.35, help="normalised REINFORCE step per iteration")
    ap.add_argument("--cands", type=int, default=16, help="random rate vectors in the metasearch comparator")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default="rl_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    train, test = LL.hard_tasks(a.n_train, 71000, "motif"), LL.hard_tasks(a.n_test, 72000, "motif")
    print(f"{len(train)} training and {len(test)} fresh test tasks; budget {a.budget}; training episodes per trained improver: {a.iters * a.batch}", flush=True)
    pool = mp.Pool(a.procs)
    costs, rews = {}, {}
    path = os.path.join(a.out, "state.json")
    st = json.load(open(path)) if os.path.exists(path) else {}
    def put(name, cost, rew, extra=None):
        costs[name], rews[name] = np.array(cost), np.array(rew)
        st[name] = dict(cost=np.array(cost).tolist(), rew=np.array(rew).tolist(), extra=extra)
        json.dump(st, open(path, "w"))
    for name, v in st.items():
        costs[name], rews[name] = np.array(v["cost"]), np.array(v["rew"])
    if "uniform" not in costs:
        put("uniform", *evaluate(pool, test, a, "fixed", np.full(NK, 1.0 / NK)))
        put("bandit", *evaluate(pool, test, a, "bandit", None))
    for r in range(a.repeats):
        if f"rl_cf_{r}" not in costs:
            print(f"repeat {r}: training rl_cf", flush=True)
            th = train_rl(pool, train, a, r, True); put(f"rl_cf_{r}", *evaluate(pool, test, a, "policy", th), extra=th.tolist())
            print(f"repeat {r}: training rl_ctx", flush=True)
            th = train_rl(pool, train, a, 100 + r, False); put(f"rl_ctx_{r}", *evaluate(pool, test, a, "policy", th), extra=th.tolist())
            print(f"repeat {r}: metasearch", flush=True)
            v = metasearch(pool, train, a, r); put(f"meta_{r}", *evaluate(pool, test, a, "fixed", v), extra=v.tolist())
    summarize(a, costs, rews)


def summarize(a, costs, rews):
    names = sorted(costs)
    print("\nHELD-OUT RESULTS (%d fresh tasks x %d seeds; budget %d)" % (costs["uniform"].shape[0], costs["uniform"].shape[1], a.budget))
    for n in names:
        print(f"  {n:10s} solved {100 * np.mean(costs[n] < 2 * a.budget):5.1f}% | mean cost {costs[n].mean():7.0f} | mean reward {rews[n].mean():.3f}")
    def per_task(prefix):
        ks = [n for n in names if n.startswith(prefix)]
        return np.mean([costs[k].mean(1) for k in ks], axis=0) if ks else None
    U = costs["uniform"].mean(1)
    print("\nPAIRED over tasks (costs averaged over repeats and seeds; positive saving = better than the second):")
    for lab, pre in (("rl_cf", "rl_cf_"), ("rl_ctx", "rl_ctx_"), ("metasearch", "meta_")):
        X = per_task(pre)
        if X is None: continue
        s, w, l, p = paired(U, X); print(f"  {lab:10s} vs uniform   : saving {s:+7.0f} evaluations, better in {w}, worse in {l}, p = {p:.3f}")
    B = costs["bandit"].mean(1); s, w, l, p = paired(U, B); print(f"  bandit     vs uniform   : saving {s:+7.0f}, better in {w}, worse in {l}, p = {p:.3f}")
    M = per_task("meta_")
    for lab, pre in (("rl_cf", "rl_cf_"), ("rl_ctx", "rl_ctx_")):
        X = per_task(pre)
        if X is not None and M is not None:
            s, w, l, p = paired(M, X); print(f"  {lab:10s} vs metasearch: saving {s:+7.0f} evaluations, better in {w}, worse in {l}, p = {p:.3f}")
    ks = [n for n in names if n.startswith("rl_cf_") or n.startswith("rl_ctx_")]
    print("\ntraining variance (each trained improver alone vs uniform, mean cost saving):", {n: round(float(U.mean() - costs[n].mean()), 0) for n in ks})
    print("RULE: RL works only if rl_cf or rl_ctx beats BOTH uniform and metasearch with p < 0.05 (positive saving).")


if __name__ == "__main__":
    main()
