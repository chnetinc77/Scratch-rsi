"""
reeval_experience.py - re-score programs found by discover_from_experience.py with the ROBUST metric (read-only; pure numpy).
The first VPS summary used an unbounded regret that divided by ~1e-9 on the ~1% of harvested problems where ordinary least squares itself fails
(error clipped at 1.0), producing impossible values (-1192, -2470) and selecting a trivial program. This re-evaluates every stored program on the
held-out harvested problems and reports metrics that cannot be dominated by a few degenerate problems:
  shortfall      mean over problems of clip((err - err_ols) / max(1 - err_ols, 0.05), 0, 1)       0 = as good as OLS
  typical        median over problems of (err - err_ols)
  non-degenerate shortfall on the problems where OLS works (its held-out error < 0.9)
  failures       share of OLS-working problems (err_ols < 0.5) where the program's error is >= 0.999 (it breaks where OLS works)
  python3 reeval_experience.py --harvest ../ind_eval/harvest.pkl --results exp_out/results.jsonl
"""
import argparse, json, pickle, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ind_eval"))
from ind_eval import parse_program, exec_program  # whitelisted array operations only


def err(Mv, tv, w):
    if w is None or not np.all(np.isfinite(w)): return 1.0
    e = np.linalg.norm(Mv @ w - tv) / (np.linalg.norm(tv) + 1e-12)
    return float(min(e, 1.0)) if np.isfinite(e) else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="../ind_eval/harvest.pkl")
    ap.add_argument("--results", default="exp_out/results.jsonl")
    ap.add_argument("--extra", action="append", default=[], help="extra program text to score, e.g. the program from the first discovery run")
    a = ap.parse_args()
    D = pickle.load(open(a.harvest, "rb"))
    P = D["test"]
    e_ols = np.array([err(Mv, tv, np.linalg.lstsq(M, t, rcond=None)[0]) for M, t, Mv, tv in P])
    ok = e_ols < 0.9
    print(f"{len(P)} held-out problems; OLS held-out error mean {e_ols.mean():.3f}, median {np.median(e_ols):.3f}; OLS fails (>=0.9) on {int((~ok).sum())}\n")
    progs = []
    if os.path.exists(a.results):
        seen = set()
        for l in open(a.results):
            r = json.loads(l)
            if (r["vocab"], r["seed"]) not in seen:
                seen.add((r["vocab"], r["seed"])); progs.append((f"{r['vocab']}/{r['seed']}", r["program"]))
    progs += [(f"extra{i}", t) for i, t in enumerate(a.extra)]
    rows = []
    for name, text in progs:
        try:
            pr = parse_program(text)
        except Exception:
            continue
        e = np.array([err(Mv, tv, exec_program(pr, M, t)) for M, t, Mv, tv in P])
        short = np.clip((e - e_ols) / np.maximum(1 - e_ols, 0.05), 0, 1)
        fail = float(np.mean(e[e_ols < 0.5] >= 0.999)) if (e_ols < 0.5).any() else float("nan")
        rows.append((float(short[ok].mean()), float(short.mean()), float(np.median(e - e_ols)), fail, name, text))
    rows.sort()
    print(f"{'program':10s} {'non-degenerate':>15s} {'shortfall':>10s} {'typical':>9s} {'failures':>9s}")
    for nd, sh, ty, fl, name, text in rows:
        print(f"{name:10s} {nd:15.3f} {sh:10.3f} {ty:+9.3f} {fl:9.3f}   {text[:90]}")
    from math import comb
    groups = {}
    for nd, sh, ty, fl, name, text in rows:
        groups.setdefault(name.split("/")[0], []).append(nd <= 0.05)
    if groups:
        print("\nprograms that match OLS on the problems where OLS works (non-degenerate shortfall <= 0.05), by vocabulary:",
              {k: f"{sum(v)}/{len(v)}" for k, v in sorted(groups.items())})
        if {"L0", "L1"} <= set(groups):
            x, y = groups["L0"], groups["L1"]
            n, K, m = len(x) + len(y), sum(x) + sum(y), len(y)
            pm = lambda i: comb(K, i) * comb(n - K, m - i) / comb(n, m)
            obs = pm(sum(y))
            print(f"   Fisher exact (L1 vs L0) two-sided p = {sum(pm(i) for i in range(0, min(K, m) + 1) if pm(i) <= obs + 1e-12):.3f}")
    if rows:
        nd, sh, ty, fl, name, text = rows[0]
        print(f"\nbest by non-degenerate shortfall: {name} (shortfall {nd:.3f}, failures {fl:.3f})\nprogram: {text}")
        print("\nTo test it inside Agent A's real learner:\n   cd ~/Scratch-rsi/ind_eval && nohup nice -n 10 python3 ind_eval.py --mode discovered --program \"%s\" --out ind_exp --procs 3 --envs 30 --seeds 2 --only baseline,lsq_engine,lsq_discovered > exp_discovered.txt 2>&1 &" % text)


if __name__ == "__main__":
    main()
