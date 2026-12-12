"""
weakness_report.py - where is the learner still weak?  (read-only on results; pure numpy)
Reads ind_out/runs.jsonl from ind_eval.py and prints, per physics world, the absolute independent score T of each program (mean +/- s.e. over
environments, learner seeds averaged first), the remaining gap to a perfect score, and a ranking of the worlds by remaining gap for the best program.
This is the evidence for choosing the NEXT capability to search for: weights are no longer the problem if a world is already near 1.0.
  python3 weakness_report.py --out ind_out --gens 150
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ind_out")
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--field", default="T_ind")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.out, "runs.jsonl"))]
    rows = [r for r in rows if r.get("gens", a.gens) == a.gens]
    per = {}  # (program, family, env) -> list of T over learner seeds (duplicates of identical runs are harmless: same value)
    for r in rows:
        per.setdefault((r["name"], r["family"], r["env"]), {})[r["offset"]] = r[a.field]
    progs = sorted({k[0] for k in per})
    fams = sorted({k[1] for k in per})
    vals = {(p, f): np.array([np.mean(list(v.values())) for (pp, ff, e), v in per.items() if pp == p and ff == f]) for p in progs for f in fams}
    show = [p for p in progs if p in ("baseline", "lsq_engine", "lsq_discovered", "lsq_discovered_exp", "lsq_feat", "lsq_featsel")] or progs[:4]
    print(f"{'world':10s} " + " ".join(f"{p[:18]:>20s}" for p in show) + "   envs")
    for f in fams:
        cells = []
        for p in show:
            v = vals.get((p, f), np.array([]))
            cells.append(f"{v.mean():8.3f} +/- {v.std() / np.sqrt(max(len(v), 1)):5.3f}" if len(v) else " " * 20)
        print(f"{f:10s} " + " ".join(f"{c:>20s}" for c in cells) + f"   {len(vals[(show[0], f)])}")
    best = max((p for p in show if p != "baseline"), key=lambda p: np.mean([vals[(p, f)].mean() for f in fams if len(vals.get((p, f), []))]), default=None)
    if best:
        gap = sorted(((1 - vals[(best, f)].mean(), f) for f in fams if len(vals.get((best, f), []))), reverse=True)
        print(f"\nremaining gap to 1.0 for the strongest program ({best}), largest first:")
        for g, f in gap:
            print(f"   {f:10s} {g:.3f}" + ("   <- weakest: next capability should target this world" if g == gap[0][0] else ""))


if __name__ == "__main__":
    main()
