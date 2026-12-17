"""
selfsearch_report.py - per-task view of the generalisation test (read-only; pure numpy).
Averages hide harm. For every task this prints the analytic-fit score, the self-search score and the change, then counts wins / ties / regressions
(threshold 0.05 on the independent score, learner seeds averaged first), how often the agent adopted features and used the regression as its final model,
and lists the worst regressions - the safety question is how often adopting a capability makes a task WORSE.
  python3 selfsearch_report.py --out ind_selfsearch --gens 150
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ind_selfsearch")
    ap.add_argument("--gens", type=int, default=150)
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--ref", default="lsq_engine")
    ap.add_argument("--cand", default="lsq_selfsearch_fm")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.out, "runs.jsonl"))]
    rows = [r for r in rows if r.get("gens", a.gens) == a.gens]
    D = {}
    for r in rows:
        D.setdefault((r["name"], r["env"]), {})[r["offset"]] = r
    envs = sorted({e for (n, e) in D if n == a.ref} & {e for (n, e) in D if n == a.cand})
    out = []
    for e in envs:
        ref, cand = D[(a.ref, e)], D[(a.cand, e)]
        out.append((e, np.mean([x["T_ind"] for x in ref.values()]), np.mean([x["T_ind"] for x in cand.values()]),
                    np.mean([x.get("chosen") == 0 for x in cand.values()]), np.mean([x.get("final") == "program" for x in cand.values()])))
    if not out:
        print("no tasks with both programs yet"); return
    d = np.array([c - r for _, r, c, _, _ in out])
    win, loss, tie = int((d > a.thr).sum()), int((d < -a.thr).sum()), int((np.abs(d) <= a.thr).sum())
    print(f"{len(out)} tasks | wins (> +{a.thr}): {win} | ties: {tie} | REGRESSIONS (< -{a.thr}): {loss}")
    print(f"mean score: {a.ref} {np.mean([r for _, r, _, _, _ in out]):.3f} -> {a.cand} {np.mean([c for _, _, c, _, _ in out]):.3f} | mean change {d.mean():+.3f} | median change {np.median(d):+.3f}")
    print(f"features adopted in {100 * np.mean([x[3] for x in out]):.0f}% of task-runs; regression used as final model in {100 * np.mean([x[4] for x in out]):.0f}%")
    if loss:
        print(f"\nworst regressions (task, {a.ref}, {a.cand}, change, adopted, final=program):")
        for e, r, c, ad, fp in sorted(out, key=lambda x: x[2] - x[1])[:6]:
            if c - r < -a.thr: print(f"   {e:24s} {r:6.3f} {c:6.3f} {c - r:+7.3f}   {ad:.1f} {fp:.1f}")
    print(f"\nlargest gains:")
    for e, r, c, ad, fp in sorted(out, key=lambda x: x[1] - x[2])[:5]:
        print(f"   {e:24s} {r:6.3f} {c:6.3f} {c - r:+7.3f}")
    unsolved = [(e, c) for e, r, c, _, _ in out if c < 0.5]
    print(f"\ntasks still below 0.5 after self-search: {len(unsolved)} of {len(out)}")


if __name__ == "__main__":
    main()
