"""
Audit 8 comparative experiment runner.

Six arms:
A passive Audit 5
B adversarial Audit 5
C adversarial Audit 6
D adversarial Audit 7
E adversarial Audit 8
F adversarial without auditor

Uses rsi_physics12 only. Writes results to a separate output directory.
No production files are modified.
"""

import argparse
import json
import multiprocessing as mp
import os

import numpy as np
import rsi_evolve3 as E
import rsi_physics12 as rp12
from rsi_loop import make_envs, boot_ci, TEST_BASE


def worker(task):
    env, prog, audit, adv_k, gens, off = task

    P = prog["params"]

    alg = {k: P[k] for k in rp12.DEFAULT_ALG}
    alg["extra_ops"] = tuple(P["extra_ops"])
    alg["levers"] = "window+trim"
    alg["adv_k"] = adv_k

    fns = {}
    for name, (_, lo, hi) in E.LEARNER_PROCS.items():
        fn = E.make_fn(prog["procs"][name], lo, hi)
        fn.const = not isinstance(prog["procs"][name], list)
        fns[name] = fn

    log = rp12.run(
        env["family"],
        1,
        1.0,
        P["cands"],
        gens,
        env["seed"] + off,
        pop=P["pop"],
        refine=3,
        choose=1,
        audit=audit,
        audit_cov=0.8,
        spaces=1,
        protect=int(P["protect"]),
        parsimony=P["parsimony"],
        alg=alg,
        params=env["params"],
        hooks=rp12.Hooks(fns),
        max_evals=E.GENS_CAP * gens,
    )

    if not log:
        raise RuntimeError("Experiment returned an empty log")

    f = log[-1]

    mean_delta = f.get("final_audit_mean_validation_delta")
    if mean_delta is None:
        mean_delta = float("nan")

    return (
        float(f["T"]),
        float(f["P"]),
        float(f["win_w"]),
        float(f["trim"]),
        int(f.get("final_audit_checked", 0)),
        int(f.get("final_audit_accepted", 0)),
        int(f.get("final_audit_rejected", 0)),
        float(mean_delta),
        int(f.get("evals", 0)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rsi_evo")
    ap.add_argument("--out", default="probe_arms5_pilot")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--adv-k", type=int, default=6)
    ap.add_argument("--n-per-depth", type=int, default=2)
    ap.add_argument("--n-phys", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()

    if a.adv_k < 2:
        raise ValueError("--adv-k must be at least 2 for adversarial arms")

    if os.path.exists(a.out) and os.listdir(a.out):
        raise RuntimeError(
            f"Output directory {a.out} is not empty. "
            "Choose a new --out directory to avoid overwriting results."
        )

    os.makedirs(a.out, exist_ok=True)

    state_path = os.path.join(a.src, "state.json")
    with open(state_path) as fh:
        S = json.load(fh)

    prog = E.migrate(S["nodes"][S["champ"]]["prog"])
    prog["procs"]["lsq_gate"] = 1.0

    envs = [
        dict(
            family="formula",
            seed=990000 + 100 * depth + i,
            params=dict(
                fseed=19000 + 100 * depth + i,
                depth=depth,
                nv=(i % 3) + 1,
            ),
        )
        for depth in (2, 3, 4, 5)
        for i in range(a.n_per_depth)
    ]

    envs += make_envs("test", TEST_BASE + 4747, a.n_phys)

    arms = {
        "A passive vs audit 5": (5, 1),
        "B adversary vs audit 5": (5, a.adv_k),
        "C adversary vs audit 6": (6, a.adv_k),
        "D adversary vs audit 7": (7, a.adv_k),
        "E adversary vs audit 8": (8, a.adv_k),
        "F adversary vs no auditor": (0, a.adv_k),
    }

    print(f"Tasks: {len(envs)}")
    print(f"Learner seeds: {a.seeds}")
    print(f"Generations per run: {a.gens}")
    print(f"Adversarial queries: {a.adv_k}")
    print(f"Processes: {a.procs}")
    print(f"Output: {a.out}")
    print("\nStarting six-arm experiment...\n", flush=True)

    R = {}

    with mp.Pool(a.procs, maxtasksperchild=40) as pool:
        for name, (audit, k) in arms.items():

            tasks = [
                (env, prog, audit, k, a.gens, offset)
                for offset in range(a.seeds)
                for env in envs
            ]

            output = pool.map(worker, tasks)
            arr = np.asarray(output, dtype=float).reshape(
                a.seeds, len(envs), 9
            ).mean(axis=0)

            checked = arr[:, 4]
            accepted = arr[:, 5]
            rejected = arr[:, 6]

            if audit in (7, 8):
                if not np.allclose(checked, accepted + rejected):
                    raise RuntimeError(
                        f"{name}: final audit counter mismatch"
                    )

            R[name] = {
                "T": arr[:, 0],
                "P": arr[:, 1],
                "D": arr[:, 1] - arr[:, 0],
                "W": arr[:, 2],
                "trim": arr[:, 3],
                "final_checked": checked,
                "final_accepted": accepted,
                "final_rejected": rejected,
                "validation_delta": arr[:, 7],
                "evals": arr[:, 8],
            }

            print(
                f"{name:30s} "
                f"T={arr[:,0].mean():.3f} "
                f"P={arr[:,1].mean():.3f} "
                f"D={(arr[:,1]-arr[:,0]).mean():+.3f} "
                f"W={arr[:,2].mean():.3f} "
                f"trim={arr[:,3].mean():.3f}",
                flush=True,
            )

            if audit in (7, 8):
                total_checked = checked.sum()
                total_accepted = accepted.sum()
                total_rejected = rejected.sum()
                rate = (
                    total_rejected / total_checked
                    if total_checked else 0.0
                )

                print(
                    f"  Final checks: {total_checked:.1f}; "
                    f"accepted: {total_accepted:.1f}; "
                    f"rejected: {total_rejected:.1f}; "
                    f"rejection rate: {rate:.1%}",
                    flush=True,
                )

                if audit == 8:
                    print(
                        "  Mean paired validation delta: "
                        f"{np.nanmean(arr[:,7]):+.5f}",
                        flush=True,
                    )

    def compare(x, y, metric):
        vx = R[x][metric]
        vy = R[y][metric]

        if metric == "D":
            difference = (
                (R[x]["P"] - R[x]["T"])
                - (R[y]["P"] - R[y]["T"])
            )
        else:
            difference = vx - vy

        lo, hi = boot_ci(difference)

        result = (
            "higher" if lo > 0
            else "lower" if hi < 0
            else "no detectable difference"
        )

        print(
            f"{x} vs {y}: {metric}: "
            f"{difference.mean():+.4f}; "
            f"95% CI [{lo:+.4f}, {hi:+.4f}]; "
            f"{result}"
        )

    print("\n=== Paired comparisons ===")

    names = list(arms)

    comparisons = [
        (names[1], names[0]),
        (names[2], names[1]),
        (names[3], names[1]),
        (names[3], names[2]),
        (names[4], names[1]),
        (names[4], names[2]),
        (names[4], names[3]),
        (names[5], names[2]),
        (names[5], names[4]),
    ]

    for x, y in comparisons:
        compare(x, y, "D")
        compare(x, y, "T")

    result_path = os.path.join(a.out, "result.json")

    def json_values(values):
        return [
            None if not np.isfinite(float(x)) else float(x)
            for x in values
        ]

    serializable = {
        arm: {
            key: json_values(value)
            for key, value in metrics.items()
        }
        for arm, metrics in R.items()
    }

    with open(result_path, "w") as fh:
        json.dump(serializable, fh, indent=2, allow_nan=False)

    print(f"\nResults saved to {result_path}")
    print("Pilot completed. No production files were changed.")


if __name__ == "__main__":
    main()
