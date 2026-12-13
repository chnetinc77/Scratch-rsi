"""
adopt_gate.py - capability registry with a hash-chained, append-only audit trail and a HUMAN approval step (pure stdlib + numpy; no network).

Nothing enters the capability library unless the chain contains, for that candidate, in order:  PROPOSAL -> EVIDENCE (independent evaluator) -> APPROVAL (a person).
The program cannot approve anything: `approve` must be run by a human and records who and why. `export` writes only approved, un-revoked candidates, in the
format `ind_eval.py --mode featsel --features-from` reads. `verify` recomputes the whole chain and reports the first tampered entry.
  python3 adopt_gate.py propose  --results ../discovery/level2_out/results.jsonl            (one PROPOSAL per world: best program by held-out error)
  python3 adopt_gate.py attach   --candidate <hash> --runs ../ind_eval/ind_feat --cand lsq_feat --ref lsq_engine
  python3 adopt_gate.py approve  --candidate <hash> --by "Christian" --note "reviewed evidence"
  python3 adopt_gate.py export   --out capability_library.jsonl
  python3 adopt_gate.py status | verify | revoke --candidate <hash> --by ... --note ...
"""
import argparse, hashlib, json, os, sys, time
import numpy as np

CHAIN = "gate/chain.jsonl"


def canon(o): return json.dumps(o, sort_keys=True, separators=(",", ":"))
def sha(s): return hashlib.sha256(s.encode()).hexdigest()


def load(path=CHAIN):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def append(entry, path=CHAIN):
    ch = load(path)
    entry = dict(entry, index=len(ch), time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), prev=ch[-1]["hash"] if ch else "GENESIS")
    entry["hash"] = sha(canon({k: v for k, v in entry.items() if k != "hash"}))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f: f.write(json.dumps(entry) + "\n")
    return entry


def verify(path=CHAIN, quiet=False):
    prev = "GENESIS"
    for i, e in enumerate(load(path)):
        body = {k: v for k, v in e.items() if k != "hash"}
        if e["index"] != i or e["prev"] != prev or sha(canon(body)) != e["hash"]:
            if not quiet: print(f"CHAIN BROKEN at entry {i}: record was altered, removed or reordered")
            return False
        prev = e["hash"]
    if not quiet: print(f"chain intact: {len(load(path))} entries")
    return True


def state(ch):
    S = {}
    for e in ch:
        c = e.get("candidate")
        if e["type"] == "PROPOSAL": S[c] = dict(world=e["world"], kind=e["kind"], program=e["program"], prog=e["prog"], agent=e["agent_evidence"], evidence=None, approved=None, revoked=None)
        elif c in S and e["type"] == "EVIDENCE": S[c]["evidence"] = e["evidence"]
        elif c in S and e["type"] == "APPROVAL": S[c]["approved"], S[c]["revoked"] = e, None
        elif c in S and e["type"] == "REVOCATION": S[c]["revoked"], S[c]["approved"] = e, None
    return S


def resolve(a):
    """--candidate <hash prefix> or --world <name> (the most recent proposal for that world)"""
    S = state(load())
    if getattr(a, "candidate", None):
        m = [h for h in S if h.startswith(a.candidate)]
    else:
        m = [h for h, s in S.items() if s["world"] == a.world][-1:]
    if len(m) != 1: sys.exit("could not resolve exactly one candidate (use --candidate <hash prefix> or --world <name>)")
    a.candidate = m[0]


def cmd_propose(a):
    best = {}
    for l in open(a.results):
        r = json.loads(l)
        if r["world"] not in best or r["error"] < best[r["world"]]["error"]: best[r["world"]] = r
    have = state(load())
    for w, r in sorted(best.items()):
        h = sha(canon({"kind": "feature_program", "world": w, "prog": r["prog"]}))
        if h in have: print(f"already proposed: {w} {h[:12]}"); continue
        e = append(dict(type="PROPOSAL", candidate=h, kind="feature_program", world=w, prog=r["prog"], program=r["program"],
                        agent_evidence=dict(heldout_error=r["error"], raw_inputs_error=r["raw_error"], source=os.path.abspath(a.results), note="from the agent's own search on fresh environments; NOT independent verification")))
        print(f"PROPOSED {w}: {h[:12]}  held-out error {r['error']:.4f} vs raw {r['raw_error']:.4f}")


def cmd_attach(a):
    resolve(a)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ind_eval"))
    import ind_eval as I
    runs = os.path.join(a.runs, "runs.jsonl")
    rows = [r for r in (json.loads(l) for l in open(runs)) if r.get("gens", a.gens) == a.gens]
    e1, d1 = I.gains(rows, cand=a.cand); e2, d2 = I.gains(rows, cand=a.ref)
    common = sorted(set(e1) & set(e2))
    fam = {r["env"]: r["family"] for r in rows}
    S = state(load())
    if a.candidate not in S: sys.exit("unknown candidate")
    world = S[a.candidate]["world"]
    diff_all = np.array([d1[e1.index(e)] - d2[e2.index(e)] for e in common])
    mine = [e for e in common if fam[e] == world]
    if len(mine) < 5: sys.exit(f"refused: only {len(mine)} environments of world '{world}' in the evidence (need >= 5)")
    diff = np.array([d1[e1.index(e)] - d2[e2.index(e)] for e in mine])  # THIS candidate is judged on ITS OWN world only
    lo, hi = I.boot_ci(diff)
    lo_all, hi_all = I.boot_ci(diff_all)
    per = {f: float(np.mean([x for e, x in zip(common, diff_all) if fam[e] == f])) for f in sorted({fam[e] for e in common})}
    ev = dict(contrast=f"{a.cand} minus {a.ref}", world=world, environments=len(mine), mean_gain=float(diff.mean()), ci95=[float(lo), float(hi)],
              overall=dict(environments=len(common), mean_gain=float(diff_all.mean()), ci95=[float(lo_all), float(hi_all)]), per_world_all=per, gens=a.gens,
              runs_file_sha256=hashlib.sha256(open(runs, "rb").read()).hexdigest(),
              rule="confirmed iff the CI lower bound > 0 on the candidate's OWN world (fixed before the run)", meets_rule=bool(lo > 0))
    append(dict(type="EVIDENCE", candidate=a.candidate, evidence=ev))
    print("EVIDENCE attached:", json.dumps(ev, indent=1))


def human_name_ok(by):
    return len(by.strip()) >= 2 and not any(ch in by for ch in "<>{}[]") and by.strip().lower() not in ("name", "your name", "me", "test", "x")


def cmd_approve(a):
    resolve(a)
    if not human_name_ok(a.by): sys.exit(f"refused: --by {a.by!r} looks like a placeholder. Approval must name the person who made the decision.")
    if len(a.note.strip()) < 8 or "<" in a.note: sys.exit("refused: --note must state the reason for approval in words (at least a short sentence).")
    S = state(load()); s = S.get(a.candidate)
    if not s: sys.exit("unknown candidate")
    if not s["evidence"]: sys.exit("refused: no independent EVIDENCE on the chain for this candidate")
    if not s["evidence"]["meets_rule"]: sys.exit("refused: the attached evidence does not meet the pre-registered rule")
    append(dict(type="APPROVAL", candidate=a.candidate, by=a.by, note=a.note, scope="experimental capability library only - NOT production Agent A"))
    print("APPROVED (experimental library only; production promotion is a separate human decision)")


def cmd_revoke(a):
    resolve(a)
    if not human_name_ok(a.by): sys.exit(f"refused: --by {a.by!r} looks like a placeholder.")
    append(dict(type="REVOCATION", candidate=a.candidate, by=a.by, note=a.note)); print("REVOKED")


def cmd_export(a):
    S = state(load()); n = 0
    with open(a.out, "w") as f:
        for h, s in S.items():
            if s["approved"] and not s["revoked"] and s["evidence"] and s["evidence"]["meets_rule"]:
                f.write(json.dumps(dict(world=s["world"], error=s["agent"]["heldout_error"], raw_error=s["agent"]["raw_inputs_error"], prog=s["prog"], program=s["program"], candidate=h)) + "\n"); n += 1
    print(f"exported {n} approved candidate(s) to {a.out}")


def cmd_status(a):
    for h, s in state(load()).items():
        st = "REVOKED" if s["revoked"] else ("APPROVED" if s["approved"] else ("EVIDENCE ok, awaiting human" if s["evidence"] and s["evidence"]["meets_rule"] else ("evidence does NOT meet rule" if s["evidence"] else "proposed, no independent evidence")))
        print(f"{h[:12]} {s['world']:9s} {st}" + (f" | gain {s['evidence']['mean_gain']:+.3f} CI {s['evidence']['ci95']}" if s["evidence"] else ""))
    verify()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose"); p.add_argument("--results", required=True)
    p = sub.add_parser("attach"); p.add_argument("--candidate"); p.add_argument("--world"); p.add_argument("--runs", required=True); p.add_argument("--cand", required=True); p.add_argument("--ref", required=True); p.add_argument("--gens", type=int, default=150)
    p = sub.add_parser("approve"); p.add_argument("--candidate"); p.add_argument("--world"); p.add_argument("--by", required=True); p.add_argument("--note", default="")
    p = sub.add_parser("revoke"); p.add_argument("--candidate"); p.add_argument("--world"); p.add_argument("--by", required=True); p.add_argument("--note", default="")
    p = sub.add_parser("export"); p.add_argument("--out", default="capability_library.jsonl")
    sub.add_parser("status"); sub.add_parser("verify")
    a = ap.parse_args()
    if a.cmd != "verify" and not verify(quiet=True): sys.exit("refusing to act: chain integrity check failed (run: verify)")
    {"propose": cmd_propose, "attach": cmd_attach, "approve": cmd_approve, "revoke": cmd_revoke, "export": cmd_export, "status": cmd_status, "verify": lambda a: verify()}[a.cmd](a)
