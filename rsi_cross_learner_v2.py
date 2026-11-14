#!/usr/bin/env python3
"""
Cross-learner generalisation test for Agent A's self-modified improver.

Compares the seed improver against the frozen evolved improver across:
  * seed learner
  * champion learner
  * archived intermediate learners
  * independently generated, previously unseen learner initialisations

No learning/adaptation occurs during this test. Knowledge, improver programs and learner
panel are frozen before evaluation. Each improver gets matched environment batches and
matched proposal RNG seeds. Results are checkpointed after every learner/batch pair.
"""
import argparse, copy, hashlib, json, os, time, traceback
import numpy as np
import rsi_evolve as re
from rsi_loop import make_envs, TRAIN_BASE, VAL_BASE, AUD_BASE, FAMILIES

def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]

def load_state(path):
    sf=os.path.join(path,"state.json")
    if not os.path.isfile(sf):
        raise SystemExit(f"Missing state file: {sf}")
    with open(sf) as f: S=json.load(f)
    # Confirm the source files used to create the state are unchanged.
    if re.source_hash()!=S["src"]:
        raise SystemExit("Source hash mismatch: rsi_evolve.py/rsi_loop.py/rsi_physics.py differ from saved state.")
    if S["imp"] not in S["imps"] or S["champ"] not in S["nodes"]:
        raise SystemExit("Saved state has missing current improver/champion.")
    return S

def make_panel(S, seed, n_archive=4, n_unseen=4):
    panel=[]
    def add(name, prog, kind):
        h=re.phash(prog)
        if all(x["hash"]!=h for x in panel):
            ok,why=re.static_check("L",prog)
            if not ok: raise RuntimeError(f"Invalid panel learner {name}: {why}")
            panel.append({"name":name,"kind":kind,"hash":h,"program":copy.deepcopy(prog)})
    add("seed_learner", re.SEED_LEARNER, "reference")
    add("champion", S["nodes"][S["champ"]]["prog"], "evolved")
    archived=[]
    for hid,node in S["nodes"].items():
        if hid not in (S["champ"], re.phash(re.SEED_LEARNER)):
            archived.append((node.get("gen",0),hid,node["prog"]))
    archived.sort()
    if archived:
        picks=np.linspace(0,len(archived)-1,min(n_archive,len(archived))).round().astype(int)
        for j,ix in enumerate(sorted(set(picks))):
            gen,hid,prog=archived[ix]
            add(f"archive_g{gen}_{hid[:6]}",prog,"archive")
    # Unseen starting points: deterministic, small safe perturbations of the seed learner.
    # These are never used to train or select either improver.
    for j in range(n_unseen):
        rng=np.random.default_rng([seed, 88000, j])
        base=copy.deepcopy(re.SEED_LEARNER)
        for _ in range(1 + j%3):
            if rng.random()<0.35:
                base["params"],_=re.edit_params(rng,base["params"],0.25)
            else:
                proc=str(rng.choice(list(re.LEARNER_PROCS)))
                vars_,_,_=re.LEARNER_PROCS[proc]
                et=str(rng.choice(re.ETYPES))
                new=re.edit_tree(rng,base["procs"][proc],vars_,et,0.25)
                if new is not None: base["procs"][proc]=new
        ok,_=re.static_check("L",base)
        if ok: add(f"unseen_init_{j+1}",base,"unseen_initialisation")
    return panel

def metrics_for(improver, learner, envs, base_res, know, seed, rep, li, bi, q_m, R):
    I=re.compile_improver(improver)
    dg={"weak":float(1-re.Ts(base_res).mean()),
        "slow":float(np.mean([x["curve"][-1]-x["curve"][-3] for x in base_res]))}
    rng=np.random.default_rng([seed,rep,li,bi,515])
    raw=re.propose_programs("L",learner,I,know,dg,rng,q_m)
    valid=[]; invalid=0
    for p in raw:
        ok,_=re.static_check("L",p["program"])
        if not ok:
            invalid+=1; continue
        valid.append(p)
    gains=[]
    family_values={}
    for p in valid:
        rr=R.eval(p["program"],envs)
        delta=re.Ts(rr)-re.Ts(base_res)
        gains.append(float(delta.mean()))
        for fam in sorted(set(e["family"] for e in envs)):
            ix=[j for j,e in enumerate(envs) if e["family"]==fam]
            family_values.setdefault(fam,[]).extend(float(delta[j]) for j in ix)
    arr=np.asarray(gains,dtype=float)
    if len(arr):
        top=np.sort(arr)[::-1][:max(1,(len(arr)+1)//2)]
        return {"n_proposed":len(raw),"n_valid":len(valid),"n_invalid":invalid,
                "valid_fraction":len(valid)/max(1,len(raw)),
                "mean_gain":float(arr.mean()),"median_gain":float(np.median(arr)),
                "positive_rate":float(np.mean(arr>0)),
                "top_half_mean":float(top.mean()),
                "best_gain":float(arr.max()),
                "family_mean_gain":{f:float(np.mean(v)) for f,v in family_values.items()}}
    return {"n_proposed":len(raw),"n_valid":0,"n_invalid":invalid,
            "valid_fraction":0.0,"mean_gain":None,"median_gain":None,
            "positive_rate":0.0,"top_half_mean":None,"best_gain":None}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--state",default="rsi_evo")
    ap.add_argument("--out",default="cross_learner_test")
    ap.add_argument("--hours",type=float,default=8.0)
    ap.add_argument("--max-reps",type=int,default=0,help="0 means stop by hours")
    ap.add_argument("--seed",type=int,default=481516)
    ap.add_argument("--procs",type=int,default=4)
    ap.add_argument("--gens",type=int,default=80)
    ap.add_argument("--n-env",type=int,default=8)
    ap.add_argument("--q-m",type=int,default=8)
    ap.add_argument("--archive-learners",type=int,default=4)
    ap.add_argument("--unseen-learners",type=int,default=4)
    ap.add_argument("--fresh",action="store_true")
    a=ap.parse_args()
    os.makedirs(a.out,exist_ok=True)
    state=load_state(a.state)
    state_hash=sha(state)
    panel=make_panel(state,a.seed,a.archive_learners,a.unseen_learners)
    old=copy.deepcopy(re.SEED_IMPROVER)
    new=copy.deepcopy(state["imps"][state["imp"]]["prog"])
    improvers={"seed_original":old,"self_modified":new}
    # Freeze knowledge from the completed development run; neither improver can update it.
    know=re.Knowledge(); know.t=copy.deepcopy(state["know"])
    panel_meta=[{k:v for k,v in x.items() if k!="program"} for x in panel]
    manifest={"state_hash":state_hash,"source_hash":re.source_hash(),"state_gen":state["gen"],
      "state_metagen":state["metagen"],"seed_improver_hash":re.phash(old),
      "self_modified_improver_hash":re.phash(new),"learner_panel":panel_meta,
      "settings":vars(a),"frozen_knowledge_hash":sha(state["know"])}
    mpth=os.path.join(a.out,"manifest.json")
    if os.path.exists(mpth) and not a.fresh:
        oldm=json.load(open(mpth))
        if oldm.get("state_hash")!=state_hash or oldm.get("source_hash")!=manifest["source_hash"]:
            raise SystemExit("Existing output belongs to a different source/state. Choose a new --out or --fresh.")
        # Preserve exact panel and seed for a deterministic resume.
        if oldm.get("learner_panel")!=panel_meta:
            raise SystemExit("Learner panel mismatch; use the original settings or a new --out.")
    else:
        if a.fresh:
            for fn in ("results.jsonl","summary.json","manifest.json"):
                fp=os.path.join(a.out,fn)
                if os.path.exists(fp): os.remove(fp)
        json.dump(manifest,open(mpth,"w"),indent=2)
    result_path=os.path.join(a.out,"results.jsonl")
    completed=set()
    if os.path.exists(result_path):
        for line in open(result_path):
            try:
                d=json.loads(line); completed.add((d["rep"],d["learner_hash"],d["batch"]))
            except Exception: pass
    cache=os.path.join(a.out,"evalcache.jsonl")
    R=re.Runner(a.procs,a.gens,cache)
    start=time.time(); rep=0; total=0
    try:
        while True:
            if a.max_reps and rep>=a.max_reps: break
            if a.hours>0 and time.time()-start>=a.hours*3600: break
            rep+=1
            # Distinct, matched environment batches for each replicate.
            for li,L in enumerate(panel):
                for bi in range(3):
                    key=(rep,L["hash"],bi)
                    if key in completed: continue
                    base_seed=VAL_BASE+900000+ a.seed*17 + rep*1009 + bi*101
                    envs=make_envs("val",base_seed,a.n_env)
                    base_res=R.eval(L["program"],envs)
                    row={"rep":rep,"learner":L["name"],"learner_kind":L["kind"],
                         "learner_hash":L["hash"],"batch":bi,"env_ids":[e["id"] for e in envs],
                         "baseline_T":float(re.Ts(base_res).mean()),"results":{}}
                    for name,imp in improvers.items():
                        row["results"][name]=metrics_for(imp,L["program"],envs,base_res,know,
                            a.seed,rep,li,bi,a.q_m,R)
                    with open(result_path,"a") as f:
                        f.write(json.dumps(row)+"\n"); f.flush(); os.fsync(f.fileno())
                    completed.add(key); total+=1
                    elapsed=(time.time()-start)/3600
                    print(f"rep {rep} | {L['name']} | batch {bi+1}/3 | "
                          f"original={row['results']['seed_original']['mean_gain']} | "
                          f"modified={row['results']['self_modified']['mean_gain']} | "
                          f"{elapsed:.2f}h",flush=True)
                    if a.hours>0 and time.time()-start>=a.hours*3600: break
                if a.hours>0 and time.time()-start>=a.hours*3600: break
            if a.hours>0 and time.time()-start>=a.hours*3600: break
            if not a.max_reps and a.hours<=0: break
        # Aggregate within each learner first. Learner identities, not repeated
        # environment batches, are the independent units for cross-learner claims.
        rows=[]
        if os.path.exists(result_path):
            rows=[json.loads(x) for x in open(result_path) if x.strip()]
        summary={}
        metric_names=("mean_gain","median_gain","positive_rate","top_half_mean","valid_fraction")
        for kind in sorted(set(x["learner_kind"] for x in rows)):
            subset=[x for x in rows if x["learner_kind"]==kind]
            by_learner={}
            for row in subset:
                vals=[]
                for metric in metric_names:
                    o=row["results"]["seed_original"][metric]
                    n=row["results"]["self_modified"][metric]
                    if o is not None and n is not None:
                        vals.append((metric,float(o),float(n)))
                by_learner.setdefault(row["learner_hash"],[]).append(vals)
            for metric in metric_names:
                learner_pairs=[]
                for learner_hash, batches in by_learner.items():
                    pairs=[(v[1],v[2]) for batch in batches for v in batch if v[0]==metric]
                    if pairs:
                        learner_pairs.append((learner_hash,float(np.mean([x[0] for x in pairs])),
                                              float(np.mean([x[1] for x in pairs]))))
                if learner_pairs:
                    o=np.asarray([z[1] for z in learner_pairs],dtype=float)
                    n=np.asarray([z[2] for z in learner_pairs],dtype=float)
                    d=n-o
                    entry={"original_mean":float(o.mean()),"modified_mean":float(n.mean()),
                           "paired_difference_mean":float(d.mean()),"n_learners":int(len(d)),
                           "n_batches":int(sum(len(v) for v in by_learner.values()))}
                    if len(d)>=2:
                        boot=np.asarray([np.mean(np.random.default_rng(i).choice(d,len(d),replace=True))
                                         for i in range(4000)])
                        entry["learner_cluster_bootstrap_95ci"]=[float(x) for x in np.percentile(boot,[2.5,97.5])]
                    else:
                        entry["learner_cluster_bootstrap_95ci"]=None
                        entry["ci_note"]="Only one learner identity in this category; no cross-learner CI is estimable."
                    summary[f"{kind}.{metric}"]=entry
        # Family-level aggregate proposal gains, useful for detecting a physics-family trade-off.
        for fam in FAMILIES:
            for name in improvers:
                vals=[]
                for row in rows:
                    v=row["results"][name].get("family_mean_gain",{})
                    if fam in v: vals.append(v[fam])
                if vals:
                    summary[f"family.{fam}.{name}.mean_gain"]={"mean":float(np.mean(vals)),"n_batches":len(vals)}
        report={"manifest":manifest,"completed_learner_batches":len(rows),
          "unique_replicates":len(set(x["rep"] for x in rows)),"elapsed_hours":(time.time()-start)/3600,
          "runner_evaluations":R.runs,"summary":summary}
        json.dump(report,open(os.path.join(a.out,"summary.json"),"w"),indent=2)
        print("\nCROSS-LEARNER TEST SUMMARY")
        print(json.dumps(report,indent=2))
    finally:
        if R.pool: R.pool.close(); R.pool.join()
        R.f.close()

if __name__=="__main__": main()
