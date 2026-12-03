#!/usr/bin/env python3
"""Agent A EVO12: isolated evolutionary learner adapter."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(ROOT, "rsi_physics12.py")
EXPECTED_ENGINE = "ca8e963a45e5d72427d6ec1840b688f22ef3c1c7e37d83f2f494b83a461530d7"
MAX_DEPTH, MAX_NODES, CONST_LIM = 6, 40, 10.0
UN = ("abs", "neg", "sq", "sqrt", "log", "exp", "tanh")
BIN = ("add", "sub", "mul", "div", "min", "max")
FEAT = ("gen", "stag", "fit", "spread", "cx")

PROCS = {
    "wstep": (("w", "scale", "z", "gen", "stag"), -1000., 1000.),
    "sigma_mult": (FEAT, .2, 5.),
    "pnode_mult": (FEAT, .2, 5.),
    "pconn_mult": (FEAT, .2, 5.),
    "pset_mult": (FEAT, .2, 5.),
    "tourn": (FEAT, 1., 5.),
    "refine": (FEAT, 0., 6.),
}
BOUNDS = {
    "sigma0": (.05, 1., float), "p_conn0": (.02, .5, float),
    "p_node0": (.02, .5, float), "p_op0": (.05, .6, float),
    "p_space": (.01, .2, float), "switch_mult": (1, 8, int),
    "weight_p": (.1, .8, float), "jump_p": (0., .3, float),
    "jump_scale": (2., 10., float), "init_scale": (.3, 2., float),
    "meta_p": (0., .6, float), "protect": (0, 150, int),
    "parsimony": (0., .01, float),
}
BASE_PARAMS = dict(
    sigma0=.3, p_conn0=.15, p_node0=.1, p_op0=.2, p_space=.05,
    switch_mult=4, weight_p=.3, jump_p=.1, jump_scale=5.,
    init_scale=1., meta_p=.3, protect=100, parsimony=0.,
    cands=8, pop=6, tourn=2, selection="tournament", extra_ops=[],
)
BASE_PROCS = {
    "wstep": ["mul", ["mul", ["var", "scale"],
                      ["add", ["abs", ["var", "w"]], .5]], ["var", "z"]],
    "sigma_mult": 1., "pnode_mult": 1., "pconn_mult": 1.,
    "pset_mult": 1., "tourn": 2., "refine": 3.,
}
FAMILIES = ("fall", "drop", "gravity", "pendulum", "orbit")
TRAIN_R = dict(g=[(8., 12.)], Gc=[(5., 8.)],
               K=[(.0008, .0025)], eps=[(.2, .4)])
HELD_R = dict(g=[(3., 6.5), (13., 24.)],
              Gc=[(1., 4.), (9., 15.)],
              K=[(.0003, .0006), (.003, .006)],
              eps=[(.05, .15), (.5, .8)])
PARAMS_OF = {
    "fall": ("g",), "drop": ("g", "K"), "gravity": ("Gc",),
    "pendulum": ("g",), "orbit": ("eps",),
}

def load_engine():
    with open(ENGINE, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != EXPECTED_ENGINE:
        raise RuntimeError("Engine checksum mismatch; refusing to run")
    spec = importlib.util.spec_from_file_location("agent_a_engine12", ENGINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, digest

def san(x):
    try:
        x = float(x)
        if not math.isfinite(x):
            return 0.
        return max(-1e6, min(1e6, x))
    except Exception:
        return 0.

def ev(t, env):
    if not isinstance(t, list):
        return float(t)
    op = t[0]
    if op == "var":
        return san(env[t[1]])
    a = ev(t[1], env)
    if op == "if":
        return ev(t[2] if a > 0 else t[3], env)
    if op == "abs": r = abs(a)
    elif op == "neg": r = -a
    elif op == "sq": r = a*a
    elif op == "sqrt": r = math.sqrt(abs(a))
    elif op == "log": r = math.log(abs(a)+1e-6)
    elif op == "exp": r = math.exp(max(-20., min(20., a)))
    elif op == "tanh": r = math.tanh(a)
    else:
        b = ev(t[2], env)
        if op == "add": r = a+b
        elif op == "sub": r = a-b
        elif op == "mul": r = a*b
        elif op == "div": r = a/(b if abs(b)>1e-6 else (1e-6 if b>=0 else -1e-6))
        elif op == "min": r = min(a,b)
        else: r = max(a,b)
    return san(r)

def valid(t, allowed, depth=0, count=None):
    if count is None: count = [0]
    count[0] += 1
    if count[0] > MAX_NODES or depth > MAX_DEPTH: return False
    if isinstance(t, bool): return False
    if isinstance(t, (int,float)): return math.isfinite(t) and abs(t)<=CONST_LIM
    if not isinstance(t,list) or not t or not isinstance(t[0],str): return False
    op=t[0]
    if op=="var": return len(t)==2 and t[1] in allowed
    arity=1 if op in UN else 2 if op in BIN else 3 if op=="if" else -1
    return len(t)==arity+1 and all(valid(x,allowed,depth+1,count) for x in t[1:])

def fn(tree, lo, hi):
    def call(env):
        try: return float(np.clip(ev(tree,env),lo,hi))
        except Exception: return 0.
    return call

def program_hash(p):
    return hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()

def static_check(p):
    if set(p) != {"params","procs"}: return False
    if set(p["params"]) != set(BASE_PARAMS): return False
    if set(p["procs"]) != set(PROCS): return False
    for k,(lo,hi,typ) in BOUNDS.items():
        v=p["params"][k]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not lo<=v<=hi:
            return False
        if typ is int and int(v)!=v: return False
    for name,(vars_,lo,hi) in PROCS.items():
        if not valid(p["procs"][name],vars_): return False
        if not math.isfinite(fn(p["procs"][name],lo,hi)({v:.3 for v in vars_})):
            return False
    return (p["params"]["cands"] == 8 and p["params"]["pop"] == 6 and p["params"]["tourn"] == 2 and p["params"]["selection"] == "tournament" and p["params"]["extra_ops"] == [])

def make_envs(role, seed, n):
    rng=np.random.default_rng(seed)
    ranges=TRAIN_R if role=="train" else HELD_R
    out=[]
    for i in range(n):
        fam=FAMILIES[i%len(FAMILIES)]
        params={}
        for key in PARAMS_OF[fam]:
            choices=ranges[key]
            lo,hi=choices[int(rng.integers(len(choices)))]
            params[key]=float(rng.uniform(lo,hi))
        out.append(dict(id=f"{role}-{seed}-{i}",family=fam,params=params,
                        seed=int(rng.integers(1<<30))))
    return out

def evaluate(engine, prog, envs, seed_offset=0, generations=5):
    P=prog["params"]
    alg={k:P[k] for k in engine.DEFAULT_ALG}
    hooks=engine.Hooks({
        name:fn(prog["procs"][name],lo,hi)
        for name,(vars_,lo,hi) in PROCS.items()
    })
    scores=[]
    for env in envs:
        log=engine.run(
            env["family"],1,1.0,P["cands"],generations,
            env["seed"]+seed_offset,pop=P["pop"],refine=3,
            choose=1,audit=8,spaces=1,protect=P["protect"],
            parsimony=P["parsimony"],alg=alg,params=env["params"],
            hooks=hooks,max_evals=110*generations,quiet=True,
        )
        scores.append(float(log[-1]["T"]))
    return np.asarray(scores,dtype=float)

def mutate(rng, parent):
    child=copy.deepcopy(parent)
    names=list(PROCS)
    name=names[int(rng.integers(len(names)))]
    tree=child["procs"][name]
    # Bounded, grammar-preserving constant mutation.
    paths=[]
    def walk(t,p=()):
        paths.append(p)
        if isinstance(t,list) and t[0]!="var":
            for i in range(1,len(t)): walk(t[i],p+(i,))
    walk(tree)
    leaves=[p for p in paths if isinstance(_get(tree,p),(int,float))]
    if leaves:
        path=leaves[int(rng.integers(len(leaves)))]
        old=_get(tree,path)
        child["procs"][name] = _put(tree,path,float(np.clip(old+rng.normal(0,.25),-CONST_LIM,CONST_LIM)))
    else:
        key=list(BOUNDS)[int(rng.integers(len(BOUNDS)))]
        lo,hi,typ=BOUNDS[key]
        old=child["params"][key]
        value=float(np.clip(old+rng.normal(0,(hi-lo)*.05),lo,hi))
        child["params"][key]=typ(round(value)) if typ is int else value
    return child

def _get(t,path):
    for i in path:t=t[i]
    return t

def _put(t,path,value):
    if not path:return value
    _get(t,path[:-1])[path[-1]]=value
    return t

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--seed",type=int,default=731)
    ap.add_argument("--generations",type=int,default=5)
    args=ap.parse_args()
    engine,digest=load_engine()
    rng=np.random.default_rng(args.seed)
    baseline={"params":copy.deepcopy(BASE_PARAMS),"procs":copy.deepcopy(BASE_PROCS)}
    if not static_check(baseline): raise RuntimeError("Baseline static audit failed")
    n=1 if args.smoke else 5
    train=make_envs("train",1000+args.seed,n)
    validation=make_envs("validation",20000+args.seed,n)
    auditor=make_envs("auditor",30000+args.seed,n)
    base_train=evaluate(engine,baseline,train,generations=args.generations)
    candidate=mutate(rng,baseline)
    if not static_check(candidate): raise RuntimeError("Candidate failed static audit")
    cand_train=evaluate(engine,candidate,train,generations=args.generations)
    # Training is diagnostic only. Validation selects; fresh auditor confirms.
    base_val=evaluate(engine,baseline,validation,generations=args.generations)
    cand_val=evaluate(engine,candidate,validation,generations=args.generations)
    val_gain=float(np.mean(cand_val-base_val))
    confirmed=False
    audit_gain=None
    if val_gain>0:
        base_a=evaluate(engine,baseline,auditor,generations=args.generations)
        cand_a=evaluate(engine,candidate,auditor,generations=args.generations)
        audit_gain=float(np.mean(cand_a-base_a))
        confirmed=audit_gain>0
    report={
        "status":"SMOKE_COMPLETED",
        "engine_sha256":digest,
        "baseline_hash":program_hash(baseline),
        "candidate_hash":program_hash(candidate),
        "training_baseline_mean":float(base_train.mean()),
        "training_candidate_mean":float(cand_train.mean()),
        "validation_gain":val_gain,
        "auditor_gain":audit_gain,
        "independently_confirmed":confirmed,
        "promotion":"NOT_PERMITTED",
        "note":"One candidate smoke test; not evidence of recursive self-improvement.",
    }
    path=os.path.join(ROOT,"smoke_report.json")
    with open(path,"w") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
