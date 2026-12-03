#!/usr/bin/env python3
"""CPU-first reproduction entry point. Never submits a hardware job."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASKS = ("mnist_3v8","fashion_sn_ab")
RUNS = {"marrakesh":("ibm_marrakesh_20260929",range(3)),
        "fez":("hw_ibm_fez",range(3)),
        "kingston":("hw_ibm_kingston_s0",range(1))}
METHODS = ("global_vector","global_margin","local_vector","local_margin")


def checkpoint(root,task,seed):
    return root/"checkpoints"/f"{task}__s{seed}__q4_L2__a1.0000.pt"


def inputs(root):
    for processor,(run,seeds) in RUNS.items():
        folder = root/"hardware"/run
        if not folder.is_dir():
            folder=root/run
        for task in TASKS:
            for seed in seeds:
                yield processor,task,seed,checkpoint(root,task,seed),folder/"stage1_results"/f"{task}__s{seed}.csv"


def check(root):
    needed={p for _,_,_,ck,csv in inputs(root) for p in (ck,csv)}
    missing=sorted(p for p in needed if not p.is_file())
    for p in missing:
        print(f"MISSING {p}")
    print(f"Hardware archive: {len(needed)-len(missing)}/{len(needed)} required files present")
    ok = not missing
    manifest = json.loads((REPO/"artifacts/manifest.json").read_text())
    for item in manifest["hardware"].get("checkpoint_files", []):
        p = root/"checkpoints"/Path(item["path"]).name
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() != item["sha256"]:
            print(f"CHECKSUM MISMATCH {p}")
            ok = False
    return ok


def local(root,output):
    if not check(root):
        return 1
    import pandas as pd
    import torch
    from qtcert import certify_online
    from qtcert.model import build_model
    rows=[]
    models={}
    for processor,task,seed,ck,csv in inputs(root):
        if ck not in models:
            blob=torch.load(ck,map_location="cpu",weights_only=True)
            model=build_model(blob["config"]).double()
            model.load_state_dict(blob["state"])
            models[ck]=model.eval()
        model=models[ck]
        data=pd.read_csv(csv)
        clean=data.loc[data.role=="clean"]
        if len(clean)!=20 or clean.point.nunique()!=20:
            raise ValueError(f"Expected 20 unique clean inputs in {csv}")
        for r in clean.itertuples(index=False):
            x=json.loads(r.x)
            z=[getattr(r,f"z{i}") for i in range(4)]
            row=dict(processor=processor,task=task,seed=seed,point=r.point)
            for method in METHODS:
                c=certify_online(model,x,z,clean_shots=4096,delta=.05,method=method)
                row[method]=c.radius
                row[method+"_capped"]=c.capped
                row["correct"]=int(c.label==r.label)
            rows.append(row)
    df=pd.DataFrame(rows)
    if len(df)!=280:
        raise ValueError("Expected exactly 280 archived clean observations")
    output.mkdir(parents=True,exist_ok=True)
    df.to_csv(output/"table5_per_input.csv",index=False)
    df[ list(METHODS) ]=df[list(METHODS)].mul(df.correct,axis=0)
    summary=df.groupby(["processor","task"])[list(METHODS)].mean()
    summary.to_csv(output/"table5_recomputed.csv")
    expected=json.loads((REPO/"artifacts/manifest.json").read_text())["table5"]
    ok=True
    for item in expected:
        key=(item["processor"],item["task"])
        count=len(df[(df.processor==key[0])&(df.task==key[1])])
        for method in METHODS:
            v=float(summary.loc[key,method])
            match=abs(v-item[method])<=0.00005+1e-12 and count==item["n"]
            ok &= match
            print(f"{key} {method}: {v:.6f} expected {item[method]:.4f} {'PASS' if match else 'FAIL'}")
    return 0 if ok else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",required=True,choices=("smoke","simulation","hardware","artifact-check","local-certificates","numerical-verification","tables","all"))
    p.add_argument("--archive-root",type=Path,default=REPO/"results")
    p.add_argument("--output",type=Path,default=REPO/"results/reproduced")
    a=p.parse_args()
    if a.target=="artifact-check":
        return 0 if check(a.archive_root) else 1
    if a.target in ("local-certificates","numerical-verification","tables"):
        return local(a.archive_root,a.output)
    if a.target in ("smoke","simulation"):
        args=[sys.executable,str(REPO/"scripts/run_suite.py"),"--root",str(a.output/a.target),"--strict"]
        if a.target=="smoke":
            args.append("--smoke")
        return subprocess.call(args,cwd=REPO)
    status=subprocess.call([sys.executable,str(REPO/"scripts/verify_paper_claims.py"),"--results",str(REPO/"results")],cwd=REPO)
    if a.target=="all":
        # All supported archived checks, not an implicit long simulation run.
        return max(status,local(a.archive_root,a.output))
    return status


if __name__=="__main__":
    sys.exit(main())
