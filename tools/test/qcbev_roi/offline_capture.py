"""Load weights, explore candidate costs, capture in the actual inference worker, wait for READY."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
THOR=Path(os.environ.get("THOR","/home/uestc/uniad"))
FIT=THOR/"work_dirs/Thor_QCBEV_Original_Baseline/20261210_212600_nWJV"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=["baseline","trace","union","serial","maxbatch","bucket","strips","auto"],required=True)
    p.add_argument("--catalog",type=Path,nargs="+",default=[])
    p.add_argument("--lock",type=Path)
    p.add_argument("--table",type=Path,help="completed discovery folder with frozen shape_times.csv")
    p.add_argument("--extra-shape",action="append",default=[],metavar="NxHxW",
                   help="also profile this packed input (height/width multiples of 32)")
    p.add_argument("--audit",action="store_true",help="compare real FPN outputs with native union")
    p.add_argument("--final",type=Path,help="final fitted route-aware model")
    p.add_argument("--profile",type=Path,default=FIT/"paper_missing_profile100/thor_paper_cost100.json")
    p.add_argument("--case",choices=["E700","E900","E1100","E1300","E1500"],default="E900")
    p.add_argument("--frames",type=int,default=100)
    p.add_argument("--halo",type=int,default=32)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--graphs",type=int,default=16)
    p.add_argument("--reserve-mib",type=int,default=4096)
    p.add_argument("--pool-mib",type=int,default=2048)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--wait-seconds",type=int,default=7200)
    p.add_argument("--no-graph",action="store_true")
    p.add_argument("--ieee",action="store_true",help="disable TF32 equally for all chosen arms")
    p.add_argument("--encoder",action="store_true")
    p.add_argument("--check",action="store_true",help="diagnostic SCA dual execution; excluded from performance reports")
    p.add_argument("--seed",type=int,default=3260233994)
    p.add_argument("--ae",type=Path,default=Path(os.getenv("AE","/home/uestc/uniad_qcbev_export")))
    p.add_argument("--ckpt",type=Path,default=Path(os.getenv("CKPT",str(THOR/"ckpts/uniad_base_e2e.pth"))))
    a=p.parse_args()
    if a.frames<=5 or min(a.batch,a.repeats,a.wait_seconds)<=0 or min(a.halo,a.graphs,a.reserve_mib,a.pool_mib)<0:
        p.error("invalid frame count, timing or memory setting")
    if a.mode not in ("trace","baseline") and not a.catalog:
        p.error("provide --catalog from completed trace runs")
    if a.check and not a.encoder:
        p.error("--check requires --encoder")
    if a.final and (a.lock or a.mode in ("trace","baseline")):
        p.error("final scheduling requires a live ROI policy without --lock")
    base=THOR/"tools/test/qcbev_original_baseline/run_total_paper100.py"
    cost=FIT/"total_maptrack_f20_d9FU59/B"/a.case/"thor_cost.json"
    opts=vars(a).copy()
    out=opts.pop("out").resolve()
    opts.update(base=base.resolve(strict=True),cost=cost.resolve(strict=True))
    if a.final:
        import hashlib
        if not a.table:
            p.error("--final requires a frozen --table")
        m=json.loads(a.final.read_text())
        if hashlib.sha256((a.table/"shape_times.csv").read_bytes()).hexdigest()!=m["table_sha256"]:
            p.error("final fit used a different routing table")
        for k in ("mode","encoder","halo","batch","no_graph","graphs","ieee"):
            if m["design"][k]!=opts[k]:
                p.error(f"fitted design mismatch: {k}")
        if a.profile.resolve()!=a.final.resolve().with_name("thor_paper_cost100.json"):
            p.error("use --profile from the final fit directory")
    for k in ("profile","ckpt","ae","lock","final","table"):
        if opts[k]:
            opts[k]=opts[k].resolve(strict=True)
    opts["catalog"]=[str(f.resolve(strict=True)) for f in a.catalog]
    if a.mode=="trace" and a.lock:
        p.error("trace records native selections")
    out.mkdir(parents=True,exist_ok=False)
    (out/"settings.json").write_text(json.dumps(opts,default=str,indent=2))
    env=os.environ.copy()
    env["PYTHONPATH"]=os.pathsep.join((str(a.ae.resolve()),str(HERE),str(base.parent),env.get("PYTHONPATH","")))
    cmd=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=1",
         str(HERE/"worker.py"),str(out)]
    with (out/"worker.log").open("w") as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    (out/"launcher.pid").write_text(str(proc.pid))
    print(f"Offline worker {proc.pid}: {out}/worker.log",flush=True)
    while not (out/"READY.json").exists():
        if proc.poll() is not None:
            raise SystemExit((out/"worker.log").read_text(errors="replace")[-5000:])
        time.sleep(1)
    print("READY", (out/"READY.json").read_text(),flush=True)
if __name__=="__main__":
    main()
