"""Evaluate an existing real run, reusing QC-BEV's subset-aware evaluators."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    d=p.parse_args().out.resolve()
    if not (d/"COMPLETE.json").is_file():
        raise ValueError("Finish online inference first")
    s=json.loads((d/"settings.json").read_text())
    ae=Path(s["ae"])
    path=d/"data/results.pkl"
    env=os.environ.copy()
    env["PYTHONPATH"]=str(ae)+os.pathsep+env.get("PYTHONPATH","")
    subprocess.run([sys.executable,str(ae/"tools/test_subset.py"),"--frames",str(s["frames"]),
        "--only-metrics","--full-log",str(d/"accuracy.log"),"--summary-file",str(d/"heads.txt"),
        "--work-dir",str(d/"eval"),"projects/configs/stage2_e2e/base_e2e.py",
        "--load-result","--out",str(path),"--eval","bbox","--cfg-options","data.workers_per_gpu=0","data.test.eval_mod=[det,map,motion]"],
        cwd=ae,env=env,check=True)
    import mmcv
    sys.path.insert(0,str(ae))
    metrics=json.loads((d/"heads.json").read_text())
    plan=mmcv.load(str(path))["planning_results_computed"]
    for name in ("L2","obj_box_col"):
        for seconds in (1,2,3):
            metrics[f"{name}_{seconds}s"]=float(plan[name][2*seconds-1])
    (d/"accuracy.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
if __name__=="__main__":
    main()
