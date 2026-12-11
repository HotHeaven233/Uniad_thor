"""Adapt the frozen, installed baseline in memory for this process only."""
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

from experiment import Experiment

if __name__=="__main__":
    folder=Path(sys.argv[1]).resolve()
    cfg=json.loads((folder/"settings.json").read_text())
    for k in ("base","ae","cost","profile","ckpt","lock","final","table"):
        cfg[k]=Path(cfg[k]) if cfg.get(k) else None
    cfg["catalog"]=[Path(x) for x in cfg["catalog"]]
    opt=Namespace(**cfg,out=folder)
    opt.basecost=json.loads(opt.cost.read_text())["scheduler_kwargs"]
    opt.knee=opt.basecost["resnet_flat_area"]
    exp=Experiment(opt)
    sys.path[:0]=[str(opt.base.parent),str(opt.ae)]
    os.chdir(opt.ae)
    os.environ["THOR_PAPER_PROFILE"]=str(opt.profile)
    src=opt.base.read_text()
    from entry_adapter import patch_entry
    src=patch_entry(src)
    sys.argv=[str(opt.base),"--repo",str(opt.ae),"--cost",str(opt.cost),"--ckpt",str(opt.ckpt),
              "--seed",str(opt.seed),"--case",opt.case,"--frames",str(opt.frames),
              "--out",str(folder/"data")]
    try:
        try:
            exec(compile(src,str(opt.base),"exec"),dict(__name__="__main__",__file__=str(opt.base),experiment=exp))
        except SystemExit as status:
            if status.code not in (None,0):
                raise
        exp.finish()
    except BaseException:
        import traceback
        (folder/"FAILED.txt").write_text(traceback.format_exc())
        raise
