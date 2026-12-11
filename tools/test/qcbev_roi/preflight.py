"""Check the installed Thor runner and the real AE source before loading a checkpoint."""
import ast
import hashlib
import os
import shutil
import textwrap
from pathlib import Path
from entry_adapter import patch_entry


def main():
    thor=Path(os.getenv("THOR","/home/uestc/uniad"))
    ae=Path(os.getenv("AE","/home/uestc/uniad_qcbev_export"))
    p=thor/"tools/test/qcbev_original_baseline/run_total_paper100.py"
    patch_entry(p.read_text())
    from encoder import outer,inner
    import torch
    if not torch.cuda.is_available() or not shutil.which("nvcc"):
        raise SystemExit("CUDA device and nvcc are required on Thor (check CUDA_HOME/PATH)")
    path=ae/"projects/mmdet3d_plugin/uniad/modules/spatial_cross_attention.py"
    src=path.read_text()
    for clsname,edit in [("SpatialCrossAttention",outer),("MSDeformableAttention3D",inner)]:
        cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name==clsname)
        f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
        code=textwrap.dedent("".join(src.splitlines(True)[f.lineno-1:f.end_lineno]))
        compile(edit(code),str(path),"exec")
    for f in (p,path,ae/"projects/configs/stage2_e2e/base_e2e.py"):
        print(hashlib.sha256(f.read_bytes()).hexdigest(),f)
    print("READY for smoke test",torch.cuda.get_device_name(),torch.__version__,torch.version.cuda)
if __name__=="__main__":
    main()
