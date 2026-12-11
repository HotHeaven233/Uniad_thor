import hashlib
import os
import re
from pathlib import Path
from urllib.request import urlopen

import mmcv
from torch.utils.cpp_extension import load_inline

DECL = "torch::Tensor run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,bool);"

WRAP = r"""
using T = torch::Tensor;
T run(T v,T sh,T st,T loc,T wt,T cnt,bool skip) {
  c10::cuda::CUDAGuard guard(v.device());
  for (auto x : {v,sh,st,loc,wt,cnt})
    TORCH_CHECK(x.is_cuda() && x.device()==v.device() && x.is_contiguous());
  TORCH_CHECK(v.dim()==4 && loc.dim()==6 && wt.sizes()==loc.sizes().slice(0,5));
  int b=v.size(0),s=v.size(1),h=v.size(2),d=v.size(3);
  int q=loc.size(1),l=loc.size(3),p=loc.size(4);
  TORCH_CHECK(loc.size(0)==b && loc.size(2)==h && loc.size(5)==2);
  TORCH_CHECK(sh.dim()==2 && sh.size(0)==l && sh.size(1)==2 && st.numel()==l);
  TORCH_CHECK(!skip || cnt.numel()==b);
  TORCH_CHECK(b>0 && q>0 && loc.numel()<INT_MAX && v.numel()<INT_MAX &&
              int64_t(b)*q*h*d<INT_MAX);

  auto out=torch::zeros({b,q,h*d},v.options());
  int n=b*q*h*d,t=THREADS_PER_BLOCK,g=GET_BLOCKS(n,t);
  auto stream=c10::cuda::getCurrentCUDAStream().stream();
  #define ARGS n,v.data_ptr<float>(),sh.data_ptr<int64_t>(),st.data_ptr<int64_t>(), \
    loc.data_ptr<float>(),wt.data_ptr<float>(),b,s,h,d,l,q,p,out.data_ptr<float>()
  if(skip) skipped<float><<<g,t,0,stream>>>(ARGS,cnt.data_ptr<int64_t>());
  else baseline<float><<<g,t,0,stream>>>(ARGS);
  #undef ARGS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
"""

def sources(out):
    names = ("ms_deform_attn_cuda_kernel.cuh", "common_cuda_helper.hpp")
    roots = [Path(os.environ["MMCV_SRC"])] if os.getenv("MMCV_SRC") else []
    roots += [Path(mmcv.__file__).resolve().parent, Path.cwd()/"third_party/mmcv"]
    roots += sorted(Path.home().glob("mmcv*"))

    for root in roots:
        for sub in ("mmcv/ops/csrc/common/cuda", "ops/csrc/common/cuda", ""):
            folder = root/sub
            if all((folder/f).is_file() for f in names):
                for f in names:
                    (out/f).write_bytes((folder/f).read_bytes())
                print("MMCV source:", folder, flush=True)
                return

    tag = "v" + mmcv.__version__.split("+")[0]
    base = f"https://raw.githubusercontent.com/open-mmlab/mmcv/{tag}/mmcv/ops/csrc/common/cuda/"
    print("Using upstream source:", base, flush=True)
    try:
        for f in names:
            with urlopen(base+f, timeout=20) as response:
                (out/f).write_bytes(response.read())
    except OSError as err:
        raise RuntimeError(
            "Set MMCV_SRC to your local mmcv source tree or its common/cuda directory"
        ) from err


def make_source(folder):
    text = (folder/"ms_deform_attn_cuda_kernel.cuh").read_text()

    def extract(name):
        pos = text.index(name+"(")
        begin = text.rindex("template", 0, pos)
        end = text.index("\n}", pos)+2
        return text[begin:end]

    name = "ms_deformable_im2col_gpu_kernel"
    base = extract(name)
    skip = base.replace(name, "skipped", 1)
    skip, replacements = re.subn(
        r"scalar_t\s*\*\s*data_col\s*\)",
        "scalar_t *data_col, const int64_t *counts)", skip
    )
    anchor = "CUDA_1D_KERNEL_LOOP(index, n) {"
    if replacements != 1 or skip.count(anchor) != 1:
        raise ValueError("Unexpected MMCV forward source layout")
    skip = skip.replace(anchor, anchor + """
    int row_id = index / (channels * num_heads);
    if (row_id % num_query >= counts[row_id / num_query]) continue;
""")
    return (
        '#include <torch/extension.h>\n#include <climits>\n'
        '#include <c10/cuda/CUDAGuard.h>\n#include <c10/cuda/CUDAStream.h>\n'
        '#include <c10/cuda/CUDAException.h>\n#include "common_cuda_helper.hpp"\n'
        + extract("ms_deform_attn_im2col_bilinear") + "\n"
        + base.replace(name, "baseline", 1) + "\n" + skip + "\n" + WRAP
    )


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    sources(folder)
    cu = make_source(folder)
    helper = (folder/"common_cuda_helper.hpp").read_bytes()
    sha = hashlib.sha256(cu.encode()+helper).hexdigest()[:12]
    print(f"Building tail kernel {sha}, MMCV {mmcv.__version__}", flush=True)
    return load_inline(
        name="thor_tail_"+sha, cpp_sources=DECL, cuda_sources=cu,
        functions=["run"], extra_include_paths=[str(folder.resolve())],
        extra_cuda_cflags=["-O3"],
    )
