import hashlib
import os
from pathlib import Path


def build(folder):
    from torch.utils.cpp_extension import load_inline
    import tail_kernel

    folder.mkdir(parents=True, exist_ok=True)
    header = "ms_deform_attn_cuda_kernel.cuh"
    helper = "common_cuda_helper.hpp"
    if not all((folder/f).is_file() for f in (header, helper)):
        for path in sorted(Path("work_dirs").rglob(header)):
            if (path.parent/helper).is_file() and path.parent.resolve() != folder.resolve():
                os.environ.setdefault("MMCV_SRC", str(path.parent.resolve()))
                break
        tail_kernel.sources(folder)

    source = (folder/header).read_text()

    def extract(name):
        pos = source.index(name+"(")
        return source[source.rindex("template", 0, pos):source.index("\n}", pos)+2]

    kernel = extract("ms_deformable_im2col_gpu_kernel")
    changes = [
        ("ms_deformable_im2col_gpu_kernel(", "four_sample("),
        ("scalar_t *data_col)",
         "scalar_t *data_col, const scalar_t *refs, const int z)"),
        ("const scalar_t loc_w = data_sampling_loc[data_loc_w_ptr];",
         "const int ri = ((sampling_index / num_heads)*z + p_col%z)*2;\n"
         "        const scalar_t loc_w = __fadd_rn(refs[ri], "
         "__fdiv_rn(data_sampling_loc[data_loc_w_ptr], float(spatial_w)));"),
        ("const scalar_t loc_h = data_sampling_loc[data_loc_w_ptr + 1];",
         "const scalar_t loc_h = __fadd_rn(refs[ri+1], "
         "__fdiv_rn(data_sampling_loc[data_loc_w_ptr+1], float(spatial_h)));"),
    ]
    for old, new in changes:
        if kernel.count(old) != 1:
            raise RuntimeError(f"Unrecognized MMCV CUDA source at {old}")
        kernel = kernel.replace(old, new)

    decl = ("torch::Tensor run(torch::Tensor,torch::Tensor,torch::Tensor,"
            "torch::Tensor,torch::Tensor,torch::Tensor,int64_t);")
    src = r'''
#include <torch/extension.h>
#include <climits>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "common_cuda_helper.hpp"
''' + extract("ms_deform_attn_im2col_bilinear") + "\n" + kernel + r'''
using T = torch::Tensor;

T run(T v,T sh,T st,T ref,T off,T wt,int64_t step) {
  c10::cuda::CUDAGuard guard(v.device());
  for (const auto& x : {v,sh,st,ref,off,wt})
    TORCH_CHECK(x.is_cuda() && x.device()==v.device() && x.is_contiguous());
  for (const auto& x : {v,ref,off,wt})
    TORCH_CHECK(x.scalar_type()==at::kFloat);
  TORCH_CHECK(sh.scalar_type()==at::kLong && st.scalar_type()==at::kLong);
  TORCH_CHECK(v.dim()==4 && ref.dim()==4 && wt.dim()==5 && off.dim()==6);

  int b=v.size(0), s=v.size(1), h=v.size(2), d=v.size(3);
  int q=wt.size(1), l=wt.size(3), p=wt.size(4), z=ref.size(2);
  TORCH_CHECK(step>=b && wt.size(0)==b && wt.size(2)==h && ref.size(0)==b &&
    ref.size(1)==q && z>0 && p%z==0 && ref.size(3)==2 && off.size(5)==2 &&
    off.sizes().slice(0,5)==wt.sizes() && sh.dim()==2 && sh.size(0)==l &&
    sh.size(1)==2 && st.dim()==1 && st.size(0)==l);

  auto out=torch::zeros({b,q,h*d},v.options());
  TORCH_CHECK(out.numel()<INT_MAX && off.numel()<INT_MAX &&
              ref.numel()<INT_MAX && v.numel()<INT_MAX);
  int n=out.numel(), threads=THREADS_PER_BLOCK;
  if(n) four_sample<float><<<GET_BLOCKS(n,threads),threads,0,
      c10::cuda::getCurrentCUDAStream().stream()>>>(
    n,v.data_ptr<float>(),sh.data_ptr<int64_t>(),st.data_ptr<int64_t>(),
    off.data_ptr<float>(),wt.data_ptr<float>(),b,s,h,d,l,q,p,
    out.data_ptr<float>(),ref.data_ptr<float>(),z);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
'''
    key = hashlib.sha256(src.encode()+(folder/helper).read_bytes()).hexdigest()[:12]
    return load_inline(name="thor_sca_four_"+key, cpp_sources=decl, cuda_sources=src,
                       functions=["run"], extra_include_paths=[str(folder.resolve())],
                       extra_cuda_cflags=["-O3"]).run
