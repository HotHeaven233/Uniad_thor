#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

__global__ void make_coords(const float* ref, const float* off, const int64_t* hw,
                            float* out, unsigned n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  // off layout: [camera, padded_row, head, level, point, xy]
  // ref layout: [camera, padded_row, height_anchor, xy]
  unsigned xy = i % 2;
  unsigned point = i / 2;
  unsigned anchor = (point % THOR_D2_NP) % THOR_D2_NZ;
  unsigned level = (point / THOR_D2_NP) % THOR_D2_NL;
  unsigned row = point / (THOR_D2_NH * THOR_D2_NL * THOR_D2_NP);

  // spatial_shapes stores (H,W); x divides by W and y divides by H.
  float size = static_cast<float>(hw[2 * level + 1 - xy]);
  float base = ref[(row * THOR_D2_NZ + anchor) * 2 + xy];
  out[i] = __fadd_rn(base, __fdiv_rn(off[i], size));
}

torch::Tensor coords(torch::Tensor ref, torch::Tensor off, torch::Tensor hw) {
  c10::cuda::CUDAGuard guard(off.device());
  for (const auto& x : {ref, off, hw})
    TORCH_CHECK(x.is_cuda() && x.device()==off.device() && x.is_contiguous());
  TORCH_CHECK(ref.scalar_type()==at::kFloat && off.scalar_type()==at::kFloat &&
              hw.scalar_type()==at::kLong);
  TORCH_CHECK(off.dim()==6 && off.size(2)==THOR_D2_NH && off.size(3)==THOR_D2_NL &&
              off.size(4)==THOR_D2_NP && off.size(5)==2);
  TORCH_CHECK(ref.dim()==4 && ref.size(0)==off.size(0) && ref.size(1)==off.size(1) &&
              ref.size(2)==THOR_D2_NZ && ref.size(3)==2);
  TORCH_CHECK(hw.dim()==2 && hw.size(0)==THOR_D2_NL && hw.size(1)==2 &&
              off.numel()<INT_MAX && ref.numel()<INT_MAX);

  auto out = torch::empty_like(off);
  unsigned n = off.numel();
  if (n) {
    make_coords<<<(n+255)/256, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        ref.data_ptr<float>(), off.data_ptr<float>(), hw.data_ptr<int64_t>(),
        out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
