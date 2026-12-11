"""Inference-only post-projection SCA, batch one, FP32, CUDA."""
import torch
from torch.utils.cpp_extension import load_inline

CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <vector>

using T = torch::Tensor;
using I = int64_t;

// One CTA per output row and attention head. Channel lanes read adjacent floats.
// Both paths use one row per visible camera/query.
template<bool Pre>
__global__ void pool_kernel(const float* v, const float* xy, const float* wt,
    const I* shape, const I* start, const I* camera, const I* prefix,
    float* out, float* mass, int rows, int tokens, int channels, int heads,
    int levels, int points) {
    int row=blockIdx.x, h=blockIdx.y, ch=threadIdx.x;
    int first=row, last=row+1;
    int d=Pre ? channels/heads : channels;
    int lane=Pre ? h*d+ch : ch;
    float acc=0.f, valid_mass=0.f;
    for (int e=first; e<last; ++e) {
        I base=(I)camera[e]*tokens;
        for (int l=0; l<levels; ++l) {
            int height=shape[2*l], width=shape[2*l+1];
            for (int p=0; p<points; ++p) {
                I k=(((I)e*heads+h)*levels+l)*points+p;
                float x=xy[2*k]*width-.5f, y=xy[2*k+1]*height-.5f;
                if (!(x>-1 && y>-1 && x<width && y<height)) continue;
                int x0=__float2int_rd(x), y0=__float2int_rd(y);
                float fx=x-x0, fy=y-y0;
                for (int dy=0; dy<2; ++dy) for (int dx=0; dx<2; ++dx) {
                    int iy=y0+dy, ix=x0+dx;
                    if (iy<0 || ix<0 || iy>=height || ix>=width) continue;
                    float a=wt[k]*(dy?fy:1.f-fy)*(dx?fx:1.f-fx);
                    acc=fmaf(a,v[(base+start[l]+(I)iy*width+ix)*channels+lane],acc);
                    if(!Pre && ch==0) valid_mass+=a;
                }
            }
        }
    }
    out[((I)h*rows+row)*d+ch]=acc;
    if(!Pre && ch==0) mass[(I)h*rows+row]=valid_mass;
}

__global__ void sum_kernel(const float* pair, const I* prefix, float* y, int c) {
    int q=blockIdx.x, ch=threadIdx.x;
    float x=0.f;
    for(I i=prefix[q]; i<prefix[q+1]; ++i) x+=pair[i*c+ch];
    y[(I)q*c+ch]=x;
}
std::vector<T> pool(T v,T xy,T wt,T shape,T start,T camera,T prefix,bool pre) {
    c10::cuda::CUDAGuard guard(v.device());
    for(auto t:{v,xy,wt,shape,start,camera,prefix})
        TORCH_CHECK(t.is_cuda() && t.device()==v.device() && t.is_contiguous());
    TORCH_CHECK(v.scalar_type()==at::kFloat && xy.scalar_type()==at::kFloat && wt.scalar_type()==at::kFloat);
    for(auto t:{shape,start,camera,prefix}) TORCH_CHECK(t.scalar_type()==at::kLong);
    TORCH_CHECK(v.dim()==3 && xy.dim()==5 && wt.dim()==4 && xy.size(4)==2);
    for(int k=0;k<4;k++) TORCH_CHECK(xy.size(k)==wt.size(k));
    int E=wt.size(0), H=wt.size(1), L=wt.size(2), P=wt.size(3), C=v.size(2);
    TORCH_CHECK(camera.numel()==E && prefix.dim()==1 && prefix.numel()>=1);
    TORCH_CHECK(shape.dim()==2 && shape.size(0)==L && shape.size(1)==2 && start.numel()==L);
    TORCH_CHECK(C>0 && C<=1024 && H>0 && L>0 && P>0);
    TORCH_CHECK(!pre || C%H==0);
    int R=E, D=pre ? C/H : C;
    auto y=torch::empty({H,R,D},v.options()), m=pre ? torch::empty({0},v.options()) : torch::empty({H,R},v.options());
    if(R) {
        if(pre) {
        pool_kernel<true><<<dim3(R,H),D,0,c10::cuda::getCurrentCUDAStream().stream()>>>(
            v.data_ptr<float>(),xy.data_ptr<float>(),wt.data_ptr<float>(),shape.data_ptr<I>(),
            start.data_ptr<I>(),camera.data_ptr<I>(),prefix.data_ptr<I>(),
            y.data_ptr<float>(),m.data_ptr<float>(),R,v.size(1),C,H,L,P);
        } else {
        pool_kernel<false><<<dim3(R,H),D,0,c10::cuda::getCurrentCUDAStream().stream()>>>(
            v.data_ptr<float>(),xy.data_ptr<float>(),wt.data_ptr<float>(),shape.data_ptr<I>(),
            start.data_ptr<I>(),camera.data_ptr<I>(),prefix.data_ptr<I>(),
            y.data_ptr<float>(),m.data_ptr<float>(),R,v.size(1),C,H,L,P);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {y,m};
}
T sum_pairs(T x,T prefix) {
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==2 && x.scalar_type()==at::kFloat);
    TORCH_CHECK(prefix.device()==x.device() && prefix.dim()==1 && prefix.is_contiguous() &&
        prefix.scalar_type()==at::kLong && prefix.numel()>1 && x.size(1)>0 && x.size(1)<=1024);
    auto y=torch::empty({prefix.numel()-1,x.size(1)},x.options());
    sum_kernel<<<y.size(0),x.size(1),0,c10::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(),prefix.data_ptr<I>(),y.data_ptr<float>(),x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

def build():
    return load_inline(name="thor_sca_compact_apb_v1",
        cpp_sources=("std::vector<torch::Tensor> pool(torch::Tensor,torch::Tensor,torch::Tensor,"
                     "torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,bool);\n"
                     "torch::Tensor sum_pairs(torch::Tensor,torch::Tensor);"),
        cuda_sources=CUDA, functions=["pool","sum_pairs"], extra_cuda_cflags=["-O3"])


def aggregate(ext, value, loc, weights, shapes, starts, cam, prefix, proj, pre):
    source = proj(value) if pre else value
    raw, mass = ext.pool(source.contiguous(), loc.contiguous(), weights.contiguous(),
                         shapes.long().contiguous(), starts.long().contiguous(),
                         cam.contiguous(), prefix, pre)
    heads, rows, channels = raw.shape
    if pre:
        projected = raw
    else:
        width = proj.out_features // heads
        matrix = proj.weight.reshape(heads, width, channels).transpose(1, 2)
        projected = torch.bmm(raw, matrix)
        if proj.bias is not None:
            projected = torch.addcmul(projected, mass.unsqueeze(-1), proj.bias.view(heads, 1, width))
    pairs = projected.transpose(0, 1).reshape(rows, proj.out_features).contiguous()
    counts = (prefix[1:] - prefix[:-1]).clamp_min(1).to(value.dtype)
    return ext.sum_pairs(pairs, prefix) / counts[:, None]


def compact_sca(ext, pre, sca, query, key, value, residual=None, *, spatial_shapes,
         reference_points_cam, bev_mask, level_start_index, query_pos=None,
         key_padding_mask=None, **kw):
    m = sca.deformable_attention
    if (query.shape[0] != 1 or query.dtype != torch.float32 or value.dtype != torch.float32
        or not m.batch_first or residual is not None or key_padding_mask is not None
        or query_pos is not None or sca.training):
        raise RuntimeError("Expected batch-one FP32 native selective SCA in eval mode")
    visible = bev_mask[:, 0].any(-1).T.contiguous()
    q, cam = visible.nonzero(as_tuple=True)  # query-major, ascending camera
    prefix = torch.nn.functional.pad(visible.sum(1).cumsum(0), (1, 0)).contiguous()
    E, H, L, P = q.numel(), m.num_heads, m.num_levels, m.num_points
    if E == 0:
        slots = torch.zeros_like(query)
    else:
        refs = reference_points_cam[cam, 0, q]
        Z = refs.shape[1]
        if refs.shape[-1] != 2 or P % Z or m.value_proj.out_features % H:
            raise RuntimeError("Unsupported anchor/head layout")
        pairs = query[0].index_select(0, q)
        offsets = m.sampling_offsets(pairs).reshape(E,H,L,P,2)
        weights = m.attention_weights(pairs).reshape(E,H,L*P).softmax(-1).reshape(E,H,L,P)
        scale = spatial_shapes.flip(-1).to(offsets.dtype)
        loc = ((offsets / scale[None,None,:,None,:]).reshape(E,H,L,P//Z,Z,2)
               + refs[:,None,None,None,:,:]).reshape(E,H,L,P,2)
        slots = aggregate(ext, value[:,:,0,:], loc, weights, spatial_shapes,
                          level_start_index, cam, prefix, m.value_proj, pre)[None]
    return sca.dropout(sca.output_proj(slots)) + query
