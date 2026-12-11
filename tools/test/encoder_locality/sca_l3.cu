#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void sample4(const float* v, const float* xy, const float* a,
                        const int64_t* hw, const int64_t* start, float* out,
                        int S, int Q, int H, int P, bool stage) {
    extern __shared__ float tile[];
    int cam = blockIdx.z, head = blockIdx.y;
    int t = threadIdx.x, ch = t % 32;
    const float* src = v + ((int64_t)cam*S*H + head)*32;

    // One block owns one camera, one head and up to 32 packed queries.
    if (stage) {
        for (int i=t; i<375*32; i+=blockDim.x)
            tile[i] = src[(start[3] + i/32)*H*32 + i%32];
        __syncthreads();
    }

    for (int j=t/32; j<32; j+=blockDim.x/32) {
        int q = blockIdx.x*32 + j;
        if (q >= Q) continue;
        int64_t row = ((int64_t)cam*Q + q)*H + head;
        float acc = 0;

        for (int l=0; l<4; ++l) {
            int h = hw[2*l], w = hw[2*l+1];
            for (int p=0; p<P; ++p) {
                int64_t k = (row*4+l)*P+p;
                float x = xy[2*k]*w-.5f, y = xy[2*k+1]*h-.5f;
                if (!(x>-1 && x<w && y>-1 && y<h)) continue;

                int ix = __float2int_rd(x), iy = __float2int_rd(y);
                float fx = x-ix, fy = y-iy, val = 0;
                #pragma unroll
                for (int dy=0; dy<2; ++dy) {
                    #pragma unroll
                    for (int dx=0; dx<2; ++dx) {
                        int xx=ix+dx, yy=iy+dy;
                        if ((unsigned)xx >= (unsigned)w ||
                            (unsigned)yy >= (unsigned)h) continue;
                        int px = yy*w+xx;
                        float z = (stage && l==3) ? tile[px*32+ch]
                                                  : src[(start[l]+px)*H*32+ch];
                        val += ((dx ? fx : 1-fx)*(dy ? fy : 1-fy))*z;
                    }
                }
                acc += a[k]*val;
            }
        }
        out[row*32+ch] = acc;
    }
}

using T = torch::Tensor;

// The Python entry checks the full layout, level offsets, dtype and device.
T run(T v, T xy, T a, T hw, T start, bool stage) {
    c10::cuda::CUDAGuard guard(v.device());
    int B=v.size(0), S=v.size(1), H=v.size(2), Q=xy.size(1), P=xy.size(4);
    auto out = torch::empty({B,Q,H*32}, v.options());
    dim3 grid((Q+31)/32,H,B);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();

    sample4<<<grid,256,stage ? 375*32*sizeof(float) : 0,stream>>>(
        v.data_ptr<float>(), xy.data_ptr<float>(), a.data_ptr<float>(),
        hw.data_ptr<int64_t>(), start.data_ptr<int64_t>(), out.data_ptr<float>(),
        S,Q,H,P,stage);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("run",&run);
}
