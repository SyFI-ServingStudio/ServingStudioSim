#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf2 = __nv_bfloat162;

// Eight heads and sixteen groups of four adjacent channels per CTA.
// The numerator is stored as [row, split, channel_group, head, channel_in_group].
template<int S>
__global__ __launch_bounds__(128) void merge(const uint2* partial, const float2* stats, uint2* out) {
    const int lane=threadIdx.x, h0=blockIdx.x*8, q0=blockIdx.y*16, row=blockIdx.z;
    __shared__ float weight[S][8];
    __shared__ float inverse[8];
    if(lane<S*8) {
        int h=lane/S, j=lane%S;
        float2 state=stats[(row*S+j)*128+h0+h];
        float maximum=state.y;
        #pragma unroll
        for(int delta=1;delta<S;delta*=2)
            maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,delta));
        float w;
        asm("ex2.approx.f32 %0,%1;":"=f"(w):"f"((state.y-maximum)*0.09016844005556f));
        float z=w*state.x;
        #pragma unroll
        for(int delta=1;delta<S;delta*=2)
            z+=__shfl_xor_sync(0xffffffff,z,delta);
        weight[j][h]=w;
        if(j==0)inverse[h]=__frcp_rn(fmaxf(z,1e-30f));
    }
    __syncthreads();
    const int h=lane%8, q=q0+lane/8;
    float4 a={};
    #pragma unroll
    for(int j=0;j<S;j++){
        uint2 v=partial[((row*S+j)*48+q)*128+h0+h];
        float2 x=__bfloat1622float2(*reinterpret_cast<bf2*>(&v.x));
        float2 y=__bfloat1622float2(*reinterpret_cast<bf2*>(&v.y));
        float w=weight[j][h];
        a.x=fmaf(x.x,w,a.x); a.y=fmaf(x.y,w,a.y);
        a.z=fmaf(y.x,w,a.z); a.w=fmaf(y.y,w,a.w);
    }
    float inv=inverse[h];
    uint2 packed;
    *reinterpret_cast<bf2*>(&packed.x)=__floats2bfloat162_rn(a.x*inv,a.y*inv);
    *reinterpret_cast<bf2*>(&packed.y)=__floats2bfloat162_rn(a.z*inv,a.w*inv);
    out[(row*128+h0+h)*48+q]=packed;
}
extern "C" int reduce(const uint2* p,const float2* s,uint2* out,int rows,int splits,cudaStream_t stream){
    dim3 grid(16,3,rows);
    if(splits==8)merge<8><<<grid,128,0,stream>>>(p,s,out);
    else merge<16><<<grid,128,0,stream>>>(p,s,out);
    return cudaGetLastError();
}
