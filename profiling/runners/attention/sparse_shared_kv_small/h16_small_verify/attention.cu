// Decode one query row per CTA cluster. Each CTA gathers its own split.
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>
#include <cstddef>

using byte = unsigned char;
using bf = __nv_bfloat16;
constexpr float NEG=-1.e30f;
struct Params {
    const byte *q,*kv;
    const int *b,*tab,*req,*pos;
    bf *out;
    unsigned long long *trace;
    float *witness;
    int rows,C,slots;
};
__device__ inline uint32_t addr(const void* p){return __cvta_generic_to_shared(p);}
__device__ inline void ldg16(byte* dst,const byte* src,int bytes=16){
    asm volatile("cp.async.cg.shared.global.L2::128B [%0],[%1],16,%2;"::"r"(addr(dst)),"l"(src),"r"(bytes):"memory");
}
// Traces are compiled out of the timing binary. Slot layout [work,tile,warp,event].
// At most three representative rows for large launches keep Perfetto files small.
#ifdef TRACE_FINAL
#define ST(W,T,N,E) do{if(!(threadIdx.x&31) && (p.rows<=9 || row==0 || row==p.rows/2 || row+1==p.rows)){unsigned long long x;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(x)::"memory");p.trace[((size_t(W)*(N)+(T))*8+threadIdx.x/32)*32+(E)]=x;}}while(0)
#else
#define ST(W,T,N,E) do{}while(0)
#endif
#define START(I,X) ST(work,I,trace_n,2*(X))
#define STOP(I,X) ST(work,I,trace_n,2*(X)+1)

namespace cg=cooperative_groups;
#ifndef STAGE
#define STAGE 6
#endif

__device__ inline int offset(int row,int d,int width){
    return row*width+(d^((row&7)*16%(width<128?width:128)));
}
struct Reg4 { unsigned a,b,c,d; };
__device__ inline Reg4 load4(const byte* p){
    Reg4 r;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(r.a),"=r"(r.b),"=r"(r.c),"=r"(r.d):"r"(addr(p)));return r;
}
__device__ inline Reg4 trans4(const byte* p){
    Reg4 r;asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3},[%4];":"=r"(r.a),"=r"(r.b),"=r"(r.c),"=r"(r.d):"r"(addr(p)));return r;
}
template<bool Fp16>__device__ inline void multiply(float (&x)[4],Reg4 a,unsigned b0,unsigned b1){
    if constexpr(Fp16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3]):"r"(a.a),"r"(a.b),"r"(a.c),"r"(a.d),"r"(b0),"r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(x[0]),"+f"(x[1]),"+f"(x[2]),"+f"(x[3]):"r"(a.a),"r"(a.b),"r"(a.c),"r"(a.d),"r"(b0),"r"(b1));
}
__device__ inline unsigned half2pack(float a,float b){unsigned v;asm("cvt.rn.f16x2.f32 %0,%2,%1;":"=r"(v):"f"(a),"f"(b));return v;}
__device__ inline unsigned half_from_bytes(unsigned x,int selector){
    unsigned r;uint16_t bytes=x>>(16*(selector&1));asm("cvt.rn.f16x2.e4m3x2 %0,%1;":"=r"(r):"h"(bytes));return r;
}
__device__ inline unsigned pair8(float a,float b){
    uint16_t h;asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;":"=h"(h):"f"(a),"f"(b));return h;
}
template<int B,bool Full>
__global__ __launch_bounds__(B) void kernel(Params p){
    constexpr int W=B/32,S=2048/B,scale=1;
    constexpr int groups=(12+W-1)/W;
    const int t=threadIdx.x,w=t/32,l=t%32,row=blockIdx.y,split=blockIdx.x,work=row*S+split,trace_n=2;
    extern __shared__ __align__(128) byte mem[];
    byte* q=mem,*kv=q+4096,*prob=kv+B*256;
    __shared__ float maxval[W][16],sumval[W][16];
    __shared__ float2 stat[S][16/S];
    __shared__ __nv_bfloat162 recv[S][16/S][96];
    auto cl=cg::this_cluster();
    START(0,0);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
    const int slot=split*(B/16)+2*w+(l&1);
    int pg=Full?p.b[row*128+slot]:(slot<p.slots?p.b[row*p.slots+slot]:-1);
    int n=pg<0 || pg>=p.C?0:min(16,max(0,p.pos[row]-pg*16+1));
    int physical=n?p.tab[p.req[row]*p.C+pg]:0;
    for(int i=t;i<256;i+=B){
        int h=i/16,d=i%16*16;ldg16(q+offset(h,d,256),p.q+(row*16+h)*256+d);
    }
    const int n0=__shfl_sync(~0u,n,0),n1=__shfl_sync(~0u,n,1);
    const int pg0=__shfl_sync(~0u,physical,0),pg1=__shfl_sync(~0u,physical,1);
    #pragma unroll
    for(int a=0;a<16;a++){
        int key=a*2+l/16,d=(l%16)*16;
        int ph=key<16?pg0:pg1;
        ldg16(kv+offset(w*32+key,d,256),p.kv+(size_t(ph)*16+(key&15))*256+d,
              (key<16?n0:n1)?16:0);
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;":::"memory");
    __syncthreads();
    STOP(0,0);
    if constexpr(STAGE==0){if(!t)((uint32_t*)p.witness)[work]=*(uint32_t*)kv;asm volatile("barrier.cluster.wait.aligned;":::"memory");return;}
    START(0,1);
    float scores[4][4]={};
    #pragma unroll
    for(int k=0;k<256;k+=32){
        int d=k+(l/16)*16;
        Reg4 a=load4(q+offset(l%16,d,256));
        #pragma unroll
        for(int pair=0;pair<2;pair++){
            Reg4 b=load4(kv+offset(w*32+pair*16+l%16,d,256));
            multiply<false>(scores[pair*2],a,b.a,b.c);
            multiply<false>(scores[pair*2+1],a,b.b,b.d);
        }
    }
    STOP(0,1);
    if constexpr(STAGE==1){p.witness[work*B+t]=scores[0][0];asm volatile("barrier.cluster.wait.aligned;":::"memory");return;}
    START(0,2);
    #pragma unroll
    for(int hg=0;hg<2;hg++){
        int h=l/4+8*hg;
        float mx=NEG;
        #pragma unroll
        for(int j=0;j<4;j++){
            #pragma unroll
            for(int a=0;a<2;a++){
                int col=j*8+(l%4)*2+a;
                float &v=scores[j][hg*2+a];
                v=(col%16)<(col<16?n0:n1)?v:-CUDART_INF_F; mx=fmaxf(mx,v);
            }
        }
        mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
        if(l%4==0)maxval[w][h]=mx;
    }
    __syncthreads();
    #pragma unroll
    for(int hg=0;hg<2;hg++){
        int h=l/4+8*hg;
        float mx=NEG,z=0;
        #pragma unroll
        for(int v=0;v<W;v++)mx=fmaxf(mx,maxval[v][h]);
        #pragma unroll
        for(int j=0;j<4;j++){
            float a=exp2f((scores[j][hg*2]-mx)*(1.4426950408889634f/16.f)+8.f);
            float b=exp2f((scores[j][hg*2+1]-mx)*(1.4426950408889634f/16.f)+8.f);
            z+=a+b;
            byte *dst=prob+offset(h,scale*(w*32+j*8+(l%4)*2),scale*B);
            *(uint16_t*)dst=pair8(a,b);
        }
        z+=__shfl_xor_sync(~0u,z,1);z+=__shfl_xor_sync(~0u,z,2);
        if(l%4==0)sumval[w][h]=z;
    }
    __syncthreads();STOP(0,2);
    asm volatile("barrier.cluster.wait.aligned;":::"memory");
    if(t<16){
        float z=0,m=NEG;
        #pragma unroll
        for(int v=0;v<W;v++){z+=sumval[v][t];m=fmaxf(m,maxval[v][t]);}
        float2 s=make_float2(z,m);
        *cl.map_shared_rank(&stat[split][t%(16/S)],t/(16/S))=s;
    }
    if constexpr(STAGE==2){p.witness[work*B+t]=sumval[w][t%16]+*(uint16_t*)(prob+(t%16)*B);cl.sync();return;}
    START(0,3);
    #pragma unroll
    for(int block=0;block<groups;block++){
        int d16=(block*W+w)*16;if(d16>=192)continue;
        float out[2][4]={};
        #pragma unroll
        for(int k=0;k<B;k+=32){
            Reg4 v=trans4(kv+offset(k+l,d16+64,256));

                Reg4 a=load4(prob+offset(l%16,k+(l/16)*16,B));
                multiply<false>(out[0],a,v.a,v.c);
                multiply<false>(out[1],a,v.b,v.d);
        }
        #pragma unroll
        for(int hg=0;hg<2;hg++){
            int h=l/4+hg*8;
            #pragma unroll
            for(int j=0;j<2;j++){
                int d=(d16+j*8)/2+l%4;
                auto pack=__floats2bfloat162_rn(out[j][hg*2],out[j][hg*2+1]);
                *cl.map_shared_rank(&recv[split][h%(16/S)][d],h/(16/S))=pack;
            }
        }
    }
    STOP(0,3);
    if constexpr(STAGE==3){cl.sync();if(!t)((unsigned*)p.witness)[work]=*(unsigned*)&recv[0][0][0];return;}
    if constexpr(STAGE>=4){
        START(0,4);cl.sync();
        for(int i=t;i<(16/S)*96;i+=B){
            int h=i/96,d=i%96;

            float2 st=stat[l%S][h];
            float m=st.y,weight=1.f;
            #pragma unroll
            for(int k=1;k<S;k*=2)m=fmaxf(m,__shfl_xor_sync(__activemask(),m,k));
            weight=exp2f((st.y-m)*0.09016844005556f);
            float z=weight*st.x;
            #pragma unroll
            for(int k=1;k<S;k*=2)z+=__shfl_xor_sync(__activemask(),z,k);
            float2 acc={0,0};
            #pragma unroll
            for(int j=0;j<S;j++){
                float f=__shfl_sync(__activemask(),weight,j);
                float2 v=__bfloat1622float2(recv[j][h][d]);
                acc.x=fmaf(f,v.x,acc.x);acc.y=fmaf(f,v.y,acc.y);
            }
            float inv=z>0?1.f/z:0.f;
            asm("mul.rn.f32 %0,%0,%1;":"+f"(acc.x):"f"(inv));
            asm("mul.rn.f32 %0,%0,%1;":"+f"(acc.y):"f"(inv));
            ((__nv_bfloat162*)p.out)[(row*16+split*(16/S)+h)*96+d]=__floats2bfloat162_rn(acc.x,acc.y);
        }
        STOP(0,4);
    }
}
template<int B,bool Full> int invoke(Params p,cudaStream_t stream,bool prepare){
    constexpr int splits=2048/B;
    constexpr int bytes=4096+B*256+B*16;
    if(prepare){
        auto rc=cudaFuncSetAttribute(kernel<B,Full>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(rc || splits<=8)return rc;
        return cudaFuncSetAttribute(kernel<B,Full>,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    }
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim={splits,1,1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(splits,p.rows);cfg.blockDim=dim3(B);
    cfg.dynamicSmemBytes=bytes;cfg.stream=stream;cfg.attrs=&attr;cfg.numAttrs=1;
    return cudaLaunchKernelEx(&cfg,kernel<B,Full>,p);
}
extern "C" int launch(void** v,int rows,int columns,int slots,int tile,int prepare,void* stream,void* trace,void* witness){
    Params p{(byte*)v[0],(byte*)v[1],(int*)v[2],(int*)v[3],(int*)v[4],(int*)v[5],
             (bf*)v[6],(unsigned long long*)trace,(float*)witness,rows,columns,slots};
    auto st=static_cast<cudaStream_t>(stream);
    if(slots==128)return tile==256?invoke<256,true>(p,st,prepare):invoke<128,true>(p,st,prepare);
    return tile==256?invoke<256,false>(p,st,prepare):invoke<128,false>(p,st,prepare);
}
