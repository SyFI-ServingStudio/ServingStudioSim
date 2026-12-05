// Selected-page counterpart to membound-floor/floor.cu: one-shot 16-byte
// noncoherent loads or staged 4-KiB cp.async.bulk loads. CHECK verifies every
// selected word; timed TMA touches one word per stage as in the flat library.
#include <cuda_runtime.h>
#include <cstdint>
using U64=unsigned long long;
struct Args {const uint4 *q,*kv;const int *b,*tab,*req,*pos;uint4 *o;U64 *checks;int h,k,c;};
__device__ __forceinline__ uint4 read16(const uint4 *p){uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}
__device__ __forceinline__ U64 sum(uint4 v){return U64(v.x)+v.y+v.z+v.w;}
__device__ __forceinline__ unsigned sm(void *p){return __cvta_generic_to_shared(p);}
// A separate region of the same grid reads Q and writes the actual BF16 O byte count.
// The values written are not attention results; verify that every expected byte changes.
template<int P, bool TMA, bool CHECK>
__global__ void floor4k(Args a){
  int row=blockIdx.y,idx=blockIdx.x,t=threadIdx.x;
  U64 acc=0; int groups=(a.k+P-1)/P;
  if(idx>=groups){
    int ix=(idx-groups)*256+t, qn=a.h*16,on=a.h*24;
    if(ix<qn){auto v=read16(a.q+row*qn+ix);acc+=sum(v);}
    if(ix<on)a.o[row*on+ix]=make_uint4(~0u,~0u,~0u,~0u);
  }else{
    int ctx=a.pos[row], req=a.req[row];
    if constexpr(TMA){
      __shared__ __align__(128) uint4 stage[P][256]; __shared__ U64 bar;
      if(t==0){asm volatile("mbarrier.init.shared::cta.b64 [%0],1; fence.mbarrier_init.release.cluster;"::"r"(sm(&bar)):"memory");int total=0;
        #pragma unroll
        for(int i=0;i<P;i++){int ix=idx*P+i,b=ix<a.k?a.b[row*a.k+ix]:-1;
          int n=b<0?0:min(16,max(0,ctx-b*16+1))*256;
          if(n){int ph=a.tab[req*a.c+b];asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(sm(stage[i])),"l"(a.kv+U64(ph)*256),"r"(n),"r"(sm(&bar)):"memory");total+=n;}}
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(sm(&bar)),"r"(total):"memory");}
      __syncthreads(); asm volatile("{.reg .pred p; wait_%=: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; @!p bra wait_%=;}"::"r"(sm(&bar)):"memory");
      #pragma unroll
      for(int i=0;i<P;i++){int ix=idx*P+i,b=ix<a.k?a.b[row*a.k+ix]:-1;if((CHECK || t==0)&&b>=0&&b*16+t/16<=ctx)acc+=sum(stage[i][t]);}
    }else{
      #pragma unroll
      for(int i=0;i<P;i++){int ix=idx*P+i,b=ix<a.k?a.b[row*a.k+ix]:-1;if(b>=0&&b*16+t/16<=ctx){int ph=a.tab[req*a.c+b];auto v=read16(a.kv+U64(ph)*256+t);acc+=sum(v);}}
    }
  }
  if constexpr(CHECK){
    __shared__ U64 scratch[8];
    for(int sh=16;sh;sh>>=1)acc+=__shfl_down_sync(0xffffffff,acc,sh);
    if((t&31)==0)scratch[t>>5]=acc;__syncthreads();
    if(t==0){U64 total=0;for(int w=0;w<8;w++)total+=scratch[w];a.checks[row*gridDim.x+idx]=total;}
  }else if(t==0)a.checks[row*gridDim.x+idx]=acc;
}
extern "C" int run(int p, int tma,int check,void* stream,void* q,void* kv,void* b,void* tab,void* req,void* pos,void* o,void* checks,int r,int h,int k,int c){
  Args a{(uint4*)q,(uint4*)kv,(int*)b,(int*)tab,(int*)req,(int*)pos,(uint4*)o,(U64*)checks,h,k,c};dim3 grid((k+p-1)/p+(h*24+255)/256,r);
#define GO(P,T,C) floor4k<P,T,C><<<grid,256,0,(cudaStream_t)stream>>>(a)
#define EXEC(P) if(tma) {if(check){GO(P,1,1);}else{GO(P,1,0);}}else{if(check){GO(P,0,1);}else{GO(P,0,0);}}
  switch(p){case 1:{EXEC(1);break;}case 2:{EXEC(2);break;}case 4:{EXEC(4);break;}case 8:{EXEC(8);break;}default:return -1;}return cudaGetLastError();
}
