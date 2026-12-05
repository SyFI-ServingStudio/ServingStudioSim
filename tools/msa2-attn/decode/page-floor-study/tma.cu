// B200 persistent 4 KiB page-read floor. Build: nvcc -std=c++17 -arch=sm_100 -O3 -shared -Xcompiler=-fPIC tma.cu -o libtma.so
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
using U64 = unsigned long long;
namespace {
__device__ __forceinline__ unsigned sm(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void init(U64* a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(sm(a)), "r"(n) : "memory");
}
__device__ __forceinline__ void expect(U64* a, unsigned n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(sm(a)), "r"(n) : "memory");
}
__device__ __forceinline__ void empty(U64* a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(sm(a)) : "memory");
}
__device__ __forceinline__ void wait(U64* a, int phase) {
  asm volatile("{.reg .pred p; W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W%=; }" :: "r"(sm(a)), "r"(phase) : "memory");
}
__device__ __forceinline__ void cp(unsigned* dst,const unsigned* src,U64* full) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],4096,[%2];" :: "r"(sm(dst)),"l"(src),"r"(sm(full)) : "memory");
}
// ISS=0: one warp, one page per lane. 1: elected lane 0 serial. 2: four elected warp leaders striped by page.
template<int ISS, bool CHECK, int MODE>
__global__ void page_tma(const unsigned* __restrict__ pool,const int* __restrict__ ids,const int* __restrict__ tab,
                         U64* sums,int pages,int group,int depth) {
  constexpr int producers = ISS==2 ? 4 : 1;
  extern __shared__ __align__(128) unsigned stage[];
  U64* full=(U64*)(stage + group*depth*1024); U64* freed=full+depth;
  int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  for(int i=tid;i<depth;i+=blockDim.x){init(full+i,ISS==2?4:1);init(freed+i,1);}
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  // CTA b reads groups b,b+gridDim,...; no padded or duplicate copies in a partial group.
  long long first=(long long)blockIdx.x*group, inc=(long long)gridDim.x*group;
  int slot=0,phase=0;
  if(warp<producers){
    if(ISS==0 || lane==0){
      bool wrapped=false;
      for(long long off=first;off<pages;off+=inc){
        int n=min(group,(int)(pages-off)); unsigned* dst=stage+slot*group*1024;
        if(wrapped) wait(freed+slot,phase^1);
        if constexpr(ISS==0) {
          if(lane==0)expect(full+slot,n*4096);
          __syncwarp();
        } else if constexpr(ISS==1) expect(full+slot,n*4096);
        else {int count=(n+3-warp)/4;expect(full+slot,count*4096);}
        int start=ISS==0?lane:(ISS==1?0:warp); int stride=ISS==0?32:(ISS==1?1:4);
        for(int j=start;j<n;j+=stride){
          int p=(int)off+j;
          if constexpr(MODE>=1)p=ids[p];
          if constexpr(MODE==2)p=tab[p];
          cp(dst+j*1024,pool+(size_t)(unsigned)p*1024,full+slot);
        }
        if(++slot==depth){slot=0;phase^=1;wrapped=true;}
      }
    }
  }else{
    U64 acc=0;
    if(CHECK || lane==0){
      for(long long off=first;off<pages;off+=inc){
        wait(full+slot,phase);
        const unsigned* src=stage+slot*group*1024;
        if constexpr(CHECK){
          int count=min(group,(int)(pages-off))*256; const uint4* v=(const uint4*)src;
          for(int j=lane;j<count;j+=32){uint4 x=v[j]; acc+=(U64)x.x+x.y+x.z+x.w;}
          __syncwarp();
        }else acc+=(U64)src[0];  // one word per completed group, not one timed scalar read per page
        if(lane==0)empty(freed+slot);
        if(++slot==depth){slot=0;phase^=1;}
      }
      if constexpr(CHECK){for(int sh=16;sh;sh/=2)acc+=__shfl_down_sync(0xffffffff,acc,sh);}
      if(lane==0)sums[blockIdx.x]=acc;
    }
  }
}
template<int I,bool C,int M>
int launch(cudaStream_t s,const unsigned* p,const int* ids,const int* tab,U64* sums,int pages,int g,int d,int grid){
  int bytes=d*(4096*g+16);
  if(bytes>48*1024){auto err=cudaFuncSetAttribute(page_tma<I,C,M>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(err!=cudaSuccess)return err;}
  page_tma<I,C,M><<<grid,(I==2?5:2)*32,bytes,s>>>(p,ids,tab,sums,pages,g,d);return cudaGetLastError();
}
template<int I,bool C>
int dispatch(int m,cudaStream_t s,const unsigned* p,const int* ids,const int* t,U64* sums,int n,int g,int d,int grid){
  if(m==0)return launch<I,C,0>(s,p,ids,t,sums,n,g,d,grid);
  if(m==1)return launch<I,C,1>(s,p,ids,t,sums,n,g,d,grid);
  return launch<I,C,2>(s,p,ids,t,sums,n,g,d,grid);
}
}
extern "C" int tma_run(void* stream,const void* pool,const int* ids,const int* table,U64* sums,int pages,int mode,int check,int groupsize,int depth,int ctas_per_sm,int sms){
 // +g => one producer warp, one lane/page; -g => serial elected; 256+g => four elected producer warps.
 if(groupsize==INT_MIN)return cudaErrorInvalidValue;
 int iss=groupsize<0?1:(groupsize>256?2:0),g=iss==1?-groupsize:(iss==2?groupsize-256:groupsize);
 if(!pool || ((uintptr_t)pool&4095) || !sums || pages<0 || mode<0 || mode>2 || (mode && !ids) || (mode==2 && !table) || (check!=0 && check!=1) || g<1 || g>32 || depth<1 || depth>32 || g*depth>48 || ctas_per_sm<1 || ctas_per_sm>16 || sms<1 || sms>INT_MAX/ctas_per_sm)return cudaErrorInvalidValue;
 auto s=(cudaStream_t)stream;auto p=(const unsigned*)pool;int grid=sms*ctas_per_sm;
 #define CALL(I) return check?dispatch<I,true>(mode,s,p,ids,table,sums,pages,g,depth,grid):dispatch<I,false>(mode,s,p,ids,table,sums,pages,g,depth,grid)
 if(iss==0){CALL(0);}if(iss==1){CALL(1);}CALL(2);
 #undef CALL
}
