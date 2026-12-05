// B200 4 KiB page-copy read floor. No allocations or stream synchronization.
// H16 page = 256 x uint4. B=128 reads 2 units per lane and page;
// B=256 reads 1; B=512 runs two such 256-thread groups independently.
// check=0 or 1: full uint64 per-CTA checksum; check=2: weak XOR timing probe.
// pages must name valid pages in pool; mode 2 table indices must be valid.
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
using ull=unsigned long long;

__device__ __forceinline__ uint4 ld16(const uint4* p){
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];"
                 :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    return v;
}

template<int U,int B,bool FULL,bool WEAK>
__device__ __forceinline__ void gather(const uint4* __restrict__ pool,const int* __restrict__ ids,
    const int* __restrict__ table,int mode,int start,int pages,ull& exact,unsigned& token){
    constexpr int N=(B==128 ? 2 : 1);
    const int base=start+int(threadIdx.x/256)*U;
    const int unit=threadIdx.x%256;
    int pg[U];
    if(mode==0){
        #pragma unroll
        for(int j=0;j<U;++j) pg[j]=base+j;
    }else{
        // Full bundles are aligned by U. Read all logical ids before following
        // any table indirection. Identical per-group metadata is broadcast by L1.
        if constexpr(FULL && U>=4){
            #pragma unroll
            for(int j=0;j<U;j+=4){int4 q=reinterpret_cast<const int4*>(ids+base+j)[0];pg[j]=q.x;pg[j+1]=q.y;pg[j+2]=q.z;pg[j+3]=q.w;}
        }else if constexpr(FULL && U==2){int2 q=reinterpret_cast<const int2*>(ids+base)[0];pg[0]=q.x;pg[1]=q.y;}
        else{
            #pragma unroll
            for(int j=0;j<U;++j)pg[j]=(FULL || base+j<pages)? ids[base+j]:0;
        }
        if(mode==2){
            #pragma unroll
            for(int j=0;j<U;++j)if(FULL || base+j<pages)pg[j]=table[pg[j]];
        }
    }
    uint4 v[N][U];
    #pragma unroll
    for(int k=0;k<N;++k){
        #pragma unroll
        for(int j=0;j<U;++j){
            v[k][j]=(FULL||base+j<pages)?ld16(pool+size_t(pg[j])*256+unit+k*128):make_uint4(0,0,0,0);
        }
    }
    #pragma unroll
    for(int k=0;k<N;++k){
        #pragma unroll
        for(int j=0;j<U;++j){
            const uint4 a=v[k][j];
            if constexpr(WEAK)token^=a.x^a.y^a.z^a.w; // Consume every lane of every 128-bit vector (no LD narrowing).
            else exact+=ull(a.x)+a.y+a.z+a.w;
        }
    }
}

template<int U,int B,bool WEAK>
__global__ void __launch_bounds__(B) page_ldg(const uint4* __restrict__ pool,const int* __restrict__ ids,
    const int* __restrict__ table,ull* __restrict__ sums,int pages,int nchunks,int mode){
    constexpr int T=U*(B==512?2:1);
    ull s=0;unsigned token=0;
    for(unsigned c=blockIdx.x;c<(unsigned)nchunks;c+=gridDim.x){
        const int start=int(c)*T;
        if(start<=pages-T) gather<U,B,true,WEAK>(pool,ids,table,mode,start,pages,s,token);
        else gather<U,B,false,WEAK>(pool,ids,table,mode,start,pages,s,token);
    }
    __shared__ ull partial[B/32];
    if constexpr(WEAK){
        token=__reduce_xor_sync(~0u,token);s=token;
    }else{
        #pragma unroll
        for(int k=16;k>0;k/=2)s+=__shfl_down_sync(~0u,s,k);
    }
    if((threadIdx.x&31)==0)partial[threadIdx.x/32]=s;
    __syncthreads();
    if(threadIdx.x==0){
        s=0;
        #pragma unroll
        for(int i=0;i<B/32;++i){if constexpr(WEAK)s^=partial[i];else s+=partial[i];}
        sums[blockIdx.x]=s;
    }
}

extern "C" int ldg_run(void* stream,const void* pool,const int* ids,const int* table,ull* sums,
                       int pages,int mode,int check,int unroll,int threads,int ctas_per_sm,int sms){
    if(pages<0||pages>INT_MAX-16||mode<0||mode>2||check<0||check>2||
       (threads!=128&&threads!=256&&threads!=512)||
       (unroll!=1&&unroll!=2&&unroll!=4&&unroll!=8)||
       (ctas_per_sm!=0&&ctas_per_sm!=2&&ctas_per_sm!=4&&ctas_per_sm!=8)||
       (ctas_per_sm && (sms<=0||sms>INT_MAX/ctas_per_sm)))return cudaErrorInvalidValue;
    if(!pages)return cudaSuccess;
    if (!pool||!sums||(mode>=1&&!ids)||(mode==2&&!table)||
        (uintptr_t(pool)&15)||(uintptr_t(sums)&7)||
        (mode>=1&&(uintptr_t(ids)&(unroll>=4?15:unroll==2?7:3))))return cudaErrorInvalidValue;
    const int tile=unroll*(threads==512?2:1),n=(pages+tile-1)/tile;
    const int grid=ctas_per_sm?min(n,ctas_per_sm*sms):n;
    const auto p=static_cast<const uint4*>(pool);
#define DISPATCH(B,U) case U: if(check==2)page_ldg<U,B,true><<<grid,B,0,(cudaStream_t)stream>>>(p,ids,table,sums,pages,n,mode);else page_ldg<U,B,false><<<grid,B,0,(cudaStream_t)stream>>>(p,ids,table,sums,pages,n,mode);break;
#define BLOCK(B) case B: switch(unroll){DISPATCH(B,1) DISPATCH(B,2) DISPATCH(B,4) DISPATCH(B,8)}break;
    switch(threads){BLOCK(128) BLOCK(256) BLOCK(512)}
#undef BLOCK
#undef DISPATCH
    return cudaGetLastError();
}
