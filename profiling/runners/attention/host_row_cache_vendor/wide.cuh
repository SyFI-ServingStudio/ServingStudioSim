#pragma once
// 576 B is 32 B aligned at every physical row. SM100 can move an aligned
// 256-bit vector in one LDG/STG instruction; never issue this on 656 B rows.
struct V256 { unsigned long long a,b,c,d; };
__device__ __forceinline__ V256 get256(const char*p){V256 x;asm volatile("ld.global.nc.v4.b64 {%0,%1,%2,%3},[%4];":"=l"(x.a),"=l"(x.b),"=l"(x.c),"=l"(x.d):"l"(p):"memory");return x;}
__device__ __forceinline__ void put256(char*p,V256 x){asm volatile("st.global.cg.v4.b64 [%0],{%1,%2,%3,%4};"::"l"(p),"l"(x.a),"l"(x.b),"l"(x.c),"l"(x.d):"memory");}
__device__ __forceinline__ const char* hb(const Params&a,int l){return reinterpret_cast<const char*>(l==0?a.h[0]:(l==1?a.h[1]:a.h[2]));}
__device__ __forceinline__ char* db(const Params&a,int l){return reinterpret_cast<char*>(l==0?a.d[0]:(l==1?a.d[1]:a.d[2]));}
template<int ILP,bool ONE>
__global__ void wide_warp(Params a){int t=threadIdx.x,lane=t&31;int4 pr=prefix(a);int total=pr.z*(ONE?1:a.L);int active=a.target?min((int)gridDim.x,max(1,(total+a.target-1)/a.target)):(int)gridDim.x;if(blockIdx.x>=active)return;
 int w=(blockIdx.x*blockDim.x+t)/32,nw=active*blockDim.x/32;
 for(int base=w*ILP;base<total;base+=nw*ILP){V256 v[ILP];char*dest[ILP];
  #pragma unroll
  for(int j=0;j<ILP;j++)if(base+j<total){int f=base+j,l=ONE?0:((f>=pr.z)+(f>=2*pr.z)),k=f-l*pr.z;int r=__ffs(__ballot_sync(~0u,pr.x<=k&&k<pr.y))-1;int ix=r*a.n+k-__shfl_sync(~0u,pr.x,r);
   if(lane<kRowBytes/32){dest[j]=db(a,l)+(long long)a.dst[ix]*kRowBytes+lane*32;v[j]=get256(hb(a,l)+(long long)a.src[ix]*kRowBytes+lane*32);}}
  #pragma unroll
  for(int j=0;j<ILP;j++)if(base+j<total&&lane<kRowBytes/32)put256(dest[j],v[j]);}
 if constexpr(REMOTE_FOLLOW){if(total)__threadfence_system();}}
template<int THREADS,bool ONE>
__global__ void wide_tile(Params a){constexpr int RB=THREADS/8,V=kRowBytes/32,U=(RB*V+THREADS-1)/THREADS;__shared__ int pref[33],M;__shared__ const char*src[RB];__shared__ char*dst[RB];int t=threadIdx.x;
 if(t<32){int4 p=prefix(a);if(t<a.R)pref[t]=p.x;if(t==31){M=p.z;pref[a.R]=p.z;}}__syncthreads();int total=M*(ONE?1:a.L),active=a.target?min((int)gridDim.x,max(1,(total+a.target-1)/a.target)):(int)gridDim.x;if(blockIdx.x>=active)return;
 for(int base=blockIdx.x*RB;base<total;base+=active*RB){int nr=min(RB,total-base);if(t<nr){int f=base+t,l=ONE?0:((f>=M)+(f>=2*M)),k=f-l*M;int lo=0,hi=a.R;while(lo+1<hi){int mid=(lo+hi)/2;if(pref[mid]<=k)lo=mid;else hi=mid;}int ix=lo*a.n+k-pref[lo];src[t]=hb(a,l)+(long long)a.src[ix]*kRowBytes;dst[t]=db(a,l)+(long long)a.dst[ix]*kRowBytes;}__syncthreads();
  V256 x[U];char*out[U];
  #pragma unroll
  for(int j=0;j<U;j++){int i=t+j*THREADS;if(i<nr*V){int q=i/V,e=i-q*V;x[j]=get256(src[q]+32*e);out[j]=dst[q]+32*e;}}
  #pragma unroll
  for(int j=0;j<U;j++)if(t+j*THREADS<nr*V)put256(out[j],x[j]);__syncthreads();}
 if constexpr(REMOTE_FOLLOW){if(total)__threadfence_system();}}
