"""Read B200 measurements for the single-GPU full-target GEMMs used in the packed reference."""
import json,sqlite3
from reduce import D,write
def main():
    db=D/'runtime_pp/profiling/profile_db/single_gemm.db'
    c=sqlite3.connect(db);c.row_factory=sqlite3.Row;rows=[]
    for slot,n,k in [('QKV and index projection',35200,7168),('attention output',7168,24576),('dense gate/up',36864,7168),('dense down',7168,18432)]:
        q=c.execute('SELECT m,n,k,dtype,gpu_name,backend,profiler_run_at,time_ms,tflops,memory_bandwidth_gbps FROM single_gemm WHERE gpu_name=? AND backend=? AND dtype=? AND n=? AND k=? AND m IN (8192,16384,32768,65536) AND is_outlier=0 ORDER BY m',('NVIDIA B200','deepgemm','fp8_e4m3',n,k))
        rs=[dict(x) for x in q];assert len(rs)==4,(slot,rs)
        for r in rs:rows.append(dict(slot=slot,**r,full_rows_equivalent_ms=r['time_ms']*65536/r['m']))
    c.close();write('ideal_gemm_shapes.csv',rows)
if __name__=='__main__':main()
