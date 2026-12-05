#[derive(serde::Deserialize,Clone)]
struct ExtraTime {kind:String,backend:String,params:serde_json::Value,coords:Vec<f64>,ms:f64}
impl BackendCache {
    pub(crate) fn attach(&mut self,kind:&str,backend:&str,config:serde_json::Value) {
        static ALL: std::sync::OnceLock<Vec<ExtraTime>>=std::sync::OnceLock::new();
        let rows=ALL.get_or_init(||std::env::var_os("IDEAL_ANCHORS").map_or_else(Vec::new,|p|
            serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()));
        self.extra=rows.iter().filter(|r|r.kind==kind && r.backend==backend && r.params.as_object().unwrap().iter().all(|(k,v)|{
            let actual=&config[k]; actual.get("value").unwrap_or(actual)==v
        })).cloned().collect();
        self.kind=kind.to_string();
    }
}
impl BackendCache {
    // Largest-axis extrapolations must retain the work of every independent
    // request. Some fitted caches clamp their metric fields at the boundary.
    fn work_at(&self,q:&[f64])->Metrics4 {
        let mut work=self.cache.eval(q).m;
        let h=self.bounds[0].1;
        if self.kind=="mega_moe" && q[0]>=8192. {
            let m=q[0];
            work.flops=(6.*7168.*5120.*5.*m) as f32;
            work.bytes=((384.*0.5+1.)*3.*7168.*5120.+5.*m*(3.*7168.+2.*5120.)) as f32;
        } else if matches!(self.kind.as_str(),"flashinfer_attn_rect"|"sparse_shared_kv_mqa_attention"|"fused_block_indexer_decode"|"dsa_paged_mqa_logits_decode"|"candidate_block_max"|"deepselect_topk") {
            let mut edge=q.to_vec();edge[0]=edge[0].min(h);
            let mut factor=q[0]/edge[0];
            if self.kind=="flashinfer_attn_rect" {
                edge[2]=q[2].min(self.bounds[2].1);factor*=q[2]/edge[2];
            }
            work=self.cache.eval(&edge).m;work.scale(factor as f32);
        }
        work
    }

    fn adjust(&self,q:&[f64],anchor:&[f64],raw:&KernelMetrics,peak:f64,mut work:Metrics4)->LeafMetrics{
        let dist=|p:&[f64]|p.iter().zip(q).map(|(a,b)|(a.ln_1p()-b.ln_1p()).abs()).sum::<f64>();
        let mut source=Metrics4::from_sample(raw);
        let max_m=self.extra.iter().map(|x|x.coords[0]).fold(self.bounds[0].1,f64::max);
        let mut nearest=if q[0]>max_m && anchor[0]<max_m {f64::INFINITY}else{dist(anchor)};
        for e in &self.extra {
            if q[0]>max_m && e.coords[0]<max_m{continue;}
            let d=dist(&e.coords);
            if d<nearest {
                nearest=d;source=self.work_at(&e.coords);source.time_ms=e.ms as f32;
            }
        }
        if nearest<1e-12{return LeafMetrics{m:source,..LeafMetrics::ZERO};}
        if !self.contains(q){work=self.work_at(q);}
        if q.len()==1 && q[0]<self.bounds[0].0 {
            work=Metrics4::from_sample(raw);work.scale((q[0]/anchor[0]) as f32);
        }
        let bytes_s=6.943e12;
        let roof=|m:&Metrics4|(f64::from(m.flops)/peak).max(f64::from(m.bytes)/bytes_s);
        let mut ms=f64::from(source.time_ms)*roof(&work)/roof(&source);
        let outside=q.iter().enumerate().any(|(i,v)|{
            let lo=self.extra.iter().fold(self.bounds[i].0,|a,e|a.min(e.coords[i]));
            let hi=self.extra.iter().fold(self.bounds[i].1,|a,e|a.max(e.coords[i]));
            *v<lo || *v>hi
        });
        if outside && q.iter().enumerate().any(|(i,v)| *v>self.bounds[i].1) {
            let df=f64::from(work.flops)-f64::from(source.flops);
            let db=f64::from(work.bytes)-f64::from(source.bytes);
            // No positive marginal FLOP or byte increment can outrun sustained
            // B200 rates, even when the last measured point was faster.
            ms=ms.max(f64::from(source.time_ms)+1000.*(df/peak).max(db/bytes_s));
        }
        assert!(ms.is_finite() && ms>0.,"missing work {:?} {:?} {:?}",self.kind,q,anchor);
        work.time_ms=ms as f32;
        let mut leaf=LeafMetrics::ZERO;leaf.m=work;leaf.coverage=CoverageFlags::ESTIMATED;
        if outside{leaf.coverage |= CoverageFlags::EXTRAPOLATED;}
        leaf
    }
}
