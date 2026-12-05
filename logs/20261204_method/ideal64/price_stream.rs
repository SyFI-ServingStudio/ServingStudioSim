// Called only after the ordinary timing-predict builder has fitted the EP1
// caches. The source step carries geometry and the overlap with the window.
fn price_stream(model: &dyn SpeculativeUnifiedModel, k: u32, input: &Path, out: &Path) -> Result<usize> {
    use std::io::{BufRead,Read};
    use crate::timing::LeafMetrics;
    let mut rd = std::io::BufReader::with_capacity(1<<20,zstd::stream::read::Decoder::new(fs::File::open(input)?)?);
    ensure!(model.gpus_per_replica()==1 && model.num_attn_dp_groups()==1,"expected one physical GPU");
    fs::create_dir_all(out)?;
    let manifest = CostManifestDoc::single("iter",model.cost_log_manifest());
    fs::write(out.join("manifest.json"),serde_json::to_vec(&manifest)?)?;
    let mut sums: Vec<[f64;3]>=Vec::new();
    let mut step = SpeculativeArchInput{draft_tokens:k,groups:vec![SpeculativeArchGroupInput::default()],tokens_per_source_rank:vec![]};
    let (mut slots, mut scratch)=(Vec::<LeafMetrics>::new(), Vec::new());
    let mut last=Vec::<u32>::new();
    let mut bytes=Vec::new();
    let mut nsteps=0usize;
    let (mut weight,mut nreq,mut nrow,mut mixed,mut committed_kv,mut draft_kv,mut total_ms,mut peak_kv)=(0.,0.,0.,0.,0.,0.,0.,0u64);
    let mut min_req=u32::MAX;
    let mut max_req=0;
    let mut max_row=0;
    let mut geometry=[0f64;4];
    let mut previous=vec![];
    let mut basis=std::collections::BTreeMap::<u32,f64>::new();
    let copies=std::env::var("IDEAL_COPIES").ok().map(|x|x.parse::<usize>().unwrap());
    let stride=std::env::var("IDEAL_STRIDE").ok().map(|x|x.parse::<usize>().unwrap()).unwrap_or(1);
    let mut output_scale=0.;
    let mut base_reqs=0.;
    let mut nread=0;
    // Scan only: the largest step's rows, so the caller sets the grid bound
    // (max_batch_tokens) to cover every replayed step before pricing.
    if std::env::var_os("IDEAL_SCAN_ONLY").is_some(){
        let mut max_rows=0u64;
        while !rd.fill_buf()?.is_empty(){
            let mut head=[0u8;12];rd.read_exact(&mut head)?;
            let n=u32::from_le_bytes(head[8..].try_into()?) as usize;
            bytes.resize(n*4,0);rd.read_exact(&mut bytes)?;
            last.resize(n,0);
            for (a,b) in last.iter_mut().zip(bytes.chunks_exact(4)){*a=a.wrapping_add(u32::from_le_bytes(b.try_into()?));}
            nread+=1;
            if (nread-1)%stride!=0{continue}
            let target=copies.unwrap_or(1)*n;
            let rows:u64=(0..target).map(|j|u64::from((last[j%n]>>24)&127)).sum();
            max_rows=max_rows.max(rows);
        }
        fs::write(out.join("scan.json"),serde_json::to_vec(&serde_json::json!({"max_rows":max_rows,"read":nread}))?)?;
        return Ok(0);
    }
    while !rd.fill_buf()?.is_empty(){
        let mut head=[0u8;12];rd.read_exact(&mut head)?;
        let w=f64::from_le_bytes(head[..8].try_into()?);
        let n=u32::from_le_bytes(head[8..].try_into()?) as usize;
        bytes.resize(n*4,0);rd.read_exact(&mut bytes)?;
        last.resize(n,0);
        for (a,b) in last.iter_mut().zip(bytes.chunks_exact(4)){*a=a.wrapping_add(u32::from_le_bytes(b.try_into()?));}
        nread+=1;
        if (nread-1)%stride!=0{continue}
        let target=copies.unwrap_or(1)*n;
        let g=&mut step.groups[0];
        g.clear();
        let mut geom=[0u64;4];
        let mut kv=0u64;
        let mut dk=0u64;
        // Cyclic tiling preserves contiguous copies of the actual request list.
        // Rotate the partial last copy over time in synthetic sweeps.
        let offset=0;
        for j in 0..target{
            let v=last[(j+offset)%n];
            let q=(v>>24)&127;
            let end=v&0xffffff;
            let p=end-q;
            let pre=v>>31!=0;
            g.batch_tokens+=q;
            let uq=u64::from(q);
            let up=u64::from(p);
            let u=uq.min(2048u64.saturating_sub(up));
            geom[0]+=uq; geom[1]+=if pre {1} else {uq};
            geom[2]+=u*up+u*(u+1)/2+(uq-u)*2048;
            geom[3]+=uq*up+uq*(uq+1)/2;
            kv+=u64::from(end);dk+=u64::from(end.min(32768));
            if pre{
                g.prefill_tokens+=q;g.prefill_chunk_pairs.push((p,q));
            }else{
                g.decode_tokens+=q;g.decode_requests.push(SpeculativeDecodeInput{kv_len:end,query_len:q,committed_rows:q});
                g.total_kv_len+=p;
            }
        }
        let agg=model.eval_speculative_iter(&step,&mut slots,&mut scratch);
        ensure!(agg.m.time_ms.is_finite() && agg.m.time_ms>0. && agg.coverage.bits()&6==0,"invalid single GPU price");
        sums.resize(slots.len(),[0.;3]);
        for (s,l) in sums.iter_mut().zip(&slots){
            let t=w*f64::from(l.m.time_ms);s[0]+=t;
            if l.coverage.bits()&8!=0{s[1]+=t;}
            if l.coverage.bits()&1!=0{s[2]+=t;}
        }
        let g=&step.groups[0];
        nsteps+=1;weight+=w;nreq+=w*target as f64;nrow+=w*f64::from(g.batch_tokens);
        base_reqs+=w*n as f64;
        output_scale+=w*(target as f64/n as f64);
        if g.prefill_tokens>0 && g.decode_tokens>0{mixed+=w;}
        for (v,a) in geometry.iter_mut().zip(geom){*v+=w*a as f64;}
        *basis.entry(g.batch_tokens).or_default()+=w;
        min_req=min_req.min(target as u32);max_req=max_req.max(target as u32);max_row=max_row.max(g.batch_tokens);
        committed_kv+=w*kv as f64;draft_kv+=w*dk as f64;peak_kv=peak_kv.max(kv);
        total_ms+=w*f64::from(agg.m.time_ms);
        if previous.is_empty(){previous=serde_json::to_vec(&serde_json::json!({"prefill":g.prefill_chunk_pairs,"first_decode":g.decode_requests.iter().take(3).map(|r|(r.kv_len,r.query_len)).collect::<Vec<_>>()}))?;}
    }
    fs::write(out.join("usage.json"),serde_json::to_vec(&serde_json::json!({
        "nsteps":nsteps,"read":nread,"weight":weight,"sum_req":nreq,"sum_rows":nrow,"mixed":mixed,
        "sum_kv_tokens":committed_kv,"sum_draft_tokens":draft_kv,"peak_kv_tokens":peak_kv,
        "min_req":min_req,"max_req":max_req,"max_rows":max_row,"geo":geometry,"total_ms":total_ms,"slot_ms":sums,
        "rows_hist":basis,"base_req_sum":base_reqs,"output_scale_sum":output_scale
    }))?)?;
    Ok(nsteps)
}
