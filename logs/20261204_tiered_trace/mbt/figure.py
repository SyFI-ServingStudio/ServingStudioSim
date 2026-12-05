"""Standalone chart of the 114 scheduler points with searchable load and metrics."""
from pathlib import Path
import csv,json
p=Path(__file__).resolve().parent
rows=[]
for r in csv.DictReader((p/'metrics.csv').open()):
    keys=['concurrency','dram_GB_gpu','ssd_TB_node','mbt','srpt','output_tps','method_req_s_gpu','method_user_tps',
          'method_ttft_p90_ms','method_input_output_tps','iter_p90_ms','prefill_max_minus_mean_ms_mean','prefill_ranks_mean_when_prefilling',
          'token_proxy_mfu_pct','requests_over_pool_capacity']
    rows.append([r['trace'],r['layout'],*[float(r[k]) for k in keys],r['stop_reason']])
bundle=Path('../ServingStudioUI/app/node_modules/echarts/dist/echarts.min.js').read_text()
html="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniMax-M4 · 每用户速度、吞吐与 prefill 失衡</title><style>
*{box-sizing:border-box}body{margin:0;background:#fafafa;color:#15242c;font:16px/1.45 Inter,Arial,sans-serif}main{max-width:80rem;margin:auto;padding:2rem clamp(1rem,4vw,3rem)}h1{font-size:1.75rem}h2{font-size:1.2rem}section{border-top:1px solid #aebbbf;margin-top:1.6rem}header{display:flex;flex-wrap:wrap;gap:.8rem;align-items:center}button{cursor:pointer;border:1px solid #95a5a9;color:#18343b;background:white;padding:.28rem .5rem}button[aria-pressed=true]{background:#213d46;color:white}article{height:420px;width:100%}a{color:#235966}</style>
<main><h1>MiniMax-M4 共置推理的批量预算与 SRPT</h1><p>每点为同一 trace 和布局下的一组预算、缓存和调度设置。外部比较采用第 60–180 分钟内完成的请求。半透明点触发过载判据或出现单池无法容纳的请求。悬停查阅配置和数值，点击图例可隐藏布局。</p>
<section data-t="agentx"><header><h2>AgentX</h2></header><article></article></section>
<section data-t="v31"><header><h2>TraceLab v3.1</h2></header><article></article></section>
<p><a href="metrics.csv">114 个逐点结果</a> · <a href="method_frontier.csv">吞吐、速度和 TTFT 非支配点</a> · <a href="../frontier.html">缓存容量前沿</a></p></main>
<script>__BUNDLE__</script><script>
const rows=__DATA__;const layouts={owner_g8:'DPA-TPW g8',owner_g4:'DPA-TPW g4',dp8:'DP8',tp8:'TP8'};
for (const sec of document.querySelectorAll('section')) {
 const trace=sec.dataset.t, subset=rows.filter(r=>r[0]===trace), head=sec.querySelector('header');
 const chart=echarts.init(sec.querySelector('article'),null,{renderer:'svg'});let load=0,mode='rate';
 function buttons(items,active,cb){const span=document.createElement('span');head.append(span);const btn=[];
 for(const [v,text] of items){const b=document.createElement('button');span.append(b);btn.push(b);b.textContent=text;b.setAttribute('aria-pressed',v===active);b.onclick=()=>{btn.forEach(x=>x.setAttribute('aria-pressed',x===b));cb(v);};}}
 buttons([[0,'全部'],...[...new Set(subset.map(r=>r[2]))].sort((a,b)=>a-b).map(c=>[c,'c'+c])],0,v=>{load=v;draw()});
 buttons([['rate','req/s'],['tokens','逻辑 tok/s'],['lat','TTFT p90'],['skew','prefill 失衡']],mode,v=>{mode=v;draw()});
 function draw(){
 const y={rate:[8,'每卡完成 req/s'],tokens:[11,'每卡逻辑 tok/s'],lat:[10,'TTFT p90（s）'],skew:[13,'最慢 rank 减均值（ms）']}[mode];
 const xy=r=>[mode==='skew'?r[5]:r[9],r[y[0]]/(mode==='lat'?1000:1)];
 const series=Object.entries(layouts).map(([l,n],i)=>{
 const points=new Map();for(const r of subset.filter(r=>(!load||r[2]===load)&&r[1]===l)){const v=xy(r),k=v.join('/');if(!points.has(k))points.set(k,[]);points.get(k).push(r);}
 return {type:'scatter',name:n,symbolSize:11,itemStyle:{color:['#006d78','#b55723','#6150a4','#357646'][i]},data:[...points.values()].map(g=>({value:xy(g[0]),group:g,symbol:g.some(r=>r[6])?'diamond':'circle',itemStyle:{opacity:g.every(r=>r[17]||r[16])?.3:.88}}))}});
 chart.setOption({animation:false,legend:{top:8},grid:{left:90,right:35,top:54,bottom:70},xAxis:{type:'value',name:mode==='skew'?'每个 attention 分区的 token 预算':'每用户速度（tok/s）',nameLocation:'middle',nameGap:40},
 yAxis:{type:mode==='lat'?'log':'value',name:y[1]},tooltip:{trigger:'item',confine:true,formatter:o=>o.data.group.map(r=>'<b>'+layouts[r[1]]+' · c'+r[2]+'</b> · mbt '+r[5]+' · SRPT '+(r[6]?'开':'关')+'<br>DRAM '+r[3]+' GB/卡 · SSD '+r[4]+' TB/节点<br>'+r[7].toFixed(1)+' 输出 tok/s/卡 · '+r[8].toFixed(4)+' req/s/卡 · '+r[9].toFixed(1)+' tok/s/用户<br>TTFT p90 '+(r[10]/1000).toFixed(2)+' s · 迭代 p90 '+r[12].toFixed(1)+' ms<br>prefill rank 数 '+r[14].toFixed(2)+' · 时间差 '+r[13].toFixed(1)+' ms · MFU 代理 '+r[15].toFixed(1)+'%'+(r[17]?'<br>'+r[17]:'')+(r[16]?'<br>'+r[16]+' 个请求超过单池容量':'')).join('<br>')},series},true);
 }draw();new ResizeObserver(()=>chart.resize()).observe(sec);}
</script></html>"""
(p/'scheduler.html').write_text(html.replace('__BUNDLE__',bundle).replace('__DATA__',json.dumps(rows,separators=(',',':'))))
