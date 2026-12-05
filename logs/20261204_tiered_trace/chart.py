"""Write an offline ECharts figure from the audited measurements and frontiers."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
rows=[]
with (ROOT/'metrics.csv').open() as f:
    for r in csv.DictReader(f):
        if r['layout']=='dp8':
            continue
        rows.append([r['trace'],r['layout'],int(r['concurrency']),int(r['dram_GB_gpu']),int(r['ssd_TB_node']),
                     float(r['output_tps']),float(r['ttft_p50_ms'])/1000,float(r['ttft_p90_ms'])/1000,
                     float(r['total_processed_tps']),float(r['decode_batch_p50']),r['stop_reason']])
bundle=Path('../ServingStudioUI/app/node_modules/echarts/dist/echarts.min.js').read_text()
template="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MiniMax-M4 · 输出吞吐与首 token 延迟</title><style>
*{box-sizing:border-box}body{margin:0;color:#16242c;background:#fafafa;font:16px/1.5 Inter,Arial,sans-serif}
main{max-width:80rem;margin:auto;padding:2rem clamp(1rem,4vw,3rem)}h1{font-size:1.8rem;margin:0}h2{font-size:1.3rem}
section{border-top:1px solid #bbc7ca;margin-top:1.7rem}.graph{width:100%;height:430px}header{display:flex;align-items:center;gap:1em;flex-wrap:wrap}
button{border:1px solid #92a3a9;background:white;color:#263942;padding:.3rem .6rem;cursor:pointer}button[aria-pressed=true]{background:#1c3642;color:white}
a{color:#225a73}p{max-width:80rem}header div{display:inline-flex;align-items:center;gap:3px}</style>
<main><h1>MiniMax-M4 的输出吞吐与首 token 延迟</h1>
<p>每个点代表一组八卡模拟。向右表示每卡生成更多 token，向下表示首 token 等待更短。折线连接通过过载检查的非支配点，半透明圆点表示达到停止条件的配置。悬停可查同一位置的容量组合，点击图例可隐藏系列。</p>
<section data-trace="agentx"><header><h2>AgentX</h2></header><div class="graph"></div></section>
<section data-trace="v31"><header><h2>TraceLab v3.1</h2></header><div class="graph"></div></section>
<p><a href="cells.csv">逐格 CSV</a> · <a href="frontier.csv">完整前沿</a> · <a href="best.csv">各档最高输出配置</a></p></main>
<script>__BUNDLE__</script><script>
const rows=__DATA__,names={tp8:'TP8',owner_g8:'DPA-TPW g8',owner_g4:'DPA-TPW g4'},colors=['#007582','#d0722d','#6754a4'];
function choose(bar,items,initial,fn){
 const buttons=items.map(([value,text])=>{const b=document.createElement('button');b.textContent=text;b.setAttribute('aria-pressed',String(value===initial));bar.append(b);
 b.onclick=()=>{buttons.forEach(x=>x.setAttribute('aria-pressed',String(x===b)));fn(value)};return b});
}
for(const section of document.querySelectorAll('section')){
 const trace=section.dataset.trace, subset=rows.filter(r=>r[0]===trace), head=section.querySelector('header');
 let conc=0,q=7;
 const loads=document.createElement('div'),quant=document.createElement('div');head.append(loads,quant);
 const chart=echarts.init(section.querySelector('.graph'),null,{renderer:'svg'});
 function draw(){
  const cur=subset.filter(r=>!conc||r[2]===conc), good=cur.filter(r=>!r[10]);
  const frontier=good.filter(r=>!good.some(a=>a[5]>=r[5]&&a[q]<=r[q]&&(a[5]>r[5]||a[q]<r[q]))).sort((a,b)=>a[5]-b[5]);
  const series=Object.entries(names).map(([key,name],i)=>{
   const pts=new Map();for(const r of cur.filter(r=>r[1]===key)){const k=[r[5],r[q]].join(':');if(!pts.has(k))pts.set(k,[]);pts.get(k).push(r)}
   return {name,type:'scatter',symbolSize:9,z:3,itemStyle:{color:colors[i]},data:[...pts.values()].map(group=>({value:[group[0][5],group[0][q]],group,itemStyle:{opacity:group.every(r=>r[10])?.27:.86}}))}
  });
  series.push({name:'可用前沿',type:'line',symbol:'none',z:1,lineStyle:{color:'#344349',width:1.6},itemStyle:{color:'#344349'},data:frontier.map(r=>[r[5],r[q]]),tooltip:{show:false}});
  chart.setOption({animation:false,legend:{top:8},grid:{left:82,right:28,top:52,bottom:67},
   xAxis:{type:'value',name:'输出 tok/s/GPU',nameLocation:'middle',nameGap:36},yAxis:{type:'log',name:'TTFT '+(q===7?'p90':'p50')+'（s）',nameGap:12},
   tooltip:{trigger:'item',confine:true,formatter:p=>{const g=p.data.group;if(!g)return '';const r=g[0];return '<b>'+p.seriesName+'</b> · '+r[5].toFixed(2)+' 输出 tok/s/GPU<br>TTFT '+(q===7?'p90':'p50')+' '+r[q].toFixed(3)+' s · 总计 '+r[8].toFixed(1)+' tok/s/GPU<br>'+g.map(x=>'c'+x[2]+' · DRAM '+x[3]+' GB/卡 · SSD '+x[4]+' TB/节点 · decode 批量 p50 '+x[9]+(x[10]?' · '+x[10]:'')).join('<br>')}},series},true);
 }
 choose(loads,[[0,'全部并发'],...[...new Set(subset.map(r=>r[2]))].sort((a,b)=>a-b).map(c=>[c,'c'+c])],0,v=>{conc=v;draw()});
 choose(quant,[[6,'p50'],[7,'p90']],7,v=>{q=v;draw()});draw();new ResizeObserver(()=>chart.resize()).observe(section);
}
</script></html>"""
(ROOT/'frontier.html').write_text(template.replace('__BUNDLE__',bundle).replace('__DATA__',json.dumps(rows)))
