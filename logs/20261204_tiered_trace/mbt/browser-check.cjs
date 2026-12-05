const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url'),path=require('node:path');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.STUDY_CHROMIUM});
 const page=await browser.newPage();const errors=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.goto(pathToFileURL(path.join(__dirname,'scheduler.html')).href);
 for(const region of await page.locator('section').all()){
   await region.locator('svg').waitFor();
   await region.getByRole('button',{name:'prefill 失衡'}).click();
   const load=region.getByRole('button',{name:/^c\d+$/}).last();const c=Number((await load.textContent()).slice(1));await load.click();
   const ok=await region.locator('article').evaluate((el,c)=>{
     const chart=echarts.getInstanceByDom(el),o=chart.getOption();
     chart.dispatchAction({type:'legendUnSelect',name:'DP8'});
     const pts=o.series.flatMap(s=>s.data.flatMap(p=>p.group));
     return o.xAxis[0].name.includes('预算')&&pts.length===19&&pts.every(p=>p[2]===c)&&!chart.getOption().legend[0].selected.DP8
   },c);
   if(!ok)throw Error('scheduler controls or point count failed');
 }
 if(errors.length)throw Error(errors.join('\n'));await browser.close();
 console.log('Both scheduler charts render with all 19 points per load and working toggles and legends.');
})().catch(e=>{console.error(e);process.exitCode=1});
