const {chromium}=require('playwright'),{pathToFileURL}=require('node:url'),path=require('node:path');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.STUDY_CHROMIUM,headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({offline:true});const errors=[],net=[];
 page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(/^https?:/.test(r.url()))net.push(r.url())});
 await page.goto(pathToFileURL(path.join(__dirname,'charts.html')).href);
 for(const id of ['lat','cost','kv','tail','shape','budget']){
   const ok=await page.evaluate(id=>{const c=Chart.getChart(id);return c?.data.datasets.some(s=>s.data.length>0)&&c.width>0},id);if(!ok)throw Error(id);
 }
 for(const k of ['trace','stat','op','tier','variant'])await page.locator('#'+k+' button').last().click();
 await page.locator('#layout').selectOption('dp8');
 const loc=page.locator('#lat');await loc.scrollIntoViewIfNeeded();const {x,y}=await loc.boundingBox();
 const pt=await page.evaluate(()=>{const c=Chart.getChart('lat'),h=c.legend.legendHitBoxes[0];return [h.left+h.width/2,h.top+h.height/2,c.legend.legendItems[0].datasetIndex]});
 await page.mouse.click(x+pt[0],y+pt[1]);await page.waitForFunction(i=>!Chart.getChart('lat').isDatasetVisible(i),pt[2],{timeout:2500});
 await page.mouse.click(x+pt[0],y+pt[1]);
 const p=await page.evaluate(()=>{const c=Chart.getChart('lat'),e=c.getDatasetMeta(0).data[3];return [e.x,e.y]});
 await page.mouse.move(x+p[0],y+p[1]);await page.waitForTimeout(100);
 if(!await page.evaluate(()=>Chart.getChart('lat').tooltip.getActiveElements().length))throw Error('hover');
 if(errors.length||net.length)throw Error([...errors,...net].join('\n'));await browser.close();console.log('6 charts, offline requests, metric switches, selector, legend and hover passed');
})().catch(e=>{console.error(e);process.exit(1)});
