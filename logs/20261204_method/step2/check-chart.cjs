const {chromium}=require('playwright'),{pathToFileURL}=require('node:url'),path=require('node:path');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.STUDY_CHROMIUM,headless:true});
 const page=await browser.newPage({offline:true});const errors=[],net=[];
 page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(/^https?:/.test(r.url()))net.push(r.url())});
 await page.goto(pathToFileURL(path.join(__dirname,'charts.html')).href);
 for(const id of ['through','money','step','lat','cap','experts']){
   const ok=await page.evaluate(id=>{const c=Chart.getChart(id);return c?.data.datasets.some(s=>s.data.length>0)&&c.width>0},id);if(!ok)throw Error(id);
 }
 await page.locator('#trace button').last().click();await page.locator('#cohort button').last().click();
 await page.locator('#cost button').last().click();await page.locator('#depth button').first().click();
 const loc=page.locator('#through');await loc.scrollIntoViewIfNeeded();
 const {x,y}=await loc.boundingBox();
 const pt=await page.evaluate(()=>{let c=Chart.getChart('through');const p=c.legend.legendHitBoxes[0];return [p.left+p.width/2,p.top+p.height/2]});
 await page.mouse.click(x+pt[0],y+pt[1]);await page.waitForFunction(()=>!Chart.getChart('through').isDatasetVisible(0),{},{timeout:2500});
 await page.mouse.click(x+pt[0],y+pt[1]);
 await page.waitForFunction(()=>Chart.getChart('through').isDatasetVisible(0));
 const p=await page.evaluate(()=>{let c=Chart.getChart('through');const e=c.getDatasetMeta(0).data[0];return [e.x,e.y]});
 await page.mouse.move(x+p[0],y+p[1]);await page.waitForTimeout(100);
 if(!await page.evaluate(()=>Chart.getChart('through').tooltip.getActiveElements().length))throw Error('hover');
 if(errors.length||net.length)throw Error([...errors,...net].join('\n'));await browser.close();console.log('Offline chart rendering, cohort/metric switches, legend toggle and point hover verified.');
})().catch(e=>{console.error(e);process.exit(1)});
