const {chromium}=require('/raid/kanzhu/ServingStudio/ServingStudioUI/app/node_modules/playwright');
const {pathToFileURL}=require('url');
(async()=>{
 const b=await chromium.launch({headless:true,executablePath:process.env.STUDY_CHROMIUM,args:['--no-sandbox']});
 const page=await b.newPage({viewport:{width:1280,height:1000}}),errors=[],external=[];
 page.on('pageerror',e=>errors.push(e.message));
 page.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 await page.goto(pathToFileURL(process.argv[2]).href);
 await page.waitForFunction(()=>Chart.getChart('through')?.data.datasets.length>0);
 await page.locator('#depth button').last().click();
 await page.locator('#tr button').last().click();
 await page.locator('#metric button').nth(1).click();
 await page.locator('#depth button').first().click();
 const c=await page.locator('#through').boundingBox();
 const pos=await page.evaluate(()=>{const p=Chart.getChart('through').legend.legendHitBoxes[0];return [p.left+p.width/2,p.top+p.height/2]});
 await page.mouse.click(c.x+pos[0],c.y+pos[1]);
 await page.waitForFunction(()=>!Chart.getChart('through').isDatasetVisible(0));
 await page.mouse.click(c.x+pos[0],c.y+pos[1]);
 await page.waitForFunction(()=>Chart.getChart('through').isDatasetVisible(0));
 await page.waitForTimeout(150);
 const pt=await page.evaluate(()=>{const ch=Chart.getChart('through'),p=ch.getDatasetMeta(0).data[Math.floor(ch.getDatasetMeta(0).data.length/2)],box=ch.canvas.getBoundingClientRect();return [box.left+p.x,box.top+p.y]});
 await page.mouse.move(pt[0],pt[1]);await page.waitForFunction(()=>Chart.getChart('through').tooltip.getActiveElements().length>0);
 for (const button of ['#costmet button:last-child','#rstat button:last-child','#pstat button:last-child']) {
   await page.locator(button).click();
 }
 for (const id of ['cross','cost','parts','rankwait','ttft','pref']) {
   const chart=page.locator('#'+id); if(!await chart.isVisible())continue;
   await chart.scrollIntoViewIfNeeded();
   const legend=await page.evaluate(id=>{const c=Chart.getChart(id),i=c.data.datasets.findIndex(s=>s.data.length);
      if(i<0)return null;
      const p=c.legend.legendHitBoxes[i],b=c.canvas.getBoundingClientRect();return [b.left+p.left+p.width/2,b.top+p.top+p.height/2,i]},id);
   if(!legend)continue;
   await page.mouse.click(legend[0],legend[1]);
   await page.waitForFunction(([id,i])=>!Chart.getChart(id).isDatasetVisible(i),[id,legend[2]]);
   await page.mouse.click(legend[0],legend[1]);
   await page.waitForFunction(([id,i])=>Chart.getChart(id).isDatasetVisible(i),[id,legend[2]]);
   const target=await page.evaluate(([id,i])=>{const c=Chart.getChart(id),points=c.getDatasetMeta(i).data;
      const p=points.find(p=>!p.skip),b=c.canvas.getBoundingClientRect();return p?[b.left+p.x,b.top+p.y]:null},[id,legend[2]]);
   if(target){await page.mouse.move(...target);await page.waitForFunction(id=>Chart.getChart(id).tooltip.getActiveElements().length>0,id);}
 }
 if(errors.length||external.length)throw Error([...errors,...external].join('\n'));
 console.log('Offline rendering, metric/depth/trace controls, tooltip and clickable legend passed.');
 await b.close();
})().catch(e=>{console.error(e);process.exit(1)});
