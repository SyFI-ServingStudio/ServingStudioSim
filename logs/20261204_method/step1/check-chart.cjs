const {chromium}=require('playwright'),{pathToFileURL}=require('node:url'),path=require('node:path');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.STUDY_CHROMIUM,headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({offline:true});const errors=[],net=[];
 page.on('pageerror',e=>errors.push(String(e)));page.on('request',r=>{if(/^https?:/.test(r.url()))net.push(r.url())});
 await page.goto(pathToFileURL(path.join(__dirname,'charts.html')).href);
 for(const id of ['lat','cost','kv','tail','shape','budget','fixed','ideal','budgetLoads']){
   const ok=await page.evaluate(id=>{const c=Chart.getChart(id);return c?.data.datasets.some(s=>s.data.length>0)&&c.width>0},id);if(!ok)throw Error(id);
 }
 for(const k of ['trace','stat','op','tier','variant','fixedPoint','idealGroup','budgetLatency'])await page.locator('#'+k+' button').last().click();
 await page.locator('#layout').selectOption('dp8');await page.locator('#budgetLayout').selectOption('pp8_even');
 const loc=page.locator('#lat');await loc.scrollIntoViewIfNeeded();const {x,y}=await loc.boundingBox();
 const pt=await page.evaluate(()=>{const c=Chart.getChart('lat'),h=c.legend.legendHitBoxes[0];return [h.left+h.width/2,h.top+h.height/2,c.legend.legendItems[0].datasetIndex]});
 await page.mouse.click(x+pt[0],y+pt[1]);await page.waitForFunction(i=>!Chart.getChart('lat').isDatasetVisible(i),pt[2],{timeout:2500});
 await page.mouse.click(x+pt[0],y+pt[1]);
 const p=await page.evaluate(()=>{const c=Chart.getChart('lat'),e=c.getDatasetMeta(0).data[3];return [e.x,e.y]});
 await page.mouse.move(x+p[0],y+p[1]);await page.waitForTimeout(100);
 if(!await page.evaluate(()=>Chart.getChart('lat').tooltip.getActiveElements().length))throw Error('hover');
 for(const id of ['fixed','ideal','budgetLoads']){
   const canvas=page.locator('#'+id);await canvas.scrollIntoViewIfNeeded();
   const box=await canvas.boundingBox();
   const meta=await page.evaluate(id=>{
      const c=Chart.getChart(id),index=c.data.datasets.findIndex(d=>d.data.some(v=>v&&((v.y??v)>0||v.x>0)));
      const h=c.legend.legendHitBoxes[c.legend.legendItems.findIndex(x=>x.datasetIndex===index)];
      const chosen=c.getDatasetMeta(index).data.find((e,i)=>!e.skip&&c.data.datasets[index].data[i]!=null);
      const pt=chosen.getCenterPoint();
      return {index,l:[h.left+h.width/2,h.top+h.height/2],pt:[pt.x,pt.y]};
   },id);
   await page.mouse.click(box.x+meta.l[0],box.y+meta.l[1]);
   await page.waitForFunction(([id,i])=>!Chart.getChart(id).isDatasetVisible(i),[id,meta.index]);
   await page.mouse.click(box.x+meta.l[0],box.y+meta.l[1]);
   await page.waitForFunction(([id,i])=>Chart.getChart(id).isDatasetVisible(i),[id,meta.index]);
   const fresh=await page.evaluate(([id,i])=>{
      const c=Chart.getChart(id),d=c.data.datasets[i],m=c.getDatasetMeta(i);
      const item=m.data.find((e,j)=>!e.skip&&(typeof d.data[j]==='number'?d.data[j]>0:d.data[j]?.y>0));
      const pt=item.getCenterPoint();return [pt.x,pt.y];
   },[id,meta.index]);
   await page.mouse.move(box.x+fresh[0],box.y+fresh[1]);
   try{await page.waitForFunction(id=>Chart.getChart(id).tooltip.getActiveElements().length>0,id,{timeout:3000});}
   catch(e){throw Error(id+' hover '+JSON.stringify({box,meta,fresh,errors})+' '+e)}
 }
 if(errors.length||net.length)throw Error([...errors,...net].join('\n'));await browser.close();console.log('9 charts, offline requests, metric switches, selector, legend and hover passed');
})().catch(e=>{console.error(e);process.exit(1)});
