const { chromium } = require('playwright');
const { pathToFileURL } = require('node:url');
const path = require('node:path');
(async () => {
  const browser = await chromium.launch({executablePath: process.env.STUDY_CHROMIUM, headless: true});
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  await page.goto(pathToFileURL(path.join(__dirname,'frontier.html')).href);
  const sections=page.locator('section');
  for (const section of await sections.all()) {
    await section.locator('.graph svg').waitFor();
    const p50=section.getByRole('button',{name:'p50',exact:true});
    await p50.click();
    const chart=section.locator('.graph');
    const metric=await chart.evaluate(el=>echarts.getInstanceByDom(el).getOption().yAxis[0].name);
    if (!metric.includes('p50')) throw Error(metric);
    const button=section.getByRole('button',{name:/^c[0-9]+$/}).last();
    const load=Number((await button.textContent()).slice(1));
    await button.click();
    const [valid,count]=await chart.evaluate((el,c)=>{
      const points=echarts.getInstanceByDom(el).getOption().series.filter(s=>s.type==='scatter').flatMap(s=>s.data.flatMap(p=>p.group));
      return [points.every(r=>r[2]===c),points.length]
    },load);
    if (!valid || !count) throw Error('load filter mismatch');
  }
  if(errors.length)throw Error(errors.join('\n'));
  console.log('Both trace charts render offline and respond to latency and load controls.');
  await browser.close();
})().catch(e=>{console.error(e);process.exitCode=1});
