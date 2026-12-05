const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROMIUM_PATH});
  try {
    const page = await browser.newPage({offline: true, viewport: {width: 1600, height: 1000}});
    const errors = [], urls = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", r => urls.push(r.url()));
    await page.goto(pathToFileURL(path.join(__dirname, "charts.html")).href);
    assert.equal(await page.locator("canvas").count(), 3);
    for (const trace of ["agentx", "v31"]) {
      await page.selectOption("#trace", trace);
      for (const k of ["0", "8"]) {
        await page.selectOption("#k", k);
        for (const point of ["100", "85", "140", "knee"]) {
          await page.selectOption("#point", point);
          assert.equal(await page.locator("#rows tr").count(), 6);
        }
      }
    }
    await page.selectOption("#axis", "rows_step");
    await page.selectOption("#metric", "effective_TF");
    assert.equal(await page.evaluate(() => Chart.getChart("curve").scales.x.type), "logarithmic");
    assert.equal(await page.evaluate(() => Chart.getChart("curve").scales.y.type), "logarithmic");
    await page.locator("#bars").scrollIntoViewIfNeeded();
    const [x, y, lx, ly] = await page.evaluate(() => {
      const c = Chart.getChart("bars"), r = c.canvas.getBoundingClientRect();
      const e = c.getDatasetMeta(0).data[0], box = c.legend.legendHitBoxes[0];
      return [r.left+(e.x+e.base)/2, r.top+e.y, r.left+box.left+box.width/2, r.top+box.top+box.height/2];
    });
    await page.mouse.move(x,y);
    await page.waitForFunction(() => Chart.getChart("bars").tooltip.opacity > 0);
    const body = await page.evaluate(() => Chart.getChart("bars").tooltip.body);
    assert.equal(body.length, 1);
    assert.match(body[0].lines.join(" "), /GPU·ms\/token.*%.*请求\/步.*行\/步.*_c/);
    await page.mouse.click(lx,ly);
    await page.waitForFunction(() => !Chart.getChart("bars").isDatasetVisible(0));
    await page.mouse.click(lx,ly);
    await page.waitForFunction(() => Chart.getChart("bars").isDatasetVisible(0));
    assert.deepEqual(errors, []);
    assert(urls.every(u => u.startsWith("file:")));
    console.log("Offline selectors, logarithmic axes, item tooltip and clickable legend passed.");
  } finally { await browser.close(); }
})().catch(e => {console.error(e); process.exitCode=1;});
