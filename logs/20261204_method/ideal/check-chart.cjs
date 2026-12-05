const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.CHROMIUM_PATH && { executablePath: process.env.CHROMIUM_PATH }),
  });
  try {
    const context = await browser.newContext({ offline: true, viewport: { width: 1450, height: 950 } });
    const page = await context.newPage();
    const errors = [],
      requests = [];
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("request", (req) => requests.push(req.url()));
    await page.goto(pathToFileURL(path.join(__dirname, "charts.html")).href);
    if (!process.argv.includes("--decode-only")) {
      for (const trace of ["agentx", "v31"]) {
        await page.selectOption("#trace", trace);
        const labels = await page.locator(".panel h2").allTextContents();
        assert(labels.some((t) => t.includes("1 秒")) && labels.some((t) => t.includes("饱和")));
      }
    }
    await page.getByRole("button", { name: "Decode" }).click();
    await page.selectOption("#speed", "120");
    await page.selectOption("#metric", "tf");
    const bar = await page.evaluate(() => {
      const c = Chart.getChart(document.querySelector("canvas"));
      const e = c.getDatasetMeta(0).data[0],
        r = c.canvas.getBoundingClientRect();
      return { x: r.left + (e.x + e.base) / 2, y: r.top + e.y, ideal: c.data.labels[0] };
    });
    assert.match(bar.ideal, /理想/);
    await page.mouse.move(bar.x, bar.y);
    await page.waitForFunction(() => Chart.getChart(document.querySelector("canvas")).tooltip.opacity > 0);
    const tip = await page.evaluate(() => ({
      body: Chart.getChart(document.querySelector("canvas")).tooltip.body,
    }));
    assert.equal(tip.body.length, 1);
    assert.match(tip.body[0].lines.join(""), /TFLOPS\/GPU.*%/);
    const legend = await page.evaluate(() => {
      const c = Chart.getChart(document.querySelector("canvas")),
        i = c.legend.legendHitBoxes[0],
        r = c.canvas.getBoundingClientRect();
      return [r.left + i.left + i.width / 2, r.top + i.top + i.height / 2];
    });
    await page.mouse.click(...legend);
    await page.waitForFunction(() => !Chart.getChart(document.querySelector("canvas")).isDatasetVisible(0));
    await page.mouse.click(...legend);
    await page.selectOption("#cohort", "full");
    await page.selectOption("#depth", "0");
    await page.selectOption("#speed", "140");
    assert.equal(await page.locator("canvas").count(), 0);
    assert.match(await page.locator(".empty").textContent(), /没有达到/);
    await page.selectOption("#speed", "knee");
    assert.equal(await page.locator("canvas").count(), 1);
    assert.deepEqual(errors, []);
    assert(requests.every((url) => url.startsWith("file:")));
    console.log(
      "Offline load, one-block tooltip, reversible legend, selectors, attainable and unavailable points passed.",
    );
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
