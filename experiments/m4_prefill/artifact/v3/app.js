const D = /*DATA*/null;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const charts = {}, state = {};
const fmt = (v, d) => v == null || isNaN(v) ? "—" : v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const visible = el => !!(el && el.offsetParent !== null);

/* ---------- registry: charts render only while visible; tabs re-render on show ---------- */
function reg(id, init, build, isTable) {
  state[id] = Object.assign({}, init);
  charts[id] = { build, table: !!isTable, dirty: true };
  document.querySelectorAll(`.seg[data-for="${id}"]`).forEach(seg => {
    const key = seg.dataset.key;
    seg.querySelectorAll("button").forEach(b => {
      b.setAttribute("aria-pressed", String(String(state[id][key]) === b.dataset.v));
      b.addEventListener("click", () => {
        state[id][key] = b.dataset.v;
        seg.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
        charts[id].dirty = true; render(id);
      });
    });
  });
  render(id);
}
function render(id) {
  const el = document.getElementById(id), c = charts[id];
  if (!el || !c) return;
  if (c.table) { el.innerHTML = c.build(state[id]); c.dirty = false; return; }
  if (!visible(el)) { c.dirty = true; return; }
  if (!c.inst) c.inst = echarts.init(el, null, { renderer: "canvas" });
  else c.inst.resize();
  c.inst.setOption(c.build(state[id]), true);
  c.dirty = false;
}
function renderVisible(force) {
  for (const id in charts) {
    const el = document.getElementById(id);
    if (!charts[id].table && visible(el) && (force || charts[id].dirty || !charts[id].inst)) render(id);
    else if (charts[id].inst && visible(el)) charts[id].inst.resize();
  }
}
window.addEventListener("resize", () => renderVisible(false));
try {
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { for (const id in charts) charts[id].dirty = true; renderVisible(true); });
} catch (e) {}

/* ---------- tabs + hash routing (#tab/sub) ---------- */
const DEF_SUB = { pf: "cmp", dec: "cmp", ker: "h128", meth: "model" };
function showRoute() {
  const [t0, s0] = (location.hash.replace(/^#/, "") || "ov").split("/");
  const tab = document.getElementById("tab-" + t0) ? t0 : "ov";
  document.querySelectorAll("nav.tabs button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  document.querySelectorAll("section.tab").forEach(s => s.hidden = s.id !== "tab-" + tab);
  const nav = document.querySelector(`nav.subtabs[data-tab="${tab}"]`);
  if (nav) {
    const sub = document.getElementById(`${tab}-${s0}`) ? s0 : DEF_SUB[tab];
    nav.querySelectorAll("button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.sub === sub)));
    document.querySelectorAll(`#tab-${tab} > .sub`).forEach(d => d.hidden = d.id !== `${tab}-${sub}`);
  }
  renderVisible(false);
}
document.querySelectorAll("nav.tabs button").forEach(b => b.addEventListener("click", () => { location.hash = b.dataset.tab; }));
document.querySelectorAll("nav.subtabs button").forEach(b => b.addEventListener("click", () => { location.hash = b.parentElement.dataset.tab + "/" + b.dataset.sub; }));
window.addEventListener("hashchange", () => { showRoute(); window.scrollTo({ top: document.querySelector("nav.tabs").offsetTop - 8 }); });

/* ---------- chart helpers (as in the reference artifact) ---------- */
function base(extra) {
  const narrow = window.innerWidth < 560;
  return Object.assign({
    animation: false,
    textStyle: { fontFamily: css("--sans"), color: css("--muted") },
    grid: { left: narrow ? 64 : 80, right: narrow ? 14 : 28, top: 50, bottom: 58 },
    tooltip: { trigger: "item", confine: true, backgroundColor: css("--surface"), borderColor: css("--rule"),
      textStyle: { color: css("--fg"), fontSize: 12 }, extraCssText: "line-height:1.6" },
    legend: { type: "scroll", top: 8, left: 8, right: 8, textStyle: { color: css("--fg"), fontSize: 12 }, itemWidth: 22, itemHeight: 10,
      pageTextStyle: { color: css("--muted") }, pageIconColor: css("--accent"), pageIconInactiveColor: css("--rule") },
  }, extra || {});
}
function ax(type, name, extra) {
  return Object.assign({
    type, name, nameLocation: "middle", nameGap: type === "category" ? 30 : 34,
    nameTextStyle: { color: css("--muted"), fontSize: 12 },
    axisLine: { lineStyle: { color: css("--rule") } }, axisTick: { lineStyle: { color: css("--rule") } },
    axisLabel: { color: css("--muted"), fontSize: 11 },
    splitLine: { lineStyle: { color: css("--grid") } }, minorSplitLine: { lineStyle: { color: css("--grid") } },
  }, type === "log" ? { logBase: 10 } : {}, extra || {});
}
const yax = (type, name, extra) => ax(type, name, Object.assign({ nameGap: 56 }, extra || {}));
function line(name, color, pts, o) {
  o = o || {};
  return {
    name, type: "line", z: o.z || 2,
    data: pts.map(p => ({ value: [p.x, p.y], tip: p.tip, symbol: p.symbol, itemStyle: p.itemStyle })),
    lineStyle: { color, width: o.width || 2, type: o.dash || "solid" }, itemStyle: { color },
    symbol: o.symbol || "circle", symbolSize: o.size || 7, showSymbol: true, connectNulls: false,
    emphasis: { focus: "none" },
    tooltip: { formatter: p => `<b style="color:${color}">${name}</b><br>${p.data.tip || ""}` },
  };
}
const placeholder = txt => base({ legend: { show: false }, xAxis: { show: false }, yAxis: { show: false }, series: [],
  graphic: [{ type: "text", left: "center", top: "middle", style: { text: txt, fill: css("--muted"), font: `500 15px ${css("--sans")}` } }] });

/* ---------- shared prefill vocabulary (data: build_data.py from experiments/m4_prefill/results) ---------- */
const LAYS = ["virtual", "pp2dp4_late_even", "pp4dp2_late_even", "pp1dp8_late_even", "pp8", "pp2dp4", "pp4dp2", "dp8", "owner_g4", "owner_g8", "cp1", "cp2", "cp4", "cp8", "tp8"];
const PTN = { ttft: "TTFT 1 s", sat: "饱和" };
const TRN = { agentx: "AgentX", v31: "TraceLab v3.1" };
const WINN = { agentx: "1–3 h 窗口", v31: "2–4 h 窗口" };
const STY = {
  virtual: ["--fg", { dash: [6, 4], width: 2.5, symbol: "diamond", size: 9 }],
  pp2dp4_late_even: ["--c-h", { symbol: "rect" }], pp4dp2_late_even: ["--c-e", { symbol: "rect" }], pp1dp8_late_even: ["--c-g", { symbol: "rect" }],
  pp8: ["--c-b", {}], pp2dp4: ["--c-h", { dash: "dotted", symbol: "triangle" }], pp4dp2: ["--c-e", { dash: "dotted", symbol: "triangle" }],
  dp8: ["--c-a", {}],
  owner_g4: ["--c-c", {}], owner_g8: ["--c-c", { dash: "dashed", symbol: "rect" }],
  cp1: ["--c-f", {}], cp2: ["--c-f", { dash: "dashed", symbol: "rect" }], cp4: ["--c-f", { dash: "dotted", symbol: "triangle" }], cp8: ["--c-f", { dash: [10, 3, 2, 3], symbol: "diamond" }],
  tp8: ["--c-d", {}],
};
const isBase = lay => lay === "pp2dp4" || lay === "pp4dp2";
const NAMES = Object.fromEntries(D.eff_layouts);
const nameOf = lay => NAMES[lay] || lay;
const effPick = (trace, pt) => D.eff.filter(o => o.trace === trace && o.pt === pt).sort((a, b) => LAYS.indexOf(a.layout) - LAYS.indexOf(b.layout));
const effOf = (trace, lay, pt) => D.eff.find(o => o.trace === trace && o.layout === lay && o.pt === pt);
const opsOf = (trace, lay, pt) => D.ops.find(x => x.trace === trace && x.layout === lay && x.pt === pt) || null;
const rpsOf = (trace, lay, pt) => { const o = opsOf(trace, lay, pt); return o ? o.rps : null; };
const tpsOf = (trace, lay, pt) => { const o = opsOf(trace, lay, pt); return o ? o.tps : null; };
const kindOf = (run, cat) => D.eff_kinds.find(x => x.run === run && x.cat === cat);
const CATS = ["moe", "gemm", "attn", "idx", "other", "comm"];
const CATN = { moe: "MegaMoE", gemm: "GEMM", attn: "attention", idx: "indexer", other: "other", comm: "通信", idle: "idle（R0−R1）", imb: "不均衡（R1−R2）" };
const CATC = { moe: "--c-a", gemm: "--c-c", attn: "--c-f", idx: "--c-d", other: "--c-e", comm: "--c-b", idle: "--c-g", imb: "--c-h" };
const BOUND = { compute: "算力", memory: "访存", "compute/memory": "算力/访存", network: "网络" };
const RUNGN = { obs: "实测", R4a: "R4a（sustained 上限）", R5: "R5（规格峰值）", R6: "R6（必要工作）" };
const TPSN = "实际计算 prefill tok/s（含 miss 重算）";
const cspan = o => o.c_lo === o.c_hi ? `C${o.c_lo}` : `C${o.c_lo}–${o.c_hi}`;
const driftTxt = d => d == null ? "" : `半窗漂移 ${d >= 0 ? "+" : ""}${fmt(d, 1)}%`;
const ruleTxt = o => o.rule === "observed peak" ? `<span style="color:var(--warn)">观测峰</span>：忙碌率 ${fmt(o.busy, 1)}% < 94%，取稳定运行里 req/s 在最高值 2% 以内的最小 C`
  : o.rule === "saturation" ? `饱和点：稳定运行里 req/s 在最高值 2% 以内的最小 C，忙碌率 ${fmt(o.busy, 1)}%` : `TTFT 均值 1 s，在 C${o.c_lo} 与 C${o.c_hi} 之间线性插值（权重 ${fmt(o.w, 2)}）`;
const ptLab = (trace, pt) => `${TRN[trace]} ${PTN[pt]}`;
// one tooltip body for any deployment at an operating point: throughput, TTFT, stability, cost
function opTip(trace, lay, pt) {
  const o = opsOf(trace, lay, pt), e = effOf(trace, lay, pt), iv = rpsOf(trace, "virtual", pt);
  if (!o) return "";
  return `每卡 <b>${fmt(o.rps, 3)}</b> req/s` + (lay !== "virtual" && iv ? `（ideal 的 ${fmt(o.rps / iv * 100, 1)}%）` : "") + ` · ${cspan(o)}` +
    `<br>TTFT 均值 ${fmt(o.mean, 2)} s · p50 / p90 / p99 <b>${fmt(o.p50, 2)} / ${fmt(o.p90, 2)} / ${fmt(o.p99, 1)} s</b>` +
    `<br>实际计算 ${fmt(o.tps, 0)} prefill tok/s（每请求 ${fmt(o.tps / o.rps, 0)} token）` +
    `<br>忙碌率 ${fmt(o.busy, 1)}% · ${driftTxt(o.drift)} · 最老未完成 ${fmt(o.oldest, 0)} s<br>${ruleTxt(o)}` +
    (e ? `<br>Analyzer（C${e.c}，整次运行）：R0 <b>${fmt(e.R0, 1)}</b> · R6 ${fmt(e.R6, 1)} GPU·s/1M` : "");
}

/* ================= 0 overview ================= */
reg("ov_sc", { pt: "ttft", trace: "agentx" }, s => {
  const ser = effPick(s.trace, s.pt).map(e => {
    const o = opsOf(s.trace, e.layout, s.pt), [c, st] = STY[e.layout];
    if (!o) return null;
    const nm = nameOf(e.layout);
    return { name: nm, type: "scatter", symbol: st.symbol || "circle", symbolSize: e.layout === "virtual" ? 16 : 13,
      itemStyle: { color: css(c), opacity: isBase(e.layout) ? 0.6 : 1, borderColor: css("--surface"), borderWidth: 1 },
      label: { show: true, position: "right", formatter: nm, color: css("--fg"), fontSize: 11 },
      labelLayout: { moveOverlap: "shiftY", hideOverlap: false },
      data: [{ value: [o.p50, o.rps] }],
      tooltip: { formatter: () => `<b>${nm}</b> · ${e.ep} · ${ptLab(s.trace, s.pt)}（${WINN[s.trace]}）<br>${opTip(s.trace, e.layout, s.pt)}` } };
  }).filter(Boolean);
  return base({ xAxis: ax("log", "TTFT p50（s，log）"), yAxis: yax("value", "每卡 req/s", { scale: true }), series: ser });
});

const DLAY = { owner_g8: ["owner g8", "--c-c"], owner_g4: ["owner g4", "--c-d"], dp8: ["DP attention（DP=EP）", "--c-a"], tp8: ["TP8 attention", "--c-b"] };
const decTip = (lay, ep, k, d) => `${DLAY[lay][0]} · EP${ep} · k${k} · 并发 ${d.c}<br>每用户 <b>${fmt(d.user, 1)}</b> tok/s · 输出 <b>${fmt(d.out, 1)}</b> tok/s/GPU<br>${fmt(d.rps, 3)} req/s/GPU · ${fmt(d.usd, 3)} 美元/千请求 · 平均 batch ${fmt(d.batch, 1)}<br>${ep === 8 ? "单节点模拟" : "ESTIMATED"} · db7`;
function vline100(ser) {
  if (ser.length) ser[0].markLine = { silent: true, symbol: "none", lineStyle: { color: css("--muted"), type: "dashed", width: 1.2 },
    label: { formatter: "100 tok/s/user", color: css("--muted"), fontSize: 11 }, data: [{ xAxis: 100 }] };
  return ser;
}
reg("ov_dec", { trace: "agentx", k: "8" }, s => {
  const ser = [];
  for (const [ep, dash] of [[8, "solid"], [64, "dashed"]]) for (const lay of Object.keys(DLAY)) {
    const pts = D.decode_db7.filter(d => d.trace === s.trace && d.layout === lay && d.ep === ep && String(d.k) === s.k && d.user != null && d.out).sort((a, b) => a.c - b.c);
    if (!pts.length) continue;
    ser.push(line(`${DLAY[lay][0]} · EP${ep}`, css(DLAY[lay][1]), pts.map(d => ({ x: d.user, y: d.out, tip: decTip(lay, ep, s.k, d) })), { dash, size: ep === 8 ? 7 : 5 }));
  }
  return base({ xAxis: ax("value", "每用户 tok/s（1000 / TPOT p90）", { scale: true }), yAxis: yax("value", "输出 tok/s/GPU"), series: vline100(ser) });
});

/* ================= overview: cost table ================= */
reg("t_cost", {}, () => {
  const GPUH = 8, PROMPT = 197483, OUT = 601, P_IN = 0.80, P_CACHE = 0.05, P_OUT = 3.10;
  const pre = (lay, pt) => { const o = opsOf("v31", lay, pt); return { o, usd: GPUH / 3600 / o.rps * 1000, comp: o.tps / o.rps }; };
  const dec = (lay, ep, c) => { const d = D.decode_db7.find(x => x.trace === "v31" && x.layout === lay && x.ep === ep && x.k === 8 && x.c === c); return { d, usd: d.usd * GPUH / 4 }; };
  const orIn = comp => (comp * P_IN + (PROMPT - comp) * P_CACHE) / 1e6 * 1000, orOut = OUT * P_OUT / 1e6 * 1000;
  const sc = [
    ["1 s 点", "PP2×DP4（v6）", pre("pp2dp4_late_even", "ttft"), "owner g8 EP8 c64", dec("owner_g8", 8, 64)],
    ["饱和点", "PP2×DP4（v6）", pre("pp2dp4_late_even", "sat"), "owner g8 EP8 c64", dec("owner_g8", 8, 64)],
    ["饱和点 + 宽 EP <span class=\"st est\">ESTIMATED</span>", "PP2×DP4（v6）", pre("pp2dp4_late_even", "sat"), "DP=EP EP64 c2048", dec("dp8", 64, 2048)],
  ];
  let h = `<table><thead><tr><th class="l">场景</th><th class="l">prefill 部署</th><th>每卡<br>req/s</th><th>新算 token<br>/请求</th><th>prefill<br>美元</th><th class="l">decode 部署</th><th>decode<br>美元</th><th>自建合计</th><th>OpenRouter<br>输入</th><th>OpenRouter<br>输出</th><th>OpenRouter<br>合计</th><th>自建 ÷<br>OpenRouter</th></tr></thead><tbody>`;
  for (const [name, pn, p, dn, d] of sc) {
    const tot = p.usd + d.usd, i = orIn(p.comp), or = i + orOut;
    h += `<tr><td class="l">${name}</td><td class="l">${pn}</td><td>${fmt(p.o.rps, 3)}</td><td>${fmt(p.comp, 0)}</td><td>${fmt(p.usd, 3)}</td><td class="l">${dn}</td><td>${fmt(d.usd, 3)}</td><td><b>${fmt(tot, 3)}</b></td><td>${fmt(i, 2)}</td><td>${fmt(orOut, 2)}</td><td>${fmt(or, 2)}</td><td><b>${fmt(tot / or * 100, 1)}%</b></td></tr>`;
  }
  return h + `</tbody></table>`;
}, true);

/* ================= 1a prefill comparison ================= */
const winNote = trace => `吞吐与 TTFT 取 ${TRN[trace]} 的 ${WINN[trace]}（按首 token 时间统计）：1 s 点在 TTFT 均值跨过 1 s 的两个 C 之间线性插值，饱和点是稳定运行（|半窗漂移| ≤ 25%、最老未完成 < 600 s）里 req/s 在最高值 2% 以内的最小 C，忙碌率低于 94% 时标为观测峰。R0 – R6 是 Analyzer 按整次运行（含预热和收尾）算的成本，单位 GPU·s / 1M prefill token；1 s 点取插值区间两端里权重更大的那个 C（表中“Analyzer C”）。实际计算 prefill tok/s 只数真正算了的 token，前缀命中越差这一列越高，所以它不用来给部署排名。`;
const IDEAL_NOTE = "ideal 是一台虚拟八卡设备：单个 stage、每批最多 65,536 行、GPU 时间按 1/8 计、HBM 不设上限，与所有部署用同一个 profile DB 和同一份借用路由；它没有通信、空闲和显存限制，是上界参照，不是可部署方案。";
function effTable(s) {
  const ideal = effOf(s.trace, "virtual", s.pt), iv = rpsOf(s.trace, "virtual", s.pt);
  const rows = effPick(s.trace, s.pt).slice().sort((a, b) => a.layout === "virtual" ? -1 : b.layout === "virtual" ? 1 : rpsOf(s.trace, b.layout, s.pt) - rpsOf(s.trace, a.layout, s.pt));
  const best = Math.max(...rows.filter(o => o.layout !== "virtual").map(o => rpsOf(s.trace, o.layout, s.pt)));
  let h = `<table><thead><tr><th>部署</th><th class="l">EP</th><th>吞吐 C</th><th>Analyzer C</th><th>每卡<br>req/s</th><th>占 ideal</th><th>TTFT（s）<br>p50 / p90 / p99</th><th>忙碌率 %</th><th>半窗<br>漂移 %</th><th>实际计算<br>prefill tok/s</th><th>每请求实际<br>计算 token</th><th>R0<br>GPU·s/1M</th><th>R2</th><th>R4a</th><th>R5</th><th>R6</th><th>R0<br>÷ ideal</th><th>R6<br>÷ ideal</th></tr></thead><tbody>`;
  for (const e of rows) {
    const o = opsOf(s.trace, e.layout, s.pt), isI = e.layout === "virtual";
    h += `<tr${isI ? ' style="background:var(--tag)"' : ""}><td>${isI ? "<b>ideal</b>" : nameOf(e.layout)}${o.rule === "observed peak" ? ' <span class="st old">观测峰</span>' : ""}</td><td class="l">${e.ep}</td><td>${cspan(o).slice(1)}</td><td>${e.c}</td>` +
      `<td${o.rps === best ? ' class="best"' : ""}>${fmt(o.rps, 3)}</td><td>${isI ? "—" : fmt(o.rps / iv * 100, 1) + "%"}</td><td>${fmt(o.p50, 2)} / ${fmt(o.p90, 2)} / ${fmt(o.p99, 1)}</td><td>${fmt(o.busy, 1)}</td><td>${fmt(o.drift, 1)}</td>` +
      `<td>${fmt(o.tps, 0)}</td><td>${fmt(o.tps / o.rps, 0)}</td><td>${fmt(e.R0, 1)}</td>` + ["R2", "R4a", "R5", "R6"].map(k => `<td>${fmt(e[k], 1)}</td>`).join("") +
      `<td>${fmt(e.R0 / ideal.R0, 2)}×</td><td>${fmt(e.R6 / ideal.R6, 2)}×</td></tr>`;
  }
  return h + `</tbody></table><p class="src" style="padding:0 12px">表按每卡 req/s 降序（ideal 置顶，最高的真实部署加粗）。${IDEAL_NOTE}</p><p class="src" style="padding:0 12px">${winNote(s.trace)}</p>`;
}
reg("pf_cmp", { m: "rps", pt: "ttft", trace: "agentx" }, s => {
  const rows = effPick(s.trace, s.pt), tb = document.getElementById("t_eff"); if (tb) tb.innerHTML = effTable(s);
  const cats = rows.map(e => `${nameOf(e.layout).replace("（v6）", "\n（v6）").replace(" 基础版", "\n基础版")}\n${cspan(opsOf(s.trace, e.layout, s.pt))}`);
  const tip = e => `<b>${nameOf(e.layout)}</b> · ${e.ep} · ${ptLab(s.trace, s.pt)}<br>${opTip(s.trace, e.layout, s.pt)}`;
  const istyle = e => ({ color: css(STY[e.layout][0]), opacity: isBase(e.layout) ? 0.55 : 1 });
  let series, yAxis;
  if (s.m === "ttft") {
    series = [["p50", "--c-a"], ["p90", "--c-d"], ["p99", "--c-b"]].map(([k, c]) => ({ name: `TTFT ${k}`, type: "bar", itemStyle: { color: css(c) },
      data: rows.map(e => ({ value: opsOf(s.trace, e.layout, s.pt)[k], tip: tip(e) })),
      tooltip: { formatter: p => `TTFT ${k} <b>${fmt(p.value, 2)} s</b><br>${p.data.tip}` } }));
    yAxis = yax("log", "TTFT（s，log）");
  } else {
    const val = e => s.m === "r0" ? e.R0 : s.m === "tps" ? tpsOf(s.trace, e.layout, s.pt) : rpsOf(s.trace, e.layout, s.pt);
    const dg = s.m === "rps" ? 3 : s.m === "r0" ? 1 : 0;
    // one series per deployment so the legend can hide / show each bar
    series = rows.map((e, i) => ({ name: nameOf(e.layout), type: "bar", stack: "a", barWidth: "55%",
      data: rows.map((_, j) => j === i ? { value: val(e), tip: tip(e), itemStyle: istyle(e) } : { value: null }),
      label: { show: true, position: "top", color: css("--fg"), fontSize: 11, formatter: p => p.value == null ? "" : fmt(p.value, dg) },
      tooltip: { formatter: p => p.data.tip }, itemStyle: istyle(e) }));
    yAxis = yax("value", { r0: "R0：GPU·s / 1M prefill token", tps: "实际计算 prefill tok/s/GPU", rps: "req/s/GPU" }[s.m]);
  }
  return base({ xAxis: ax("category", "", { data: cats, axisLabel: { color: css("--muted"), fontSize: 11, interval: 0 } }), yAxis, series, grid: { left: 80, right: 28, top: 50, bottom: 86 } });
});

/* every run of the sweep: TTFT against req/s, one line per deployment */
const stable = r => Math.abs(r.drift) <= 25 && r.oldest < 600;
reg("pf_curve", { trace: "agentx", y: "p50" }, s => {
  const ser = LAYS.map(lay => {
    const pts = D.curves.filter(r => r.trace === s.trace && r.layout === lay && r.n > 0 && r[s.y] > 0).sort((a, b) => a.c - b.c);
    if (!pts.length) return null;
    const [c, st] = STY[lay];
    return line(nameOf(lay), css(c), pts.map(r => ({ x: r.rps, y: r[s.y], symbol: stable(r) ? undefined : "emptyCircle",
      tip: `${TRN[s.trace]}（${WINN[s.trace]}）· C${r.c} · ${fmt(r.n, 0)} 个请求<br>每卡 <b>${fmt(r.rps, 3)}</b> req/s · 实际计算 ${fmt(r.tps, 0)} prefill tok/s` +
        `<br>TTFT 均值 ${fmt(r.mean, 2)} s · p50 / p90 / p99 <b>${fmt(r.p50, 2)} / ${fmt(r.p90, 2)} / ${fmt(r.p99, 1)} s</b>` +
        `<br>忙碌率 ${fmt(r.busy, 1)}% · ${driftTxt(r.drift)} · 最老未完成 ${fmt(r.oldest, 0)} s` + (stable(r) ? "" : `<br><span style="color:var(--warn)">不稳定（漂移超过 ±25% 或最老未完成 ≥ 600 s），不参与选点</span>`) })),
      Object.assign({ size: 6 }, st, { size: lay === "virtual" ? 8 : 6 }));
  }).filter(Boolean);
  const yn = { mean: "TTFT 均值", p50: "TTFT p50", p90: "TTFT p90", p99: "TTFT p99" }[s.y];
  return base({ xAxis: ax("value", "每卡 req/s", { scale: true }), yAxis: yax("log", `${yn}（s，log）`), series: ser });
});

/* ================= 1b kernel breakdown ================= */
function stackOf(o, rung) {
  // returns {cat: value}; obs = category R2 (without routing imbalance) + idle + imbalance (sums to R0)
  const out = {};
  for (const c of CATS) {
    const k = kindOf(o.run, c); if (!k) continue;
    out[c] = rung === "obs" ? k.observed - k.routing_imbalance : k[rung];
  }
  if (rung === "obs") { out.idle = o.idle; out.imb = o.imbalance; }
  return out;
}
/* achieved throughput per category: FLOPs = necessary work per 1M prefill token (build_data.py) ÷ measured GPU time */
const BD_SET = { main: ["virtual", "pp2dp4_late_even", "pp4dp2_late_even", "pp1dp8_late_even", "pp8", "dp8"], all: LAYS };
const PK = D.peaks;
function achieved(o, c, seg) {
  const f = (D.flops[o.run] || {})[c], k = kindOf(o.run, c);
  if (!seg || !k) return null;
  if (f && f.flops > 0) return { kind: "tf", v: f.flops / seg / 1e12, flops: f.flops, note: c === "moe" ? "必要 FLOPs（按模型配置：64 个 MoE 层 × top-4 + 1 个共享专家 + gate）÷ 实测 GPU 时间" : "必要 FLOPs（model.work）÷ 实测 GPU 时间" };
  if (c === "other") return { kind: "tb", v: k.R5 * PK.hbm_tbps / seg, note: "R5 反推：R5 × HBM 峰值 ÷ 实测（访存受限，近似）" };
  return null;
}
const achFmt = a => a ? (a.kind === "tf" ? `${fmt(a.v, 0)} TFLOPS` : `${fmt(a.v, 2)} TB/s`) : null;
const achPct = a => a ? a.v / (a.kind === "tf" ? PK.fp8_tflops : PK.hbm_tbps) * 100 : null;
reg("pf_bd", { pt: "ttft", trace: "agentx", set: "main" }, s => {
  const rows = effPick(s.trace, s.pt).filter(o => BD_SET[s.set].includes(o.layout));
  renderHeat(s);
  const stacks = rows.map(o => stackOf(o, "obs"));
  const tots = stacks.map(st => Object.values(st).reduce((a, b) => a + b, 0));
  const kern = rows.map((o, i) => tots[i] - (stacks[i].idle || 0) - (stacks[i].imb || 0));
  const flo = rows.map(o => { const f = D.flops[o.run] || {}; const cs = ["moe", "gemm", "attn", "idx"]; return cs.every(c => f[c] && f[c].flops > 0) ? cs.reduce((t, c) => t + f[c].flops, 0) : null; });
  const xmax = Math.ceil(Math.max(...tots) * 1.02 / 10) * 10, el = document.getElementById("pf_bd");
  const plotW = Math.max(200, (el ? el.clientWidth : 900) - 130 - 250);
  const name = o => nameOf(o.layout);
  const barSum = i => flo[i] != null
    ? `<br>本柱 ${fmt(tots[i], 1)} GPU·s/1M（= R0）· 平均 <b>${fmt(flo[i] / tots[i] / 1e12, 0)} TFLOPS</b>（含 idle 与不均衡）· 仅 kernel 时间 ${fmt(flo[i] / kern[i] / 1e12, 0)} TFLOPS<br>总必要 FLOPs ${fmt(flo[i] / 1e15, 1)} PFLOP / 1M token`
    : `<br>本柱 ${fmt(tots[i], 1)} GPU·s/1M（= R0）`;
  const order = [...CATS, "imb", "idle"];
  const series = order.filter(c => stacks.some(st => st[c] != null && st[c] > 0)).map(c => ({
    name: CATN[c], type: "bar", stack: "a", barWidth: "56%", itemStyle: { color: css(CATC[c]) },
    label: { show: true, position: "inside", color: "#fff", fontSize: 11, formatter: p => p.data.lab || "" },
    data: rows.map((o, i) => {
      const v = stacks[i][c]; if (v == null) return { value: null };
      const k = kindOf(o.run, c), a = CATS.includes(c) ? achieved(o, c, v) : null, op = opsOf(o.trace, o.layout, s.pt);
      let tip = `<b>${name(o)}</b> · ${o.ep} · Analyzer C${o.c} · ${ptLab(s.trace, s.pt)}（吞吐 ${fmt(op.rps, 3)} req/s/GPU）<br><b style="color:${css(CATC[c])}">${CATN[c]}</b> <b>${fmt(v, 2)}</b> GPU·s/1M · 占本柱 ${fmt(v / tots[i] * 100, 1)}%`;
      if (a) tip += `<br>达到 <b>${achFmt(a)}</b>（${fmt(achPct(a), 0)}% 的 ${a.kind === "tf" ? `${PK.gpu} FP8 稠密峰值 ${fmt(PK.fp8_tflops, 0)} TFLOPS` : `HBM 峰值 ${PK.hbm_tbps} TB/s`}）<br><span style="color:${css("--muted")}">${a.note}</span>`;
      if (k) tip += `<br>R4a÷实测 ${fmt(k.R4a / k.observed, 2)} · 瓶颈 ${BOUND[k.bound] || k.bound || "—"}`;
      if (c === "imb") tip += `<br>其中 MegaMoE 路由不均衡 ${fmt(o.imbalance_routing, 2)}`;
      if (c === "idle" || c === "imb") tip += `<br>可消除损失（不属于任何 kernel）`;
      tip += barSum(i) + (k ? `<br><i>点击查看 kernel 明细</i>` : "");
      const lab = a && v / xmax * plotW >= 78 ? achFmt(a).replace(" TFLOPS", " TF") : "";
      return { value: v, tip, lab, run: o.run, cat: c };
    }),
    tooltip: { formatter: p => p.data.tip },
  }));
  series.push({ name: "合计", type: "bar", stack: "a", silent: true, itemStyle: { color: "transparent" }, tooltip: { show: false },
    data: rows.map((o, i) => ({ value: 0, tot: i })),
    label: { show: true, position: "right", color: css("--fg"), fontSize: 12, lineHeight: 17, align: "left",
      formatter: p => { const i = p.data.tot; return `{b|${fmt(tots[i], 1)} GPU·s/1M}\n` + (flo[i] != null ? `{b|平均 ${fmt(flo[i] / tots[i] / 1e12, 0)} TFLOPS}` : ""); },
      rich: { b: { fontWeight: 600, color: css("--fg"), fontSize: 12 } } } });
  return base({ grid: { left: 130, right: 250, top: 50, bottom: 50 },
    legend: { type: "scroll", top: 8, left: 8, right: 8, data: series.slice(0, -1).map(x => x.name), textStyle: { color: css("--fg"), fontSize: 12 }, itemWidth: 22, itemHeight: 10 },
    yAxis: ax("category", "", { data: rows.map(o => `${name(o).replace("（v6）", "\n（v6）").replace(" 基础版", "\n基础版")}\nC${o.c}`), inverse: true, axisLabel: { color: css("--fg"), fontSize: 11, interval: 0, lineHeight: 15 } }),
    xAxis: ax("value", "GPU·s / 1M prefill token（柱总长 = R0）", { max: xmax }), series });
});
function heatColor(e) {
  if (e == null) return "transparent";
  const t = Math.max(0, Math.min(1, e));
  return `color-mix(in srgb, var(--accent) ${Math.round(8 + t * 72)}%, var(--surface))`;
}
function renderHeat(s) {
  const el = document.getElementById("pf_heat"); if (!el) return;
  const rows = effPick(s.trace, s.pt);
  let h = `<table class="heat"><thead><tr><th class="l">类别 \\ 部署（${ptLab(s.trace, s.pt)}）</th>` + rows.map(o => `<th>${nameOf(o.layout)}<br><span class="sub">${o.ep} · C${o.c}</span></th>`).join("") + `</tr></thead><tbody>`;
  for (const c of CATS) {
    h += `<tr><td class="l"><span class="dot" style="background:${css(CATC[c])}"></span>${CATN[c]}</td>`;
    for (const o of rows) {
      const k = kindOf(o.run, c);
      if (!k || !k.observed) { h += `<td class="na">—</td>`; continue; }
      const e = k.R4a / k.observed;
      h += `<td class="hc" data-run="${o.run}" data-cat="${c}" style="background:${heatColor(e)};color:${e > 0.6 ? "var(--surface)" : "var(--fg)"}" title="${nameOf(o.layout)} · ${CATN[c]}：R4a ${fmt(k.R4a, 2)} ÷ 实测 ${fmt(k.observed, 2)}；kernel_gap ${fmt(k.kernel_gap, 2)}">${fmt(e, 2)}</td>`;
    }
    h += `</tr>`;
  }
  h += `<tr><td class="l"><b>整体</b> R4a ÷ R0</td>` + rows.map(o => `<td>${fmt(o.R4a / o.R0, 2)}</td>`).join("") + `</tr></tbody></table>`;
  el.innerHTML = h;
  el.querySelectorAll("td.hc").forEach(td => td.addEventListener("click", () => showDetail(td.dataset.run, td.dataset.cat, s.pt)));
}
function showDetail(run, cat, pt) {
  const el = document.getElementById("pf_detail"), o = D.eff.find(x => x.run === run && (!pt || x.pt === pt)) || D.eff.find(x => x.run === run), k = kindOf(run, cat);
  if (!el || !o || !k) return;
  const kl = D.eff_kindlv.filter(x => x.run === run && x.cat === cat).sort((a, b) => b.observed - a.observed);
  let h = `<h4>${nameOf(o.layout)} · ${CATN[cat]} · ${ptLab(o.trace, o.pt)} · Analyzer C${o.c}</h4>` +
    `<p class="kv"><span>EP 宽度 <b>${o.ep}</b></span><span>瓶颈（抽样）<b>${BOUND[k.bound] || k.bound || "—"}</b></span><span>占 kernel 时间 <b>${fmt(k.share * 100, 1)}%</b></span>` +
    `<span>实测 <b>${fmt(k.observed, 2)}</b>（路由不均衡 ${fmt(k.routing_imbalance, 2)}）</span><span>R3 ${fmt(k.R3, 2)} · R4a ${fmt(k.R4a, 2)} · R5 ${fmt(k.R5, 2)} · R6 ${k.R6 == null ? "n/a" : fmt(k.R6, 2)}</span>` +
    `<span>kernel_gap（R3−R4a）<b>${fmt(k.kernel_gap, 2)}</b></span><span>R4a ÷ 实测 <b>${fmt(k.R4a / k.observed, 2)}</b></span></p>`;
  h += `<table><thead><tr><th class="l">kernel（kind）</th><th>实测</th><th>R4a</th><th>R5</th><th>R6</th><th>kernel_gap</th><th>R4a ÷ 实测</th><th>占本类</th></tr></thead><tbody>` +
    kl.map(x => `<tr><td class="l"><code>${x.kind}</code></td><td>${fmt(x.observed, 3)}</td><td>${fmt(x.R4a, 3)}</td><td>${fmt(x.R5, 3)}</td><td>${x.R6 == null ? "n/a" : fmt(x.R6, 3)}</td><td>${fmt(x.kernel_gap, 3)}</td><td>${x.observed ? fmt(x.R4a / x.observed, 2) : "—"}</td><td>${fmt(x.observed / k.observed * 100, 1)}%</td></tr>`).join("") +
    `</tbody></table><p class="src">单位 GPU·s / 1M prefill token；kind 级数值由 locations.csv 逐位置相加，实测含路由不均衡。</p>`;
  el.innerHTML = h;
}
function bindBdClick() {
  const c = charts.pf_bd; if (!c || !c.inst || c.bound) return;
  c.inst.on("click", p => { if (p.data && p.data.run && CATS.includes(p.data.cat)) { showDetail(p.data.run, p.data.cat, state.pf_bd.pt); document.getElementById("pf_detail").scrollIntoView({ behavior: "smooth", block: "nearest" }); } });
  c.bound = true;
}

/* ================= 1c ladder ================= */
const WF = [["idle", "R0", "R1"], ["imbalance", "R1", "R2"], ["config", "R2", "R3"], ["kernel", "R3", "R4a"], ["power", "R4a", "R4b"], ["hardware", "R4b", "R5"], ["redundant", "R5", "R6"]];
const WFN = { idle: "idle", imbalance: "不均衡", config: "config", kernel: "kernel", power: "power", hardware: "hardware", redundant: "非必要工作" };
reg("pf_wf", { lay: "pp2dp4_late_even", pt: "ttft", trace: "agentx" }, s => {
  const o = effOf(s.trace, s.lay, s.pt);
  if (!o) return placeholder("无此点");
  const cats = ["R0 实际", ...WF.map(w => WFN[w[0]]), "R6 必要"];
  const baseV = [0], val = [o.R0], tips = [`R0 实际 <b>${fmt(o.R0, 1)}</b>（Analyzer 整次运行）`];
  for (const [g, a, b] of WF) { const d = o[a] - o[b]; baseV.push(o[b]); val.push(d);
    tips.push(`${a} → ${b}：<b>${WFN[g]}</b> ${fmt(d, 2)} GPU·s/1M<br>占 R0 ${fmt(d / o.R0 * 100, 1)}%<br>${a} ${fmt(o[a], 1)} → ${b} ${fmt(o[b], 1)}` + (g === "imbalance" ? `<br>其中路由不均衡 ${fmt(o.imbalance_routing, 2)}` : "")); }
  baseV.push(0); val.push(o.R6); tips.push(`R6 必要工作 <b>${fmt(o.R6, 1)}</b>（R7 ${fmt(o.R7, 1)}）`);
  const nm = `${nameOf(o.layout)} · ${o.ep} · Analyzer C${o.c}`;
  return base({ legend: { show: true, top: 8, left: 8, data: [nm], textStyle: { color: css("--fg"), fontSize: 12 } },
    xAxis: ax("category", "", { data: cats, axisLabel: { color: css("--muted"), fontSize: 11, interval: 0 } }),
    yAxis: yax("value", "GPU·s / 1M prefill token"),
    series: [{ type: "bar", stack: "w", itemStyle: { color: "transparent" }, silent: true, data: baseV, tooltip: { show: false } },
      { name: nm, type: "bar", stack: "w", barWidth: "55%", data: val.map((v, i) => ({ value: v, tip: tips[i], itemStyle: { color: css(i === 0 || i === val.length - 1 ? "--accent" : "--c-b"), opacity: i === 0 || i === val.length - 1 ? 1 : 0.75 } })),
        label: { show: true, position: "top", color: css("--fg"), fontSize: 11, formatter: p => fmt(p.value, 1) }, tooltip: { formatter: p => `<b>${nm}</b> · ${ptLab(s.trace, s.pt)}<br>${p.data.tip}<br>吞吐 ${fmt(rpsOf(s.trace, s.lay, s.pt), 3)} req/s/GPU` } }] });
});
const ERUNGS = ["R0", "R2", "R3", "R4a", "R4b", "R5", "R6"];
const GAPNAME = { R2: "idle + imbalance", R3: "config", R4a: "kernel", R4b: "power", R5: "hardware", R6: "redundant" };
reg("f_eff", { trace: "agentx", pt: "sat", y: "abs" }, s => {
  const rows = effPick(s.trace, s.pt), ideal = rows.find(o => o.layout === "virtual");
  const ser = rows.map(o => {
    const [c, st] = STY[o.layout];
    const pts = ERUNGS.map((k, i) => {
      const v = o[k], iv = ideal[k], prev = i ? o[ERUNGS[i - 1]] : null;
      let tip = `${ptLab(o.trace, o.pt)} · Analyzer C${o.c} · ${o.ep}<br><b>${k} = ${fmt(v, 1)}</b> GPU·s/1M prefill token`;
      if (prev != null) tip += `<br>比 ${ERUNGS[i - 1]} 少 ${fmt(prev - v, 1)}（${GAPNAME[k]}）`;
      tip += `<br>ideal 同级 ${fmt(iv, 1)}，比值 ${fmt(v / iv, 2)}×`;
      return { x: k, y: s.y === "abs" ? v : v / iv, tip };
    });
    return line(nameOf(o.layout), css(c), pts, Object.assign({ size: 7 }, st));
  });
  return base({ xAxis: ax("category", "阶梯（每级去掉一种损失）", { data: ERUNGS, boundaryGap: false }),
    yAxis: s.y === "abs" ? yax("log", "GPU·s / 1M prefill token（log）") : yax("log", "÷ ideal 同级（log）"), series: ser });
});

/* ================= 1d explanations ================= */
reg("t_dp8", {}, () => {
  const rows = D.eff.filter(o => o.layout === "dp8").sort((a, b) => a.trace.localeCompare(b.trace) || a.c - b.c);
  return `<table><thead><tr><th class="l">DP8 点</th><th>Analyzer C</th><th>R0</th><th>idle</th><th>不均衡</th><th>其中路由</th><th>kernel（Σ R2）</th><th>idle + 不均衡占 R0</th><th>TTFT p50 / p90 / p99（s）</th><th>每卡 req/s</th></tr></thead><tbody>` +
    rows.map(o => { const t = opsOf(o.trace, "dp8", o.pt);
      return `<tr><td class="l">${ptLab(o.trace, o.pt)}</td><td>${o.c}</td><td>${fmt(o.R0, 1)}</td><td>${fmt(o.idle, 1)}</td><td>${fmt(o.imbalance, 1)}</td><td>${fmt(o.imbalance_routing, 1)}</td><td>${fmt(o.R2, 1)}</td><td>${fmt((o.idle + o.imbalance) / o.R0 * 100, 0)}%</td><td>${fmt(t.p50, 2)} / ${fmt(t.p90, 2)} / ${fmt(t.p99, 1)}（${cspan(t)}）</td><td>${fmt(t.rps, 3)}</td></tr>`; }).join("") +
    `</tbody></table>`;
}, true);
reg("t_pp8", {}, () => {
  const rows = D.eff.filter(o => o.layout === "pp8").sort((a, b) => a.trace.localeCompare(b.trace) || a.c - b.c);
  return `<table><thead><tr><th class="l">PP8 点</th><th>Analyzer C</th><th>R6</th><th>ideal R6</th><th>差</th><th>PP8 MegaMoE R6</th><th>ideal MegaMoE R6</th><th>差</th></tr></thead><tbody>` +
    rows.map(o => { const i = effOf(o.trace, "virtual", o.pt), m = kindOf(o.run, "moe"), mi = kindOf(i.run, "moe");
      return `<tr><td class="l">${ptLab(o.trace, o.pt)}</td><td>${o.c}</td><td>${fmt(o.R6, 1)}</td><td>${fmt(i.R6, 1)}</td><td class="best">${fmt(o.R6 - i.R6, 1)}</td><td>${fmt(m.R6, 1)}</td><td>${fmt(mi.R6, 1)}</td><td class="best">${fmt(m.R6 - mi.R6, 1)}</td></tr>`; }).join("") +
    `</tbody></table>`;
}, true);
reg("t_moe", { trace: "agentx", pt: "sat" }, s => {
  const rows = effPick(s.trace, s.pt);
  return `<table><thead><tr><th>部署（MegaMoE）</th><th class="l">EP · C</th><th class="l">瓶颈（抽样）</th><th>占 kernel 时间</th><th>实测</th><th>R3</th><th>R4a</th><th>R5</th><th>kernel_gap<br>（R3−R4a）</th><th>R4a ÷ 实测</th></tr></thead><tbody>` +
    rows.map(o => { const k = kindOf(o.run, "moe");
      return `<tr${o.layout === "virtual" ? ' style="background:var(--tag)"' : ""}><td>${nameOf(o.layout)}</td><td class="l">${o.ep} · C${o.c}</td><td class="l">${BOUND[k.bound] || k.bound}</td><td>${fmt(k.share * 100, 1)}%</td><td>${fmt(k.observed, 2)}</td><td>${fmt(k.R3, 2)}</td><td>${fmt(k.R4a, 2)}</td><td>${fmt(k.R5, 2)}</td><td${k.kernel_gap > 5 ? ' class="best"' : ""}>${fmt(k.kernel_gap, 2)}</td><td>${fmt(k.R4a / k.observed, 2)}</td></tr>`; }).join("") + `</tbody></table>`;
}, true);
reg("t_tp8", {}, () => {
  let h = `<table><thead><tr><th class="l">点</th><th class="l">类别</th><th>TP8 实测</th><th>ideal 实测</th><th>TP8 ÷ ideal</th><th>TP8 R5</th><th>TP8 R6</th><th>ideal R6</th></tr></thead><tbody>`;
  for (const tr of ["agentx", "v31"]) for (const pt of ["ttft", "sat"]) {
    const t = effOf(tr, "tp8", pt), i = effOf(tr, "virtual", pt);
    for (const c of ["attn", "idx"]) { const a = kindOf(t.run, c), b = kindOf(i.run, c);
      h += `<tr><td class="l">${ptLab(tr, pt)}（TP8 C${t.c}）</td><td class="l">${CATN[c]}</td><td>${fmt(a.observed, 2)}</td><td>${fmt(b.observed, 2)}</td><td class="best">${fmt(a.observed / b.observed, 1)}×</td><td>${fmt(a.R5, 2)}</td><td>${fmt(a.R6, 2)}</td><td>${fmt(b.R6, 2)}</td></tr>`; }
  }
  return h + `</tbody></table>`;
}, true);


/* ================= 2 decode ================= */
const EPC = { 8: "--c-e", 16: "--c-d", 32: "--c-b", 64: "--c-a" };
const LAY = { owner_g8: "owner g8", owner_g4: "owner g4", dp8: "DP attention（DP=EP）", tp8: "TP8 attention" };
reg("f_dec", { trace: "agentx", layout: "owner_g8", k: "8", y: "out" }, s => {
  const ser = [];
  for (const ep of [8, 16, 32, 64]) {
    const pts = D.decode_db7.filter(d => d.trace === s.trace && d.layout === s.layout && d.ep === ep && String(d.k) === s.k && d.user != null && d[s.y] != null).sort((a, b) => a.c - b.c);
    if (!pts.length) continue;
    ser.push(line(`EP${ep}` + (ep === 8 ? "（单节点模拟）" : "（ESTIMATED）"), css(EPC[ep]), pts.map(d => ({ x: d.user, y: d[s.y], tip: decTip(s.layout, ep, s.k, d) })),
      { dash: ep === 8 ? "solid" : "dashed", width: ep === 64 ? 2.6 : 2 }));
  }
  return base({ xAxis: ax("value", "每用户 tok/s（1000 / TPOT p90）", { scale: true }),
    yAxis: s.y === "out" ? yax("value", "输出 tok/s/GPU") : yax("log", "美元/千请求（log）"), series: vline100(ser) });
});
reg("t_at100", { trace: "agentx" }, s => {
  const rows = D.at100_db7.filter(r => r.trace === s.trace).sort((a, b) => a.ep - b.ep || a.layout.localeCompare(b.layout));
  return `<table><thead><tr><th>EP</th><th class="l">布局</th><th class="l">证据</th><th>并发区间</th><th>输出 tok/s/GPU @100</th><th>总 tok/s/GPU</th><th>req/s/GPU</th><th>美元/千请求</th><th>≥100 最高观测：输出 @ 每用户（并发）</th></tr></thead><tbody>` +
    rows.map(r => {
      const ev = r.status === "EP8_SIM" ? "单节点模拟" : "ESTIMATED";
      const ge = r.ge_out != null ? `${fmt(r.ge_out, 1)} @ ${fmt(r.ge_user, 1)}（c${r.ge_c}）` : "—";
      const reach = r.reach === "below_100" ? "未达到 100" : r.reach === "all_frontier_above_100" ? "前沿全在 100 以上" : `${r.c_fast}–${r.c_slow}`;
      return `<tr><td>${r.ep}</td><td class="l">${LAY[r.layout]}</td><td class="l">${ev}</td><td>${reach}</td><td>${fmt(r.out, 1)}</td><td>${fmt(r.tot, 0)}</td><td>${fmt(r.rps, 3)}</td><td>${fmt(r.usd, 3)}</td><td>${ge}</td></tr>`;
    }).join("") + `</tbody></table>`;
}, true);
reg("t_knee", {}, () => {
  const rows = D.h3.filter(r => r.lane === "step2");
  return `<table><thead><tr><th class="l">step2 拐点（db7）</th><th>TTFT p50 / p90 / p99（ms）</th><th>输出 tok/s/GPU</th><th>GPU·s / 1M 输出 token</th></tr></thead><tbody>` +
    rows.map(r => `<tr><td class="l">${r.coord}</td><td>${fmt(r.db7.p50, 0)} / ${fmt(r.db7.p90, 0)} / ${fmt(r.db7.p99, 0)}</td><td>${fmt(r.db7.tok_s_gpu, 1)}</td><td>${fmt(r.db7.gpu_s_per_1M, 1)}</td></tr>`).join("") + `</tbody></table>`;
}, true);

/* decode optimality (2b / 2c): filled by build-time HTML when the db7 decode optimality exists */

const DGRP = {
  ep8k8: r => r.run.startsWith("ep8_") && r.k === 8, ep8k0: r => r.run.startsWith("ep8_") && r.k === 0,
  sc_agentx: r => r.run.startsWith("scale_") && r.trace === "agentx", sc_v31: r => r.run.startsWith("scale_") && r.trace === "v31",
};
const DLORD = ["owner_g8", "owner_g4", "dp8", "tp8"];
const decRole = r => r.run.startsWith("ep8_") ? (r.run.endsWith("_c48") ? "best≥100" : (r.layout === "tp8" && r.k === 8 ? "拐点 = best≥100" : "拐点")) : "best≥100";
const decName = r => `${LAY[r.layout]} · EP${r.ep} · k${r.k} · c${r.concurrency}`;
const decLab = r => `${LAY[r.layout].replace(" attention", "").replace("（DP=EP）", "")}${r.ep > 8 ? " EP" + r.ep : ""}\nc${r.concurrency}`;
const decPick = (grp, pol) => (D.dec_rungs || []).filter(r => r.policy === pol && DGRP[grp](r)).sort((a, b) => DLORD.indexOf(a.layout) - DLORD.indexOf(b.layout) || a.ep - b.ep || a.concurrency - b.concurrency);
const decKind = (run, pol, cat) => (D.dec_kinds || []).find(x => x.run === run && x.policy === pol && x.cat === cat);
function decStack(o, rung) {
  const out = {};
  for (const c of CATS) { const k = decKind(o.run, o.policy, c); if (!k) continue;
    const v = rung === "obs" ? k.observed - (k.routing_imbalance || 0) : k[rung]; if (v != null) out[c] = v; }
  if (rung === "obs") { out.idle = o.idle; out.imb = o.imbalance; }
  return out;
}
const decEP8 = o => o.run.startsWith("ep8_");
const decRout = o => decEP8(o) ? "未单列（EP8 run 不记录，留在 MegaMoE 段）" : `${fmt(o.imbalance_routing, 1)}（占不均衡 ${fmt(o.imbalance_routing / o.imbalance * 100, 0)}%）`;
reg("dec_bd", { grp: "ep8k8", pol: "locked", rung: "obs", view: "abs" }, s => {
  if (!D.dec_rungs) return placeholder("decode optimality 尚未产出");
  const rows = decPick(s.grp, s.pol);
  decHeat(s);
  if (s.rung === "R6" && rows.every(r => r.R6 == null)) return placeholder("这组点没有 R6");
  const order = s.rung === "obs" ? [...CATS, "imb", "idle"] : CATS;
  const stacks = rows.map(o => s.rung === "R6" && o.R6 == null ? {} : decStack(o, s.rung));
  const tots = stacks.map(st => Object.values(st).reduce((a, b) => a + b, 0));
  const rl = s.rung === "obs" ? "R0" : s.rung;
  const head = o => `<b>${decName(o)}</b>（${decRole(o)}）· ${o.trace === "v31" ? "TraceLab v3.1" : "AgentX"} · ${s.pol} · ${RUNGN[s.rung]}`;
  const barSum = (o, i) => `<br>本柱合计 <b>${fmt(tots[i], 1)}</b>（= 该点 ${rl}）` + (s.rung === "obs" ? "" : ` · R0 ${fmt(o.R0, 1)} · ${rl} ÷ R0 = ${fmt(tots[i] / o.R0, 2)}`) +
    `<br>每卡 ${fmt(o.output_tok_s_per_gpu, 0)} 输出 tok/s（整个 run）`;
  const series = order.filter(c => stacks.some(st => st[c] > 0)).map(c => ({
    name: CATN[c], type: "bar", stack: "a", barWidth: "58%", itemStyle: { color: css(CATC[c]) },
    data: rows.map((o, i) => {
      const v = stacks[i][c]; if (v == null) return { value: null };
      const k = decKind(o.run, o.policy, c);
      let tip = `${head(o)}<br><b style="color:${css(CATC[c])}">${CATN[c]}</b> <b>${fmt(v, 1)}</b> GPU·s/1M 输出 token · 占本柱 ${fmt(v / tots[i] * 100, 1)}%`;
      if (s.view === "rel") tip += `<br>÷ R0（${fmt(o.R0, 1)}）= ${fmt(v / o.R0, 3)}`;
      if (k) tip += `<br>效率：R4a÷实测 <b>${fmt(k.R4a / k.observed, 2)}</b> · R5÷实测 ${fmt(k.R5 / k.observed, 2)} · 瓶颈（抽样）${BOUND[k.bound] || k.bound || "—"}`;
      if (k && s.rung !== "obs") tip += `<br>本类实测 ${fmt(k.observed, 1)}`;
      if (c === "moe" && decEP8(o)) tip += `<br>EP8 的路由不均衡未单列，含在本段`;
      if (c === "imb") tip += `<br>其中借用路由的 MegaMoE 不均衡：${decRout(o)}`;
      if (c === "idle" || c === "imb") tip += `<br>可消除损失（不属于任何 kernel）`;
      tip += barSum(o, i) + (k ? `<br><i>点击查看 kernel 明细</i>` : "");
      return { value: s.view === "rel" ? v / o.R0 : v, tip, run: o.run, cat: c, pol: s.pol };
    }), tooltip: { formatter: p => p.data.tip } }));
  series.push({ name: "合计", type: "bar", stack: "a", silent: true, itemStyle: { color: "transparent" }, tooltip: { show: false },
    data: rows.map((o, i) => ({ value: 0, i })),
    label: { show: true, position: "top", color: css("--fg"), fontSize: 11, fontWeight: 600,
      formatter: p => { const i = p.data.i; if (!tots[i]) return ""; return s.view === "rel" ? fmt(tots[i] / rows[i].R0, 2) : fmt(tots[i], 0); } } });
  return base({ grid: { left: 80, right: 28, top: 50, bottom: 50 },
    legend: { type: "scroll", top: 8, left: 8, right: 8, data: series.slice(0, -1).map(x => x.name), textStyle: { color: css("--fg"), fontSize: 12 }, itemWidth: 22, itemHeight: 10 },
    xAxis: ax("category", "", { data: rows.map(decLab), axisLabel: { color: css("--muted"), fontSize: 11, interval: 0 } }),
    yAxis: yax("value", s.view === "rel" ? `÷ R0（柱高 = ${rl} ÷ R0）` : `GPU·s / 1M 输出 token（柱高 = ${rl}）`), series });
});
function decHeat(s) {
  const el = document.getElementById("dec_heat"); if (!el) return;
  const rows = decPick(s.grp, s.pol);
  let h = `<table class="heat"><thead><tr><th class="l">类别 \\ 点（${s.pol}）</th>` + rows.map(o => `<th>${LAY[o.layout].replace(" attention", "")}<br><span class="sub">EP${o.ep} · k${o.k} · c${o.concurrency}</span></th>`).join("") + `</tr></thead><tbody>`;
  for (const c of CATS) {
    h += `<tr><td class="l"><span class="dot" style="background:${css(CATC[c])}"></span>${CATN[c]}</td>`;
    for (const o of rows) { const k = decKind(o.run, o.policy, c);
      if (!k || !k.observed) { h += `<td class="na">—</td>`; continue; }
      const e = k.R4a / k.observed;
      h += `<td class="hc" data-run="${o.run}" data-cat="${c}" style="background:${heatColor(e)};color:${e > 0.6 ? "var(--surface)" : "var(--fg)"}" title="R4a ${fmt(k.R4a, 1)} ÷ 实测 ${fmt(k.observed, 1)}">${fmt(e, 2)}</td>`; }
    h += `</tr>`;
  }
  h += `<tr><td class="l"><b>整体</b> R4a ÷ R0</td>` + rows.map(o => `<td>${fmt(o.R4a / o.R0, 2)}</td>`).join("") + `</tr></tbody></table>`;
  el.innerHTML = h;
  el.querySelectorAll("td.hc").forEach(td => td.addEventListener("click", () => decDetail(td.dataset.run, td.dataset.cat, s.pol)));
}
function decDetail(run, cat, pol) {
  const el = document.getElementById("dec_detail"), o = D.dec_rungs.find(x => x.run === run && x.policy === pol), k = decKind(run, pol, cat);
  if (!el || !o || !k) return;
  const kl = (D.dec_kindlv || []).filter(x => x.run === run && x.cat === cat && x.policy === pol).sort((a, b) => b.observed - a.observed);
  el.innerHTML = `<h4>${decName(o)}（${decRole(o)}）· ${CATN[cat]} · ${pol}</h4>` +
    `<p class="kv"><span>EP 宽度 <b>EP${o.ep}</b></span><span>瓶颈（抽样）<b>${BOUND[k.bound] || k.bound || "—"}</b></span><span>占 kernel 时间 <b>${fmt(k.share * 100, 1)}%</b></span>` +
    `<span>实测 <b>${fmt(k.observed, 1)}</b></span>` + (cat === "moe" ? `<span>路由不均衡 ${decEP8(o) ? "" : "（在不均衡段，不在实测里）"}${decRout(o)}</span>` : "") + `<span>R3 ${fmt(k.R3, 1)} · R4a ${fmt(k.R4a, 1)} · R5 ${fmt(k.R5, 1)} · R6 ${k.R6 == null ? "n/a" : fmt(k.R6, 1)}</span>` +
    `<span>kernel_gap（R3−R4a）<b>${fmt(k.kernel_gap, 1)}</b></span><span>R4a ÷ 实测 <b>${fmt(k.R4a / k.observed, 2)}</b></span></p>` +
    `<table><thead><tr><th class="l">kernel（kind）</th><th>实测</th><th>R4a</th><th>R5</th><th>R6</th><th>kernel_gap</th><th>R4a ÷ 实测</th><th>占本类</th></tr></thead><tbody>` +
    kl.map(x => `<tr><td class="l"><code>${x.kind}</code></td><td>${fmt(x.observed, 2)}</td><td>${fmt(x.R4a, 2)}</td><td>${fmt(x.R5, 2)}</td><td>${x.R6 == null ? "n/a" : fmt(x.R6, 2)}</td><td>${fmt(x.kernel_gap, 2)}</td><td>${x.observed ? fmt(x.R4a / x.observed, 2) : "—"}</td><td>${fmt(x.observed / k.observed * 100, 1)}%</td></tr>`).join("") +
    `</tbody></table><p class="src">单位 GPU·s / 1M 输出 token；kind 级由 locations.csv 逐位置相加。indexer 的 R6 挂在未执行的 decode_logits 叶上，类别层正确，单个 kind 的 R6 只作参考。</p>`;
}
const DRUNGS = ["R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "R6"];
const DGAP = { R1: "idle", R2: "不均衡", R3: "config", R4a: "kernel", R4b: "power", R5: "hardware", R6: "非必要工作" };
const DCOL = { owner_g8: "--c-c", owner_g4: "--c-d", dp8: "--c-a", tp8: "--c-b" };
reg("dec_lad", { grp: "ep8k8", pol: "locked" }, s => {
  if (!D.dec_rungs) return placeholder("decode optimality 尚未产出");
  const rows = decPick(s.grp, s.pol);
  const t = document.getElementById("t_dec_lad");
  if (t) t.innerHTML = `<table><thead><tr><th class="l">点（${s.pol}）</th><th class="l">角色</th>` + DRUNGS.map(k => `<th>${k}</th>`).join("") + `<th>不均衡中路由</th><th>R4a ÷ R0</th><th>R6 ÷ R0</th><th>输出 tok/s/GPU</th></tr></thead><tbody>` +
    rows.map(o => `<tr><td class="l">${decName(o)}</td><td class="l">${decRole(o)}</td>` + DRUNGS.map(k => `<td>${fmt(o[k], 1)}</td>`).join("") + `<td>${decEP8(o) ? "未单列" : fmt(o.imbalance_routing, 1)}</td><td>${fmt(o.R4a / o.R0, 2)}</td><td>${o.R6 == null ? "n/a" : fmt(o.R6 / o.R0, 2)}</td><td>${fmt(o.output_tok_s_per_gpu, 0)}</td></tr>`).join("") + `</tbody></table>`;
  const dashes = ["solid", "dashed", "dotted", [10, 3, 2, 3]];
  const seen = {};
  const ser = rows.map(o => { const i = seen[o.layout] = (seen[o.layout] || 0) + 1;
    return line(`${LAY[o.layout].replace(" attention", "")} EP${o.ep} c${o.concurrency}`, css(DCOL[o.layout]), DRUNGS.filter(k => o[k] != null).map((k, j, arr) => ({ x: k, y: o[k],
      tip: `${decName(o)}（${decRole(o)}）<br><b>${k} = ${fmt(o[k], 1)}</b> GPU·s/1M 输出 token` + (j ? `<br>比 ${arr[j - 1]} 少 ${fmt(o[arr[j - 1]] - o[k], 1)}（${DGAP[k]}）` : `<br>每卡 ${fmt(o.output_tok_s_per_gpu, 0)} 输出 tok/s`) })),
      { dash: dashes[(i - 1) % 4] }); });
  return base({ xAxis: ax("category", "阶梯", { data: DRUNGS, boundaryGap: false }), yAxis: yax("log", "GPU·s / 1M 输出 token（log）"), series: ser });
});
function bindDecClick() {
  const c = charts.dec_bd; if (!c || !c.inst || c.bound) return;
  c.inst.on("click", p => { if (p.data && p.data.run && CATS.includes(p.data.cat)) decDetail(p.data.run, p.data.cat, p.data.pol); });
  c.bound = true;
}


/* ================= 3 kernels ================= */
const SHAPEC = ["--c-a", "--c-b", "--c-c", "--c-d", "--c-f", "--c-h", "--c-e", "--c-g"];
function evoChart(rowsAll, s, opts) {
  const shapes = [...new Set(rowsAll.map(r => r.shape))];
  const versions = [...new Set(rowsAll.slice().sort((a, b) => a.order - b.order).map(r => r.version))];
  const lab = v => { const r = rowsAll.find(x => x.version === v); return `${r.order} ${v.replace("msa2_fa4_", "").replace("reg_", "注册 ")}`; };
  const ser = shapes.map((sh, i) => {
    const rr = rowsAll.filter(r => r.shape === sh).sort((a, b) => a.order - b.order), first = rr[0];
    const val = r => s.y === "us" ? r.us : s.y === "cyc" ? (r.cycles ? r.cycles / 1e3 : null) : s.y === "peak" ? r.peak : r.us / first.us;
    const c = css(SHAPEC[i % SHAPEC.length]);
    return line(sh, c, rr.map((r, j) => ({ x: lab(r.version), y: val(r),
      symbol: r.ok ? undefined : "emptyCircle",
      tip: `第 ${r.order} 版 · <b>${r.version}</b>${r.ok ? "" : ' <span style="color:var(--bad)">oracle 未通过</span>'}<br>${fmt(r.us, 2)} µs` + (j ? `（相对上一版 ${fmt((r.us / rr[j - 1].us - 1) * 100, 1)}%）` : "") +
        (r.cycles ? `<br>${fmt(r.cycles / 1e3, 1)}k 周期 · 平均 ${fmt(r.mhz, 0)} MHz` : "") + (r.tensor != null ? ` · tensor ${fmt(r.tensor, 1)}%` : "") + (r.peak != null ? `<br>有用 FLOP/周期占峰值 <b>${fmt(r.peak, 1)}%</b>` : "") +
        `<br>相对第 1 版 ${fmt(r.us / first.us, 3)}×` + (r.timing === "quiet" ? `<br><span style="color:var(--ok)">不重叠时段重测（step 26992.9）</span>` : r.timing === "overlap" ? `<br><span style="color:var(--warn)">重叠时段读数，误差 ≤ 约 4%</span>` : "") + `<div style="max-width:30rem;white-space:normal">改动：${r.change}<br><span style="color:var(--muted)">来源：${r.src} · ${r.date}</span></div>` })),
      Object.assign({ size: sh === opts.main ? 9 : 6, width: sh === opts.main ? 3 : 1.6 }));
  });
  return base({ grid: { left: 80, right: 28, top: 70, bottom: 110 },
    xAxis: ax("category", "", { data: versions.map(lab), axisLabel: { color: css("--muted"), fontSize: 11, interval: 0, rotate: 35 } }),
    yAxis: s.y === "us" ? yax("log", "冷 CUPTI µs（log）") : s.y === "cyc" ? yax("log", "NCU 周期（k，log）") : s.y === "peak" ? yax("value", "有用 FLOP/周期占 FP8 峰值 %", { min: 0, max: 100 }) : yax("value", "相对第 1 版（时间）", { min: 0 }),
    series: ser });
}
reg("f_evo", { y: "us" }, s => D.evo_h128 && D.evo_h128.length ? evoChart(D.evo_h128, s, { main: "main_R2048@131072前缀" }) : placeholder("测量中"));
reg("f_evo_dec", { fam: "decode_h128", y: "us" }, s => {
  const r = (D.evo_dec || []).filter(x => x.fam === s.fam);
  return r.length ? evoChart(r, s, {}) : placeholder("测量中");
});
function versionsTable(fam, title) {
  const V = (D.evo_versions || {})[fam] || [];
  if (!V.length) return "";
  return `<h3>版本演化 <span class="st run">测量中</span></h3><p>同卡同测法的重测还在跑，下面先列出已确定的版本清单；测完后画成与 H128 相同的演化曲线。</p><div class="tbl"><table class="wraptbl"><thead><tr><th>#</th><th class="l">${title}</th><th class="l">日期</th><th class="l">改动</th></tr></thead><tbody>` +
    V.map(v => `<tr><td>${v.order}</td><td class="l"><code>${v.version}</code></td><td class="l">${v.date}</td><td class="l">${v.change}</td></tr>`).join("") + `</tbody></table></div>`;
}
for (const [id, fam, t] of [["evo_idx", "indexer", "indexer 版本"], ["evo_moe", "megamoe", "MegaMoE 版本"]]) { const el = document.getElementById(id); if (el) el.innerHTML = versionsTable(fam, t); }
reg("f_evo_h16", { y: "us" }, s => D.evo_h16 && D.evo_h16.length ? evoChart(D.evo_h16, s, { main: "main" }) : placeholder("测量中"));
reg("f_ring", { y: "cyc" }, s => {
  const PP = [[5, 368, "只改级数的变体"], [6, 326, "只改级数的变体"], [7, 298, "基线（宿主按 smem 算出 7 级）"], [8, 277, "ring8（trace 实测）"]];
  const T1 = [[5, 418, "只改级数的变体（含插桩）"], [6, 373, "只改级数的变体（含插桩）"], [7, 353, "基线（含插桩）"], [8, 326, "ring8（trace 实测）"]];
  const model = n => 116 + 1260 / n;
  const mk = (arr, ref, nm) => arr.map(([n, c, what]) => ({ x: n, y: s.y === "cyc" ? c : c / ref,
    tip: `${nm} · ${n} 级 ring<br><b>${c} 周期 / k-block</b>（${what}）<br>相对 7 级 ${fmt(c / ref, 3)}<br>模型 116 + 1260/${n} = ${fmt(model(n), 0)}` }));
  const md = [4, 5, 6, 7, 8, 9, 10].map(n => ({ x: n, y: s.y === "cyc" ? model(n) : model(n) / model(7), tip: `模型 116 + 1260/${n}<br><b>${fmt(model(n), 0)} 周期 / k-block</b><br>1260 = TMA 往返，被级数均摊` }));
  return base({ xAxis: ax("value", "ring 级数", { min: 4, max: 10, interval: 1 }),
    yAxis: s.y === "cyc" ? yax("value", "周期 / k-block", { min: 200 }) : yax("value", "相对 7 级", { scale: true }),
    series: [line("PP8 balanced（EP1，T8192）", css("--c-b"), mk(PP, 298, "PP8 balanced"), { size: 9 }),
      line("CP 代理 T1024", css("--c-f"), mk(T1, 353, "CP 代理 T1024"), { size: 9, symbol: "rect" }),
      line("模型 116 + 1260/级数", css("--muted"), md, { dash: "dashed", size: 4 })] });
});

/* ================= 4 methods ================= */
reg("f_mm", { ep: "ep1", y: "ms" }, s => {
  const M = D.megamoe[s.ep], uni = Object.fromEntries(M.uniform);
  const defs = [["uniform", "uniform", "--c-e", { dash: "dashed" }], ["borrowed", "借用 DSV4.1-Flash", "--c-b", {}], ["forced", "强制均衡参考", "--c-c", { dash: "dotted" }]];
  return base({ xAxis: ax("log", "每 rank token 数（log）"),
    yAxis: s.y === "ms" ? yax("log", "单次时间 ms（log）") : yax("value", "相对 uniform（同形状）", { scale: true }),
    series: defs.map(([k, nm, c, o]) => line(nm, css(c), M[k].filter(([t]) => s.y === "ms" || uni[t]).map(([t, ms]) => {
      const r = uni[t] ? ms / uni[t] : null;
      return { x: t, y: s.y === "ms" ? ms : r, tip: `${s.ep.toUpperCase()} · 每 rank ${t.toLocaleString()} token<br>单次 <b>${fmt(ms, 3)} ms</b>` + (r ? `<br>相对 uniform 同形状 ${fmt(r, 3)}×` : "<br>uniform 无同形状行") };
    }), Object.assign({ size: 5 }, o))) });
});
reg("f_rr", { ep: "8" }, s => {
  const rr = D.rank_ratio.filter(r => String(r.ep) === s.ep);
  const lab = s.ep === "8" ? "最忙 rank / 平均 rank" : "最热专家 / 平均专家";
  const mk = (k, nm, c, o) => line(nm, css(c), rr.filter(r => r[k] != null).map(r => ({ x: r.t, y: r[k],
    tip: `EP${s.ep} · ${r.t.toLocaleString()} token<br>${lab} <b>${fmt(r[k], 3)}</b><br>另一种路由：${fmt(k === "uniform" ? r.borrowed : r.uniform, 3)}` })), Object.assign({ size: 5 }, o));
  return base({ xAxis: ax("log", s.ep === "8" ? "每 rank token 数（log）" : "token 数（log）"),
    yAxis: yax(s.ep === "8" ? "value" : "log", lab + (s.ep === "8" ? "" : "（log）"), s.ep === "8" ? { min: 1 } : {}),
    series: [mk("uniform", "uniform", "--c-e", { dash: "dashed" }), mk("borrowed", "借用 DSV4.1-Flash", "--c-b")] });
});
reg("t_imb", {}, () => `<table><thead><tr><th>部署</th><th class="l">路由</th><th>MegaMoE 观测</th><th>均衡参考</th><th>路由不均衡</th><th>不均衡占观测</th></tr></thead><tbody>` +
  D.imbalance.window.map(r => `<tr><td>${r.run}</td><td class="l">${r.routing === "借用" ? "<b>借用</b>" : r.routing}</td><td>${fmt(r.observed, 1)}</td><td>${fmt(r.reference, 1)}</td><td>${fmt(r.imbalance, 1)}</td><td${r.routing === "借用" ? ' class="best"' : ""}>${fmt(r.share, 1)}%</td></tr>`).join("") + `</tbody></table>`, true);
reg("t_imb1", {}, () => `<table><thead><tr><th>单次调用，每 rank 8192 token</th><th>借用</th><th>强制均衡参考</th><th>uniform</th><th>借用 / 强制均衡</th></tr></thead><tbody>` +
  D.imbalance.single_8192.map(r => `<tr><td>${r.ep}</td><td>${fmt(r.borrowed, 4)} ms</td><td>${fmt(r.forced, 4)} ms</td><td>${fmt(r.uniform, 4)} ms</td><td>${fmt(r.borrowed / r.forced, 3)}×</td></tr>`).join("") + `</tbody></table>`, true);
reg("t_h3", { lane: "step2" }, s => {
  const rows = D.h3.filter(r => r.lane === s.lane);
  const unit = rows.length && rows[0].basis === "output" ? "输出" : "总";
  const tt = c => c.p50 == null ? "—" : `${fmt(c.p50, 0)} / ${fmt(c.p90, 0)} / ${fmt(c.p99, 0)}`;
  const rat = (a, b) => a && b ? fmt(a / b, 3) : "—";
  return `<table><thead><tr><th class="l">坐标点</th><th>TTFT p50/p90/p99 ms<br>ad-hoc</th><th><br>db5</th><th><br>db7</th><th>tok/s/GPU（${unit}）<br>ad-hoc / db5 / db7</th><th>GPU·s/1M<br>ad-hoc / db5 / db7</th><th>GPU·s 比值<br>db5÷ad-hoc</th><th><br>db7÷db5</th></tr></thead><tbody>` +
    rows.map(r => { const a = r.adhoc, b = r.db5, c = r.db7, big = a.gpu_s_per_1M && b.gpu_s_per_1M / a.gpu_s_per_1M > 1.1;
      return `<tr><td class="l">${r.coord}</td><td>${tt(a)}</td><td>${tt(b)}</td><td>${tt(c)}</td><td>${fmt(a.tok_s_gpu, 0)} / ${fmt(b.tok_s_gpu, 0)} / ${fmt(c.tok_s_gpu, 0)}</td><td>${fmt(a.gpu_s_per_1M, 1)} / ${fmt(b.gpu_s_per_1M, 1)} / ${fmt(c.gpu_s_per_1M, 1)}</td><td${big ? ' class="best"' : ""}>${rat(b.gpu_s_per_1M, a.gpu_s_per_1M)}</td><td>${rat(c.gpu_s_per_1M, b.gpu_s_per_1M)}</td></tr>`; }).join("") +
    `</tbody></table><p class="src" style="padding:0 12px">共 ${rows.length} 个点；db5÷ad-hoc 大于 1.1 的格加粗。</p>`;
}, true);
reg("t_rungs", { pol: "unlocked" }, s => {
  const rows = D.rungs.filter(r => r.policy === s.pol);
  const nm = r => r.run.replace("EP64_agentx_", "").replace("_full_k8_", " · ").replace("_ep64", "").replace("owner_g8", "owner g8").replace("dp8", "DP attention（DP=EP）");
  const cols = ["R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "config_gap", "kernel_gap", "power_gap", "imbalance", "idle"];
  return `<table><thead><tr><th>EP64 运行（GPU·ms/输出 token）</th>` + cols.map(c => `<th>${c}</th>`).join("") + `</tr></thead><tbody>` +
    rows.map(r => `<tr><td>${nm(r)}</td>` + cols.map(c => `<td>${fmt(r[c], 4)}</td>`).join("") + `</tr>`).join("") + `</tbody></table>`;
}, true);

/* ================= 2d optimal decode (ideal64, main tree; data: build_decode_opt.py) ================= */
const DOPT_SER = [["agentx", 8, "--c-a", "solid"], ["agentx", 0, "--c-b", "solid"], ["v31", 8, "--c-a", "dashed"], ["v31", 0, "--c-b", "dashed"]];
// label one point on a line series (the key number of the chart)
function tag(ser, x, txt, pos) {
  const d = ser.data.find(p => p.value[0] === x);
  if (d) d.label = { show: true, position: pos || "top", formatter: txt, color: css("--fg"), fontSize: 12, fontWeight: 600 };
}
reg("dopt_front", {}, () => {
  const ser = [];
  for (const [t, k, col, dash] of DOPT_SER) {
    const pts = D.dopt_curves.filter(o => o.trace === t && o.k === k).sort((a, b) => a.c - b.c);
    if (!pts.length) continue;
    const s = line(`${TRN[t]} · k${k}`, css(col), pts.map(o => ({ x: o.user, y: o.out,
      tip: `c${o.c}（平均 batch ${fmt(o.batch, 0)}）<br>每用户 <b>${fmt(o.user, 1)}</b> tok/s · 每卡输出 <b>${fmt(o.out, 0)}</b> tok/s` })), { dash, symbol: k === 0 ? "circle" : "rect" });
    if (t === "agentx") { const last = pts[pts.length - 1]; tag(s, last.user, `k${k} ${fmt(last.out, 0)}`, k === 0 ? "top" : "bottom"); }
    ser.push(s);
  }
  return base({ xAxis: ax("log", "每用户 tok/s（1000 / TPOT p90，log）"), yAxis: yax("value", "输出 tok/s/GPU"), series: vline100(ser) });
});

const DBL = ["moe", "gemm", "attn", "indexer", "draft", "comm", "other"];
const DBLN = { moe: "MegaMoE", gemm: "GEMM", attn: "attention", indexer: "indexer", draft: "草稿", comm: "通信", other: "其他" };
const DBLC = { moe: "--c-a", gemm: "--c-c", attn: "--c-f", indexer: "--c-d", draft: "--c-g", comm: "--c-b", other: "--c-e" };
// bottleneck rate vs sustained limit: "mem 3.2/7.0 TB/s" or "cmp 2,666/2,778 TFLOPS"
const rateTxt = r => r.bound === "memory" ? `mem ${fmt(r.ach / 1000, 1)} / ${fmt(r.lim / 1000, 1)} TB/s` : `cmp ${fmt(r.ach, 0)} / ${fmt(r.lim, 0)} TFLOPS`;
// compact segment label: the rate and efficiency (limits are in the caption)
const rateShort = r => r.bound === "memory" ? `${fmt(r.ach / 1000, 1)} TB/s · ${fmt(r.ratio, 2)}` : `${fmt(r.ach, 0)} TF · ${fmt(r.ratio, 2)}`;
const rateCell = r => r.bound === "memory" ? `mem ${fmt(r.ach / 1000, 1)}/${fmt(r.lim / 1000, 1)}` : `cmp ${fmt(r.ach, 0)}/${fmt(r.lim, 0)}`;
const blkMain = (b, c) => D.dopt_blk.filter(r => r.block === b && r.c === c).sort((x, y) => y.share - x.share)[0];
reg("dopt_bd", { set: "agentx|8", view: "share" }, s => {
  const [t, k] = s.set.split("|");
  const rows = D.dopt_bd.filter(o => o.trace === t && o.k === +k).sort((a, b) => a.c - b.c);
  const abs = s.view === "abs", lab = t === "agentx" && k === "8";
  const blocks = DBL.filter(b => rows.some(o => o[b] > 0));
  const series = blocks.map(b => ({
    name: DBLN[b], type: "bar", stack: "a", barWidth: "70%", itemStyle: { color: css(DBLC[b]) },
    data: rows.map(o => {
      const sh = o[b] / o.step * 100, r = lab ? blkMain(b, o.c) : null;
      return { value: abs ? o[b] : sh,
        label: r && !abs && sh >= 9 ? { show: true, position: "inside", fontSize: 10, color: "#fff", formatter: rateShort(r) } : undefined,
        tip: `<b>${DBLN[b]}</b> · c${o.c}<br>${fmt(o[b], 2)} ms · 占一步 ${fmt(sh, 1)}%` + (r ? `<br>${rateTxt(r)} · R4a ÷ 实测 <b>${fmt(r.ratio, 2)}</b>` : "") };
    }),
    tooltip: { formatter: p => p.data.tip } }));
  const stepTxt = v => fmt(v, v < 10 ? 2 : 1);
  return base({ grid: { left: 110, right: 28, top: 50, bottom: 50 },
    legend: { type: "scroll", top: 8, left: 8, right: 8, data: blocks.map(b => DBLN[b]), textStyle: { color: css("--fg"), fontSize: 12 }, itemWidth: 22, itemHeight: 10 },
    yAxis: ax("category", "并发 c · 整步 ms", { data: rows.map(o => `c${o.c} · ${stepTxt(o.step)}`), inverse: true, nameGap: 92, axisLabel: { color: css("--muted"), fontSize: 11, interval: 0 } }),
    xAxis: abs ? ax("value", "每步 wall ms") : ax("value", "占一步 %", { max: 100 }), series });
});

const BKN = { mega_moe: "MegaMoE", single_gemm: "GEMM", flashinfer_attn_rect: "草稿 attention", fused_block_indexer_decode: "indexer",
  sparse_shared_kv_mqa_attention: "MSA2 decode attention", qk_norm_rope_fp8_kv_write: "qk norm + rope + KV 写入", residual_rms_norm: "residual RMSNorm" };
reg("t_dopt_bound", {}, () => {
  const loads = [...new Set(D.dopt_bound.map(r => r.c))].sort((a, b) => a - b);
  // rows that matter: kind × bound with >= 1% of the step at some load (smaller rows are left out)
  const keys = [...new Set(D.dopt_bound.filter(r => r.share >= 1).map(r => r.kind))];
  const tot = k => D.dopt_bound.filter(r => r.kind === k).reduce((a, r) => a + r.share, 0);
  keys.sort((a, b) => tot(b) - tot(a));
  const comp = c => D.dopt_bound.filter(r => r.c === c && r.bound === "compute").reduce((a, r) => a + r.share, 0);
  const cell = r => {
    if (!r) return "<td>—</td>";
    const e = r.ratio, col = e >= 0.9 ? "var(--c-c)" : e < 0.6 ? "var(--c-b)" : "var(--fg)";
    return `<td title="占一步 ${fmt(r.share, 1)}% · FLOPs/byte ${fmt(r.fpb, 0)}${r.over > 0 ? ` · ${fmt(r.over, 1)}% 的时间在快于上限的叶子里` : ""}">` +
      `${rateCell(r)}${r.over > 0 ? " ⚑" : ""} · <b style="color:${col}">${fmt(e, 2)}</b><br><span style="color:var(--muted)">${fmt(r.share, 1)}%</span></td>`;
  };
  let h = `<table><thead><tr><th class="l">kernel</th>` + loads.map(c => `<th>c${c}</th>`).join("") + `</tr></thead><tbody>`;
  for (const k of keys) {
    const at = c => D.dopt_bound.filter(r => r.kind === k && r.c === c).sort((x, y) => y.share - x.share)[0];
    h += `<tr><td class="l">${BKN[k] || k}</td>` + loads.map(c => cell(at(c))).join("") + `</tr>`;
  }
  h += `<tr style="background:var(--tag)"><td class="l">算力受限合计</td>` + loads.map(c => `<td><b>${fmt(comp(c), 0)}%</b></td>`).join("") + `</tr>`;
  return h + `</tbody></table><p class="src" style="padding:0 12px">每格：瓶颈资源的实际速率 / sustained 上限（mem = 访存受限，TB/s；cmp = 算力受限，TFLOPS）· <b>R4a ÷ 实测</b>，下行为占一步的比例；悬停看 FLOPs/byte。速率 = 叶子 FLOPs 或 HBM bytes × 层数 ÷ B200 kernel 时间。⚑：部分叶子快于 sustained 上限（GEMM 有 1.5–4.3% 的时间，按行汇总后仍低于上限），R4a 在这些叶子上封顶为实测。只列在某个 c 占一步 ≥ 1% 的 kernel。</p>`;
}, true);

const SPK = [0, 1, 2, 3, 4, 5, 6, 8];
const SPC = { 0: "--c-b", 1: "--c-e", 2: "--c-g", 3: "--c-c", 4: "--c-d", 5: "--c-f", 6: "--c-h", 8: "--c-a" };
reg("dopt_spec", {}, () => {
  const ser = [];
  for (const k of SPK) {
    const pts = D.dopt_spec.filter(o => o.k === k).sort((a, b) => a.c - b.c);
    const s = line(k === 8 ? "k8" : `k${k}`, css(SPC[k]), pts.map(o => ({ x: o.user, y: o.out,
      tip: `c${o.c}<br>每用户 <b>${fmt(o.user, 1)}</b> tok/s · 每卡输出 <b>${fmt(o.out, 0)}</b> tok/s` })),
      { width: k === 8 || k === 3 || k === 0 ? 2.6 : 1.5, dash: k === 0 ? "dashed" : "solid" });
    const p7 = pts.find(o => o.c === 7168);
    if (p7 && (k === 3 || k === 8)) tag(s, p7.user, `k${k} c7168 ${fmt(p7.out, 0)}`, k === 3 ? "top" : "bottom");
    ser.push(s);
  }
  return base({ xAxis: ax("log", "每用户 tok/s（1000 / TPOT p90，log）"), yAxis: yax("value", "输出 tok/s/GPU"), series: vline100(ser) });
});
reg("t_dopt_spec", {}, () => {
  const ks = SPK.filter(k => k > 0), loads = [...new Set(D.dopt_spec.filter(o => o.k > 0).map(o => o.c))].sort((a, b) => a - b);
  const at = (k, c) => D.dopt_spec.find(o => o.k === k && o.c === c);
  let h = `<table><thead><tr><th>并发</th>` + ks.map(k => `<th>k${k}</th>`).join("") + `<th>最佳 k</th><th>最佳 ÷ k8</th></tr></thead><tbody>`;
  for (const c of loads) {
    const v = ks.map(k => at(k, c)), best = Math.max(...v.filter(Boolean).map(o => o.out)), bk = ks[v.findIndex(o => o && o.out === best)], r8 = at(8, c);
    h += `<tr><td>c${c}</td>` + v.map(o => o ? `<td${o.out === best ? ' class="best"' : ""}>${fmt(o.out, 0)}</td>` : "<td>—</td>").join("") +
      `<td>k${bk}</td><td>${r8 ? (best >= r8.out ? "+" : "") + fmt((best / r8.out - 1) * 100, 1) + "%" : "—"}</td></tr>`;
  }
  return h + `</tbody></table><p class="src" style="padding:0 12px">每卡输出 tok/s，每行最高的加粗；“—”为未运行。</p>`;
}, true);


showRoute();
bindBdClick();
const _r = render; render = function (id) { _r(id); if (id === "pf_bd") bindBdClick(); if (id === "dec_bd") bindDecClick(); };
window.addEventListener("hashchange", () => { bindBdClick(); bindDecClick(); });
bindDecClick();
document.querySelectorAll("details").forEach(d => d.addEventListener("toggle", () => { if (d.open) renderVisible(false); }));

