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

/* ---------- shared prefill vocabulary ---------- */
const LAYS = ["virtual", "dp8", "pp8", "pp2dp4", "pp4dp2_late_even", "pp2dp4_late_even", "pp1dp8_late_even", "owner_g4", "owner_g8", "cp1", "cp2", "cp4", "cp8", "tp8"];
const PTN = { ttft: "TTFT 1 s", sat: "饱和" };
const TRN = { agentx: "AgentX", v31: "TraceLab v3.1" };
const STY = {
  virtual: ["--fg", { dash: [6, 4], width: 2.5, symbol: "diamond", size: 9 }],
  dp8: ["--c-a", {}], pp8: ["--c-b", {}],
  owner_g4: ["--c-c", {}], owner_g8: ["--c-c", { dash: "dashed", symbol: "rect" }],
  cp1: ["--c-f", {}], cp2: ["--c-f", { dash: "dashed", symbol: "rect" }], cp4: ["--c-f", { dash: "dotted", symbol: "triangle" }], cp8: ["--c-f", { dash: [10, 3, 2, 3], symbol: "diamond" }],
  tp8: ["--c-d", {}],
  pp2dp4: ["--c-h", { symbol: "triangle" }], pp1dp8_late_even: ["--c-g", { symbol: "rect" }], pp4dp2_late_even: ["--c-e", { dash: "dashed", symbol: "rect" }], pp2dp4_late_even: ["--c-h", { dash: "dashed", symbol: "rect" }],
};
const effPick = (trace, pt) => D.eff.filter(o => o.trace === trace && o.pt === pt).sort((a, b) => LAYS.indexOf(a.layout) - LAYS.indexOf(b.layout));
const ttftOf = (trace, lay, pt) => D.ttft.find(t => t.trace === trace && t.layout === lay && t.pt === pt);
const kindOf = (run, cat) => D.eff_kinds.find(x => x.run === run && x.cat === cat);
const CATS = ["moe", "gemm", "attn", "idx", "other", "comm"];
const CATN = { moe: "MegaMoE", gemm: "GEMM", attn: "attention", idx: "indexer", other: "other", comm: "通信", idle: "idle（R0−R1）", imb: "不均衡（R1−R2）", r6: "未分类 R6†" };
const CATC = { moe: "--c-a", gemm: "--c-c", attn: "--c-f", idx: "--c-d", other: "--c-e", comm: "--c-b", idle: "--c-g", imb: "--c-h", r6: "--muted" };
const BOUND = { compute: "算力", memory: "访存", "compute/memory": "算力/访存", network: "网络" };
const xlab = o => `${o.layout === "virtual" ? "ideal" : o.name.replace(" late+even", "\nlate+even")}\nc${o.c}`;

const PTK = { ttft: "TTFT 1 s", sat: "saturation" };
const hybOf = (trace, lay, pt) => D.hyb.find(h => h.trace === trace && h.layout === lay && h.pt === pt);
// work-point throughput (step1 protocol: 1-3 h window, 1 s point interpolated): hybrids from D.hyb, everything else from D.ops
const opsOf = (trace, lay, pt) => { const h = lay !== "pp8" ? hybOf(trace, lay, pt) : null; return h || D.ops.find(x => x.trace === trace && x.layout === lay && x.pt === pt) || null; };
const rpsOf = (trace, lay, pt) => { const o = opsOf(trace, lay, pt); return o ? o.rps : null; };
const tpsOf = (trace, lay, pt) => { const o = opsOf(trace, lay, pt); return o ? o.tps : null; };
const TPSN = "实际计算 prefill tok/s（含 miss 重算）";
const cmpName = o => o.layout === "pp8" && o.trace === "agentx" ? "PP8（db7 step1）" : o.name;
const RULEN = { "observed peak": "观测峰：该部署的忙碌率始终低于 94%，取观测到的最高 req/s" };
const driftTxt = d => d == null ? "" : `半窗漂移 ${fmt(d, 1)}%`;
const HYB_COL = { pp8: "--c-b", pp4dp2: "--c-e", pp2dp4: "--c-h", pp1dp8: "--c-g" };
const HYB_BASE = ["pp8", "pp4dp2", "pp2dp4", "pp1dp8"], HYB_VAR = ["", "_late_even"];
/* ================= 0 overview ================= */
reg("ov_sc", { pt: "ttft", trace: "agentx" }, s => {
  const ser = effPick(s.trace, s.pt).map(o => {
    const t = ttftOf(s.trace, o.layout, s.pt), rp = rpsOf(s.trace, o.layout, s.pt), [c, st] = STY[o.layout];
    if (!t || rp == null) return null;
    const nm = o.layout === "virtual" ? "ideal" : cmpName(o);
    return { name: nm, type: "scatter", symbol: st.symbol || "circle", symbolSize: o.layout === "virtual" ? 16 : 13,
      itemStyle: { color: css(c), borderColor: css("--surface"), borderWidth: 1 },
      label: { show: true, position: { pp2dp4_late_even: "left", pp4dp2_late_even: "bottom", pp1dp8_late_even: "bottom", pp2dp4: "top", virtual: "right" }[o.layout] || "right", formatter: nm, color: css("--fg"), fontSize: 11 },
      data: [{ value: [t.p50, rp] }],
      tooltip: { formatter: () => `<b>${nm}</b> · ${o.ep} · ${TRN[s.trace]} ${PTN[s.pt]}<br>每卡 <b>${fmt(rp, 3)}</b> req/s（工作点，1–3 h 窗口）<br>TTFT p50 / p90 / p99 <b>${fmt(t.p50, 2)} / ${fmt(t.p90, 2)} / ${fmt(t.p99, 1)} s</b>（c${t.c}）` + (t.drift != null ? `<br>${driftTxt(t.drift)}` : "") + (o.R0 != null ? `<br>成本拆解：R0 ${fmt(o.R0, 1)} GPU·s/1M（Analyzer 点 c${o.c}，整次运行窗口）` : "") } };
  }).filter(Boolean);
  // hybrids without Analyzer (v6 schedulers, DP8 + 新调度): translucent markers, no breakdown
  for (const h of D.hyb.filter(h => h.trace === s.trace && h.pt === s.pt && h.var === "_late_even" && !D.eff.some(o => o.trace === s.trace && o.layout === h.layout && o.pt === s.pt))) {
    const col = css(HYB_COL[h.base]);
    ser.push({ name: h.name, type: "scatter", symbol: "rect", symbolSize: 13, itemStyle: { color: col, opacity: 0.55, borderColor: col, borderWidth: 1.5 },
      label: { show: true, position: "right", formatter: h.name, color: css("--fg"), fontSize: 11 }, data: [{ value: [h.p50, h.rps] }],
      tooltip: { formatter: () => `<b>${h.name}</b> · ${TRN[s.trace]} ${PTN[s.pt]} · 无 Analyzer<br>每卡 <b>${fmt(h.rps, 3)}</b> req/s<br>TTFT p50 / p90 / p99 <b>${fmt(h.p50, 2)} / ${fmt(h.p90, 2)} / ${fmt(h.p99, 1)} s</b>（c${h.c_lo === h.c_hi ? h.c_lo : h.c_lo + "–" + h.c_hi}）<br>${driftTxt(h.drift)}` } });
  }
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

/* ================= overview: cost table + v6 floor table ================= */
reg("t_cost", {}, () => {
  const GPUH = 8, PROMPT = 197483, OUT = 601, P_IN = 0.80, P_CACHE = 0.05, P_OUT = 3.10;
  const pre = (lay, pt) => { const o = opsOf("v31", lay, pt), t = ttftOf("v31", lay, pt) || (D.hyb.find(h => h.trace === "v31" && h.layout === lay && h.pt === pt)); return { o, drift: o.drift != null ? o.drift : t && t.drift, usd: GPUH / 3600 / o.rps * 1000, comp: o.tps / o.rps }; };
  const dec = (lay, ep, c) => { const d = D.decode_db7.find(x => x.trace === "v31" && x.layout === lay && x.ep === ep && x.k === 8 && x.c === c); return { d, usd: d.usd * GPUH / 4 }; };
  const orIn = comp => (comp * P_IN + (PROMPT - comp) * P_CACHE) / 1e6 * 1000, orOut = OUT * P_OUT / 1e6 * 1000;
  const sc = [
    ["1 s 点", "PP2×DP4（v6）", pre("pp2dp4_late_even", "ttft"), "owner g8 EP8 c64", dec("owner_g8", 8, 64)],
    ["饱和点", "PP2×DP4（v6）", pre("pp2dp4_late_even", "sat"), "owner g8 EP8 c64", dec("owner_g8", 8, 64)],
    ["饱和点 + 宽 EP <span class=\"st est\">ESTIMATED</span>", "PP2×DP4（v6）", pre("pp2dp4_late_even", "sat"), "DP=EP EP64 c2048", dec("dp8", 64, 2048)],
  ];
  let h = `<table><thead><tr><th class="l">场景</th><th class="l">prefill 部署</th><th>新算 token<br>/请求</th><th>prefill<br>美元</th><th class="l">decode 部署</th><th>decode<br>美元</th><th>自建合计</th><th>OpenRouter<br>输入</th><th>OpenRouter<br>输出</th><th>OpenRouter<br>合计</th><th>自建 ÷<br>OpenRouter</th></tr></thead><tbody>`;
  for (const [name, pn, p, dn, d] of sc) {
    const tot = p.usd + d.usd, i = orIn(p.comp), or = i + orOut;
    h += `<tr><td class="l">${name}</td><td class="l">${pn}</td><td>${fmt(p.comp, 0)}</td><td>${fmt(p.usd, 3)}</td><td class="l">${dn}</td><td>${fmt(d.usd, 3)}</td><td><b>${fmt(tot, 3)}</b></td><td>${fmt(i, 2)}</td><td>${fmt(orOut, 2)}</td><td>${fmt(or, 2)}</td><td><b>${fmt(tot / or * 100, 1)}%</b></td></tr>`;
  }
  return h + `</tbody></table>`;
}, true);
reg("t_floor", {}, () => {
  const rows = [["PP2×DP4", "pp2dp4_late_even", "无下限"], ["PP2×DP4", "pp2dp4_late_even_fl1024", "1024"], ["PP2×DP4", "pp2dp4_late_even_fl2048", "2048"], ["PP2×DP4", "pp2dp4_late_even_fl3072", "3072"], ["PP2×DP4", "pp2dp4_late_even_fl4096", "4096"], ["PP4×DP2", "pp4dp2_late_even_fl2048", "2048"], ["PP4×DP2", "pp4dp2_late_even_fl4096", "4096"]];
  const g = (l, pt) => D.hyb_floor.find(r => r.layout === l && r.pt === pt) || {};
  const best = { "PP2×DP4": "pp2dp4_late_even_fl2048", "PP4×DP2": "pp4dp2_late_even_fl4096" };
  return `<table><thead><tr><th class="l">布局</th><th>每 rank 下限（token）</th><th>1 s 点 req/s</th><th>1 s 点 TTFT p99（s）</th><th>饱和点 req/s</th><th>饱和点 TTFT p99（s）</th></tr></thead><tbody>` +
    rows.map(([n, l, f]) => `<tr${best[n] === l ? ' style="background:var(--tag)"' : ""}><td class="l">${n}</td><td>${f}</td><td>${fmt(g(l, "ttft").rps, 3)}</td><td>${fmt(g(l, "ttft").p99, 1)}</td><td>${fmt(g(l, "sat").rps, 3)}</td><td>${fmt(g(l, "sat").p99, 1)}</td></tr>`).join("") + `</tbody></table>`;
}, true);

/* ================= 1a prefill comparison ================= */
/* hybrids: PP x DP with late binding / even rank split (wt-m4-pphybrid, results_hybrid_r3 + opt_r3, db8all); AgentX only.
   Hybrid points with Analyzer results are ordinary D.eff rows (hyb: true). The other variants come from D.hyb (req/s, TTFT only). */
const HYB_SHOW = ["pp8", "pp4dp2", "pp2dp4", "pp4dp2_late_even", "pp2dp4_late_even", "pp1dp8_late_even"];           // extra bars (no Analyzer): PP8 same-DB reference, base layouts
const hybSort = (a, b) => HYB_BASE.indexOf(a.base) - HYB_BASE.indexOf(b.base) || HYB_VAR.indexOf(a.var) - HYB_VAR.indexOf(b.var);
const hasEff = (h, trace) => h.layout !== "pp8" && D.eff.some(o => o.trace === trace && o.layout === h.layout && o.pt === h.pt);
// hybrid variants without Analyzer; all = every variant (table), otherwise only the bars shown in the chart
const hybExtra = (s, all) => D.hyb.filter(h => h.trace === s.trace && h.pt === s.pt && !hasEff(h, s.trace) && (all || (HYB_SHOW.includes(h.layout) && h.layout !== "pp8")) ).concat(all ? [] : D.hyb.filter(h => h.trace === s.trace && h.pt === s.pt && h.layout === "pp8")).sort(hybSort);
const cmpLab = o => { const t = ttftOf(o.trace, o.layout, o.pt); return `${o.layout === "virtual" ? "ideal" : cmpName(o).replace("（db7 step1）", "\n（db7 step1）")}\nc${o.c}`; };
const cspan = h => h.c_lo === h.c_hi ? `${h.c_lo}` : `${h.c_lo}–${h.c_hi}`;
const winNote = trace => "比较部署以每卡 req/s 为准。吞吐类数字（每卡 req/s、实际计算 prefill tok/s）和 TTFT 一律是 step1 工作点口径：" + (trace === "v31" ? "2–4 h 窗口（4 h 运行，trace v31w300r10）" : "1–3 h 窗口") + "，1 s 点是两个 C 之间按 TTFT 均值线性插值，饱和点是 summarize.select 选出的 C。实际计算 prefill tok/s 只数真正算了的 prefill token，前缀命中越差算得越多，这一列越高，所以它只反映命中率与重算量，不能用来判断哪个部署更好；“每请求实际计算 token”= tok/s ÷ req/s，直接给出命中差异。" + (trace === "v31" ? "TraceLab v3.1 的 R0 – R6 同样按整个 4 h 运行的窗口算；半窗漂移 = 后半窗相对前半窗的 req/s 变化，悬停可看。" : "R0 – R6 与 kernel breakdown 是 Analyzer 按整次运行窗口（含 0–1 h 预热和收尾）算的成本拆解，取效率点的 C（1 s 点取离得更近的那个 C），与吞吐列的窗口不同，二者不可互换。");
const IDEAL_NOTE = "ideal：packed complete requests、65,536 rows、infinite HBM（<code>ideal_points.csv</code> 的 pricing 列）的虚拟八卡设备，吞吐列取该文件的闭环重放，没有通信、空闲和显存限制，是上界参照，不是可部署方案。";
const HYB_NOTE = "PP × DP 混合布局是 db8all 的 AgentX step1 重跑：基础版（请求绑定在一个 rank）加调度 v6；同库 PP8（db8all，2.058 / 2.608 req/s）是它们的对照，主表里的 “PP8（db7 step1）”（2.027 / 2.569）是另一条 lane 的运行，两者不要混用：混合布局只和同库 PP8 比。";
function effTable(s) {
  const ideal = effPick(s.trace, s.pt).find(o => o.layout === "virtual");
  const rows = effPick(s.trace, s.pt).slice().sort((a, b) => (a.layout === "virtual" ? -1 : b.layout === "virtual" ? 1 : (rpsOf(s.trace, b.layout, s.pt) || 0) - (rpsOf(s.trace, a.layout, s.pt) || 0)));
  const ex = hybExtra(s, true);
  const bestRps = Math.max(...rows.filter(o => o.layout !== "virtual").map(o => rpsOf(s.trace, o.layout, s.pt) || 0), ...ex.filter(x => x.layout !== "pp8").map(x => x.rps));
  let h = `<table><thead><tr><th>部署</th><th class="l">EP</th><th>c（Analyzer / 吞吐）</th><th>每卡<br>req/s</th><th>TTFT（s）<br>p50 / p90 / p99</th><th>半窗<br>漂移 %</th><th>实际计算<br>prefill tok/s</th><th>每请求实际<br>计算 token</th><th>R0<br>GPU·s/1M</th><th>R2</th><th>R4a</th><th>R5</th><th>R6</th><th>R0<br>÷ ideal</th><th>R6<br>÷ ideal</th></tr></thead><tbody>`;
  for (const o of rows) {
    const t = ttftOf(s.trace, o.layout, s.pt), isI = o.layout === "virtual", rp = rpsOf(s.trace, o.layout, s.pt), tp = tpsOf(s.trace, o.layout, s.pt);
    h += `<tr${isI ? ' style="background:var(--tag)"' : ""}><td>${isI ? "<b>ideal</b>" : cmpName(o)}</td><td class="l">${o.ep}</td><td>${o.c} / ${t ? t.c : "—"}</td>` +
      `<td${rp != null && rp === bestRps && !isI ? ' class="best"' : ""}>${rp == null ? "—" : fmt(rp, 3)}</td><td>${t ? `${fmt(t.p50, 2)} / ${fmt(t.p90, 2)} / ${fmt(t.p99, 1)}` : "—"}</td><td>${t && t.drift != null ? fmt(t.drift, 1) + "" : "—"}</td>` +
      `<td>${tp == null ? "—" : fmt(tp, 0)}</td><td>${tp == null || !rp ? "—" : fmt(tp / rp, 0)}</td>` +
      `<td>${fmt(o.R0, 1)}</td>` + ["R2", "R4a", "R5", "R6"].map(k => `<td>${fmt(o[k], 1)}${k === "R6" && o.layout === "pp8" ? "†" : ""}</td>`).join("") +
      `<td>${fmt(o.R0 / ideal.R0, 2)}×</td><td>${fmt(o.R6 / ideal.R6, 2)}×</td></tr>`;
  }
  h += `</tbody></table><p class="src" style="padding:0 12px">表按每卡 req/s 降序（ideal 置顶，最高的真实部署加粗）。${IDEAL_NOTE}</p>`;
  if (ex.length) {
    h += `<p class="src" style="padding:0 12px"><b>${s.trace === "v31" ? "PP × DP 混合（基础版与调度 v6）" : "PP × DP 的其余点（同库 PP8、基础版）"}</b>只有 req/s 与 TTFT，Analyzer 没跑。基础版：请求在进入时绑定到一个 rank；v6：共享队列加晚绑定与每 rank 下限的 even 切分（见 1a 下方“PP × DP 混合”）。</p>` +
      `<table><thead><tr><th>变体</th><th>c（TTFT 区间）</th><th>每卡 req/s</th><th>TTFT（s）<br>p50 / p90 / p99</th><th>实际计算<br>prefill tok/s</th><th>每请求实际<br>计算 token</th><th>busy %</th><th>半窗漂移 %</th></tr></thead><tbody>` +
      ex.map(x => `<tr><td>${x.layout === "pp8" ? "PP8（同库 db8all）" : x.name}</td><td>${cspan(x)}</td><td${x.rps === bestRps ? ' class="best"' : ""}>${fmt(x.rps, 3)}</td><td>${fmt(x.p50, 2)} / ${fmt(x.p90, 2)} / ${fmt(x.p99, 1)}</td><td>${fmt(x.tps, 0)}</td><td>${fmt(x.tps / x.rps, 0)}</td><td>${fmt(x.busy, 1)}</td><td>${fmt(x.drift, 1)}</td></tr>`).join("") + `</tbody></table>`;
  }
  return h + `<p class="src" style="padding:0 12px">${winNote(s.trace)}</p>` + (s.trace === "agentx" ? `<p class="src" style="padding:0 12px">${HYB_NOTE}</p>` : "");
}
reg("pf_cmp", { m: "rps", pt: "ttft", trace: "agentx" }, s => {
  const rows = effPick(s.trace, s.pt), tb = document.getElementById("t_eff"); if (tb) tb.innerHTML = effTable(s);
  // extra bars (no Analyzer) only for req/s and TTFT; they sit right after PP8
  const ex = (s.m === "rps" || s.m === "ttft" || s.m === "tps") ? hybExtra(s, false) : [];
  const items = [];
  for (const o of rows) { items.push({ o }); if (o.layout === "pp8") ex.forEach(h => items.push({ h })); }
  const nm2 = n => n.replace("（同 DB 对照）", "\n同 DB 对照");
  const cats = items.map(it => it.o ? cmpLab(it.o) : `${it.h.layout === "pp8" ? "PP8\n（同库 db8all）" : nm2(it.h.name)}\nc${cspan(it.h)}`);
  const ttftEff = it => it.o ? ttftOf(s.trace, it.o.layout, s.pt) : it.h;
  const tipBase = it => { const o = it.o, h = it.h;
    if (h) return `<b>${h.layout === "pp8" ? "PP8（同库 db8all）" : h.name}</b> · 无 Analyzer · c${cspan(h)}<br>每卡 <b>${fmt(h.rps, 3)}</b> req/s · 实际计算 ${fmt(h.tps, 0)} prefill tok/s（每请求 ${fmt(h.tps / h.rps, 0)} token）<br>TTFT 均值 ${fmt(h.mean, 2)} s · p50 / p90 / p99 ${fmt(h.p50, 2)} / ${fmt(h.p90, 2)} / ${fmt(h.p99, 1)} s · busy ${fmt(h.busy, 1)}%<br>${driftTxt(h.drift)}`;
    const t = ttftOf(s.trace, o.layout, s.pt), rp = rpsOf(s.trace, o.layout, s.pt);
    return `<b>${o.layout === "virtual" ? "ideal（packed、65,536 rows、infinite HBM）" : cmpName(o)}</b> · ${o.ep}<br>工作点：每卡 <b>${rp != null ? fmt(rp, 3) : "—"}</b> req/s` + (tpsOf(s.trace, o.layout, s.pt) != null ? ` · 实际计算 ${fmt(tpsOf(s.trace, o.layout, s.pt), 0)} prefill tok/s（每请求 ${rp ? fmt(tpsOf(s.trace, o.layout, s.pt) / rp, 0) : "—"} token）` : "") + `<br>Analyzer 点 c${o.c}（整次运行窗口）：R0 ${fmt(o.R0, 1)} GPU·s/1M` + (t ? `<br>TTFT p50 / p90 / p99 ${fmt(t.p50, 2)} / ${fmt(t.p90, 2)} / ${fmt(t.p99, 1)} s（c${t.c}）` + (t.drift != null ? `<br>${driftTxt(t.drift)}` : "") + (t.rule ? `<br>${RULEN[t.rule] || t.rule}` : "") : ""); };
  const colOf = it => css(it.o ? STY[it.o.layout][0] : HYB_COL[it.h.base]);
  const itemStyle = it => it.h ? { color: colOf(it), opacity: 0.5, borderColor: colOf(it), borderWidth: 1.5 } : { color: colOf(it) };
  let series, yAxis;
  if (s.m === "ttft") {
    series = [["p50", "--c-a"], ["p90", "--c-d"], ["p99", "--c-b"]].map(([k, c]) => ({ name: `TTFT ${k}`, type: "bar", itemStyle: { color: css(c) },
      data: items.map(it => { const t = ttftEff(it); return { value: t ? t[k] : null, tip: tipBase(it) }; }),
      tooltip: { formatter: p => `TTFT ${k} <b>${fmt(p.value, 2)} s</b><br>${p.data.tip}` } }));
    yAxis = yax("log", "TTFT（s，log）");
  } else {
    const val = it => s.m === "r0" ? (it.o ? it.o.R0 : null) : s.m === "tps" ? (it.o ? tpsOf(s.trace, it.o.layout, s.pt) : it.h.tps) : (it.o ? rpsOf(s.trace, it.o.layout, s.pt) : it.h.rps);
    const dg = s.m === "rps" ? 3 : s.m === "r0" ? 1 : 0;
    const nm = { r0: "R0（GPU·s / 1M prefill token）", tps: TPSN, rps: "每卡 req/s" }[s.m];
    // one series per deployment so the legend can hide / show each bar
    series = items.map((it, i) => ({ name: it.o ? (it.o.layout === "virtual" ? "ideal" : cmpName(it.o)) : (it.h.layout === "pp8" ? "PP8（同库 db8all）" : it.h.name + "（无 Analyzer）"),
      type: "bar", stack: "a", barWidth: "55%",
      data: items.map((_, j) => j === i && val(it) != null ? { value: val(it), tip: tipBase(it), itemStyle: itemStyle(it) } : { value: null }),
      label: { show: true, position: "top", color: css("--fg"), fontSize: 11, formatter: p => p.value == null ? "" : fmt(p.value, dg) },
      tooltip: { formatter: p => p.data.tip }, itemStyle: itemStyle(it) })).filter((_, i) => val(items[i]) != null);
    yAxis = yax("value", { r0: "GPU·s / 1M prefill token", tps: "实际计算 prefill tok/s/GPU", rps: "req/s/GPU" }[s.m]);
  }
  return base({ xAxis: ax("category", "", { data: cats, axisLabel: { color: css("--muted"), fontSize: 11, interval: 0 } }), yAxis, series, grid: { left: 80, right: 28, top: 50, bottom: 70 } });
});

/* ================= 1a TP8 indexer split (wt-m4-idxsplit FINAL.md §5.1) ================= */
const IDXS = [ // trace, point, mode, C, req/s/GPU, p50, p90, p99 (ms)
  ["agentx", "TTFT 1 s", "replicated", "152–156", 0.8505, 393, 1639, 11147], ["agentx", "TTFT 1 s", "rows", "168–172", 0.9622, 384, 1752, 11553],
  ["agentx", "饱和", "replicated", "256", 1.1724, 10783, 23287, 38056], ["agentx", "饱和", "rows", "272", 1.2690, 10636, 19540, 31547],
];
reg("pf_idx", { trace: "agentx" }, s => {
  const rows = IDXS.filter(r => r[0] === s.trace), pts = [...new Set(rows.map(r => r[1]))];
  return base({ xAxis: ax("category", "", { data: pts }), yAxis: yax("value", "req/s/GPU"),
    series: [["replicated", "--c-e"], ["rows", "--c-a"]].map(([m, c]) => ({ name: m, type: "bar", barGap: "10%", itemStyle: { color: css(c) },
      label: { show: true, position: "top", color: css("--fg"), fontSize: 11, formatter: p => fmt(p.value, 4) },
      data: pts.map(pt => { const r = rows.find(x => x[1] === pt && x[2] === m), b = rows.find(x => x[1] === pt && x[2] === "replicated");
        return { value: r[4], tip: `<b>TP8 · ${m}</b> · ${TRN[s.trace]} ${pt} · C ${r[3]}<br>每卡 <b>${fmt(r[4], 4)}</b> req/s` + (m === "rows" ? `（相对 replicated ${r[4] >= b[4] ? "+" : ""}${fmt((r[4] / b[4] - 1) * 100, 1)}%）` : "") + `<br>TTFT p50 / p90 / p99 ${fmt(r[5], 0)} / ${fmt(r[6], 0)} / ${fmt(r[7], 0)} ms` }; }),
      tooltip: { formatter: p => p.data.tip } })) });
});

/* ================= 1b kernel breakdown ================= */
function stackOf(o, rung) {
  // returns {cat: value}; obs = category R2 + idle + imbalance (sums to R0)
  const out = {};
  if (rung === "R6" && o.layout === "pp8") { out.r6 = o.R6; return out; }
  for (const c of CATS) {
    const k = kindOf(o.run, c); if (!k) continue;
    out[c] = rung === "obs" ? k.observed - k.routing_imbalance : k[rung];
  }
  if (rung === "obs") { out.idle = o.idle; out.imb = o.imbalance; }
  return out;
}
const RUNGN = { obs: "实测", R4a: "R4a（sustained 上限）", R5: "R5（规格峰值）", R6: "R6（必要工作）" };
/* achieved throughput per category: FLOPs = Analyzer necessary work (model.work) per 1M prefill token; see AUDIT.md */
const BD_LAY = ["pp8", "dp8", "pp1dp8_late_even", "pp2dp4_late_even", "pp4dp2_late_even", "virtual"];
const PK = D.peaks;
function achieved(o, c, seg) {
  // returns {kind:"tf"|"tb", v, peakPct, note} or null; seg = category GPU·s/1M (R2)
  const f = (D.flops[o.run] || {})[c], k = kindOf(o.run, c);
  if (!seg || !k) return null;
  if (f && f.flops > 0) return { kind: "tf", v: f.flops / seg / 1e12, flops: f.flops, note: "必要 FLOPs ÷ 实测 GPU 时间" };
  if (c === "gemm") return { kind: "tf", v: k.R5 * PK.fp8_tflops / seg, flops: k.R5 * PK.fp8_tflops * 1e12, note: "R5 反推（该部署无逐位置必要工作）：R5 × FP8 峰值 ÷ 实测" };
  if (c === "other") return { kind: "tb", v: k.R5 * PK.hbm_tbps / seg, note: "R5 反推：R5 × HBM 峰值 ÷ 实测（访存受限，近似）" };
  return null;
}
const achFmt = a => a ? (a.kind === "tf" ? `${fmt(a.v, 0)} TFLOPS` : `${fmt(a.v, 2)} TB/s`) : null;
const achPct = a => a ? a.v / (a.kind === "tf" ? PK.fp8_tflops : PK.hbm_tbps) * 100 : null;
reg("pf_bd", { pt: "ttft", trace: "agentx" }, s => {
  const rows = effPick(s.trace, s.pt).filter(o => BD_LAY.includes(o.layout)).sort((a, b) => BD_LAY.indexOf(a.layout) - BD_LAY.indexOf(b.layout));
  renderHeat(s);
  const stacks = rows.map(o => stackOf(o, "obs"));
  const tots = stacks.map(st => Object.values(st).reduce((a, b) => a + b, 0));
  const kern = rows.map((o, i) => tots[i] - (stacks[i].idle || 0) - (stacks[i].imb || 0));
  const flo = rows.map(o => { const f = D.flops[o.run] || {}; const cs = ["moe", "gemm", "attn", "idx"]; return cs.every(c => f[c] && f[c].flops > 0) ? cs.reduce((t, c) => t + f[c].flops, 0) : null; });
  const xmax = Math.ceil(Math.max(...tots) * 1.02 / 10) * 10, el = document.getElementById("pf_bd");
  const plotW = Math.max(200, (el ? el.clientWidth : 900) - 130 - 250);
  const name = o => o.layout === "virtual" ? "ideal" : o.name;
  const barSum = i => {
    const o = rows[i];
    return flo[i] != null
      ? `<br>本柱 ${fmt(tots[i], 1)} GPU·s/1M（= R0）· 平均 <b>${fmt(flo[i] / tots[i] / 1e12, 0)} TFLOPS</b>（含 idle 与不均衡）· 仅 kernel 时间 ${fmt(flo[i] / kern[i] / 1e12, 0)} TFLOPS<br>总必要 FLOPs ${fmt(flo[i] / 1e15, 1)} PFLOP / 1M token`
      : `<br>本柱 ${fmt(tots[i], 1)} GPU·s/1M（= R0）· 平均 TFLOPS：<b>n/a</b>（Analyzer 未给出该部署的逐位置必要 FLOPs）`;
  };
  const order = [...CATS, "imb", "idle"];
  const series = order.filter(c => stacks.some(st => st[c] != null && st[c] > 0)).map(c => ({
    name: CATN[c], type: "bar", stack: "a", barWidth: "56%", itemStyle: { color: css(CATC[c]) },
    label: { show: true, position: "inside", color: "#fff", fontSize: 11, formatter: p => p.data.lab || "" },
    data: rows.map((o, i) => {
      const v = stacks[i][c]; if (v == null) return { value: null };
      const k = kindOf(o.run, c), a = CATS.includes(c) ? achieved(o, c, v) : null;
      let tip = `<b>${name(o)}</b> · ${o.ep} · c${o.c} · ${PTN[s.pt]}<br><b style="color:${css(CATC[c])}">${CATN[c]}</b> <b>${fmt(v, 2)}</b> GPU·s/1M · 占本柱 ${fmt(v / tots[i] * 100, 1)}%`;
      if (a) tip += `<br>达到 <b>${achFmt(a)}</b>（${fmt(achPct(a), 0)}% 的 ${a.kind === "tf" ? `${PK.gpu} FP8 稠密峰值 ${fmt(PK.fp8_tflops, 0)} TFLOPS` : `HBM 峰值 ${PK.hbm_tbps} TB/s`}）<br><span style="color:${css("--muted")}">${a.note}</span>`;
      else if (CATS.includes(c)) tip += `<br>达到：<b>n/a</b>（该部署缺该类别的必要 FLOPs）`;
      if (k) tip += `<br>R4a÷实测 ${fmt(k.R4a / k.observed, 2)} · 瓶颈 ${BOUND[k.bound] || k.bound || "—"}`;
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
      formatter: p => { const i = p.data.tot; return `{b|${fmt(tots[i], 1)} GPU·s/1M}\n` + (flo[i] != null ? `{b|平均 ${fmt(flo[i] / tots[i] / 1e12, 0)} TFLOPS}` : `{m|平均 TFLOPS n/a}`); },
      rich: { b: { fontWeight: 600, color: css("--fg"), fontSize: 12 }, m: { color: css("--muted"), fontSize: 12 } } } });
  return base({ grid: { left: 130, right: 250, top: 50, bottom: 50 },
    legend: { type: "scroll", top: 8, left: 8, right: 8, data: series.slice(0, -1).map(x => x.name), textStyle: { color: css("--fg"), fontSize: 12 }, itemWidth: 22, itemHeight: 10 },
    yAxis: ax("category", "", { data: rows.map(o => `${name(o).replace(" late+even", "\nlate+even")}\nc${o.c}`), inverse: true, axisLabel: { color: css("--fg"), fontSize: 11, interval: 0, lineHeight: 15 } }),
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
  let h = `<table class="heat"><thead><tr><th class="l">类别 \\ 部署（${TRN[s.trace]} ${PTN[s.pt]}）</th>` + rows.map(o => `<th>${o.layout === "virtual" ? "ideal" : o.name}<br><span class="sub">${o.ep} · c${o.c}</span></th>`).join("") + `</tr></thead><tbody>`;
  for (const c of CATS) {
    h += `<tr><td class="l"><span class="dot" style="background:${css(CATC[c])}"></span>${CATN[c]}</td>`;
    for (const o of rows) {
      const k = kindOf(o.run, c);
      if (!k || !k.observed) { h += `<td class="na">—</td>`; continue; }
      const e = k.R4a / k.observed;
      h += `<td class="hc" data-run="${o.run}" data-cat="${c}" style="background:${heatColor(e)};color:${e > 0.6 ? "var(--surface)" : "var(--fg)"}" title="R4a ${fmt(k.R4a, 2)} ÷ 实测 ${fmt(k.observed, 2)}；kernel_gap ${fmt(k.kernel_gap, 2)}">${fmt(e, 2)}</td>`;
    }
    h += `</tr>`;
  }
  h += `<tr><td class="l"><b>整体</b> R4a ÷ R0</td>` + rows.map(o => `<td>${fmt(o.R4a / o.R0, 2)}</td>`).join("") + `</tr></tbody></table>`;
  el.innerHTML = h;
  el.querySelectorAll("td.hc").forEach(td => td.addEventListener("click", () => showDetail(td.dataset.run, td.dataset.cat)));
}
function showDetail(run, cat) {
  const el = document.getElementById("pf_detail"), o = D.eff.find(x => x.run === run), k = kindOf(run, cat);
  if (!el || !o || !k) return;
  const kl = D.eff_kindlv.filter(x => x.run === run && x.cat === cat).sort((a, b) => b.observed - a.observed);
  let h = `<h4>${o.layout === "virtual" ? "ideal" : o.name} · ${CATN[cat]} · ${TRN[o.trace]} ${PTN[o.pt]} c${o.c}</h4>` +
    `<p class="kv"><span>EP 宽度 <b>${o.ep}</b></span><span>瓶颈（抽样）<b>${BOUND[k.bound] || k.bound || "—"}</b></span><span>占 kernel 时间 <b>${fmt(k.share * 100, 1)}%</b></span>` +
    `<span>实测 <b>${fmt(k.observed, 2)}</b>（路由不均衡 ${fmt(k.routing_imbalance, 2)}）</span><span>R3 ${fmt(k.R3, 2)} · R4a ${fmt(k.R4a, 2)} · R5 ${fmt(k.R5, 2)} · R6 ${k.R6 == null ? "n/a†" : fmt(k.R6, 2)}</span>` +
    `<span>kernel_gap（R3−R4a）<b>${fmt(k.kernel_gap, 2)}</b></span><span>R4a ÷ 实测 <b>${fmt(k.R4a / k.observed, 2)}</b></span></p>`;
  h += `<table><thead><tr><th class="l">kernel（kind）</th><th>实测</th><th>R4a</th><th>R5</th><th>R6</th><th>kernel_gap</th><th>R4a ÷ 实测</th><th>占本类</th></tr></thead><tbody>` +
    kl.map(x => `<tr><td class="l"><code>${x.kind}</code></td><td>${fmt(x.observed, 3)}</td><td>${fmt(x.R4a, 3)}</td><td>${fmt(x.R5, 3)}</td><td>${x.R6 == null ? "n/a" : fmt(x.R6, 3)}</td><td>${fmt(x.kernel_gap, 3)}</td><td>${x.observed ? fmt(x.R4a / x.observed, 2) : "—"}</td><td>${fmt(x.observed / k.observed * 100, 1)}%</td></tr>`).join("") +
    `</tbody></table><p class="src">单位 GPU·s / 1M prefill token；kind 级数值由 locations.csv 逐位置相加，实测含路由不均衡。</p>`;
  el.innerHTML = h;
}
function bindBdClick() {
  const c = charts.pf_bd; if (!c || !c.inst || c.bound) return;
  c.inst.on("click", p => { if (p.data && p.data.run && CATS.includes(p.data.cat)) { showDetail(p.data.run, p.data.cat); document.getElementById("pf_detail").scrollIntoView({ behavior: "smooth", block: "nearest" }); } });
  c.bound = true;
}

/* ================= 1b' db7 -> db8 ================= */
const KCOL = ["--c-a", "--c-b", "--c-c", "--c-d", "--c-f", "--c-h", "--c-e", "--c-g", "--accent", "--warn", "--ok", "--bad"];
reg("pf_db8", { cat: "idx", pt: "ttft", trace: "agentx" }, s => {
  const rows = effPick(s.trace, s.pt).filter(o => !o.hyb);
  const sets = [["db7_attnbest", D.eff_db7, D.eff_kinds_db7, D.eff_kindlv_db7, 0.42], ["db8", D.eff, D.eff_kinds, D.eff_kindlv, 1]];
  const val = (kinds, kl, run, key) => s.cat === "all" ? ((kinds.find(k => k.run === run && k.cat === key) || {}).observed) : kl.filter(x => x.run === run && x.cat === s.cat && x.kind === key).reduce((a, x) => a + x.observed, 0) || null;
  const keys = s.cat === "all" ? CATS : [...new Set(D.eff_kindlv.concat(D.eff_kindlv_db7).filter(x => x.cat === s.cat && rows.some(o => o.run === x.run)).map(x => x.kind))]
    .sort((a, b) => D.eff_kindlv_db7.filter(x => x.kind === b && x.cat === s.cat).reduce((t, x) => t + x.observed, 0) - D.eff_kindlv_db7.filter(x => x.kind === a && x.cat === s.cat).reduce((t, x) => t + x.observed, 0));
  const series = [];
  keys.forEach((key, i) => {
    const color = css(s.cat === "all" ? CATC[key] : KCOL[i % KCOL.length]), nm = s.cat === "all" ? CATN[key] : key;
    for (const [db, E, K, KL, op] of sets) {
      series.push({ name: nm, type: "bar", stack: db, barGap: "12%", barWidth: "32%", itemStyle: { color, opacity: op },
        data: rows.map(o => { const run = o.run, v = val(K, KL, run, key);
          if (!v) return { value: null };
          const tot = keys.reduce((t, k2) => t + (val(K, KL, run, k2) || 0), 0), other = sets.find(x => x[0] !== db), ov = val(other[2], other[3], run, key);
          return { value: v, tip: `<b>${o.layout === "virtual" ? "ideal" : o.name}</b> · ${o.ep} · c${o.c} · ${TRN[s.trace]} ${PTN[s.pt]}<br>口径 <b>${db}</b><br><span style="color:${color}">■</span> ${nm} <b>${fmt(v, 3)}</b> GPU·s/1M prefill token<br>另一口径 ${other[0]}：${fmt(ov, 3)}` + (ov ? `（${db === "db8" ? "db8 ÷ db7ab" : "db7ab ÷ db8"} ${fmt(v / ov, 3)}）` : "") + `<br>本柱合计 ${fmt(tot, 2)}` };
        }), tooltip: { formatter: p => p.data.tip } });
    }
  });
  const t = document.getElementById("t_db8");
  return base({ grid: { left: 80, right: 28, top: 70, bottom: 50 },
    xAxis: ax("category", "", { data: rows.map(xlab), axisLabel: { color: css("--muted"), fontSize: 11, interval: 0 } }),
    yAxis: yax("value", "GPU·s / 1M prefill token（左柱 db7_attnbest，右柱 db8）"), series });
});
reg("t_db8", { trace: "agentx" }, s => {
  const rows = D.db8_compare.filter(r => r.trace === s.trace);
  const cell = (a, b, d) => `${fmt(a, d)} → <b>${fmt(b, d)}</b>`;
  return `<table><thead><tr><th class="l">部署</th><th>c</th><th>R0</th><th>R4a</th><th>R6</th><th>indexer 整类</th><th>block selection</th><th>prefill_fused 叶</th><th>attention</th></tr></thead><tbody>` +
    rows.map(r => `<tr><td class="l">${r.deployment}</td><td>${r.c}</td><td>${cell(r.R0_db7ab, r.R0_db8, 1)}</td><td>${cell(r.R4a_db7ab, r.R4a_db8, 1)}</td><td>${cell(r.R6_db7ab, r.R6_db8, 1)}</td><td>${cell(r.idx_db7ab, r.idx_db8, 1)} ${fmt((r.idx_db8 / r.idx_db7ab - 1) * 100, 1)}%</td><td>${cell(r.sel_db7ab, r.sel_db8, 1)}</td><td>${cell(r.pf_db7ab, r.pf_db8, 1)}</td><td>${cell(r.attn_db7ab, r.attn_db8, 1)}</td></tr>`).join("") +
    `</tbody></table><p class="src" style="padding:0 12px">db7_attnbest → db8（左 → 右），单位 GPU·s / 1M prefill token；ideal 不在 compare.csv 中。</p>`;
}, true);

/* ================= 1c ladder ================= */
const WF = [["idle", "R0", "R1"], ["imbalance", "R1", "R2"], ["config", "R2", "R3"], ["kernel", "R3", "R4a"], ["power", "R4a", "R4b"], ["hardware", "R4b", "R5"], ["redundant", "R5", "R6"]];
const WFN = { idle: "idle", imbalance: "不均衡", config: "config", kernel: "kernel", power: "power", hardware: "hardware", redundant: "非必要工作" };
reg("pf_wf", { lay: "dp8", pt: "ttft", trace: "agentx" }, s => {
  const o = D.eff.find(x => x.trace === s.trace && x.pt === s.pt && x.layout === s.lay);
  if (!o) return placeholder("无此点");
  const cats = ["R0 实际", ...WF.map(w => WFN[w[0]]), "R6 必要"];
  const baseV = [0], val = [o.R0], tips = [`R0 实际 <b>${fmt(o.R0, 1)}</b>（Analyzer 整次运行窗口）`];
  for (const [g, a, b] of WF) { const d = o[a] - o[b]; baseV.push(o[b]); val.push(d);
    tips.push(`${a} → ${b}：<b>${WFN[g]}</b> ${fmt(d, 2)} GPU·s/1M<br>占 R0 ${fmt(d / o.R0 * 100, 1)}%<br>${a} ${fmt(o[a], 1)} → ${b} ${fmt(o[b], 1)}` + (g === "imbalance" ? `<br>其中路由不均衡 ${fmt(o.imbalance_routing, 2)}` : "")); }
  baseV.push(0); val.push(o.R6); tips.push(`R6 必要工作 <b>${fmt(o.R6, 1)}</b>（R7 ${fmt(o.R7, 1)}）` + (o.layout === "pp8" ? "<br>PP8：集群级 R6" : ""));
  const nm = `${o.layout === "virtual" ? "ideal" : o.name} · ${o.ep} · c${o.c}`;
  return base({ legend: { show: true, top: 8, left: 8, data: [nm], textStyle: { color: css("--fg"), fontSize: 12 } },
    xAxis: ax("category", "", { data: cats, axisLabel: { color: css("--muted"), fontSize: 11, interval: 0 } }),
    yAxis: yax("value", "GPU·s / 1M prefill token"),
    series: [{ type: "bar", stack: "w", itemStyle: { color: "transparent" }, silent: true, data: baseV, tooltip: { show: false } },
      { name: nm, type: "bar", stack: "w", barWidth: "55%", data: val.map((v, i) => ({ value: v, tip: tips[i], itemStyle: { color: css(i === 0 || i === val.length - 1 ? "--accent" : "--c-b"), opacity: i === 0 || i === val.length - 1 ? 1 : 0.75 } })),
        label: { show: true, position: "top", color: css("--fg"), fontSize: 11, formatter: p => fmt(p.value, 1) }, tooltip: { formatter: p => `<b>${nm}</b><br>${p.data.tip}` } }] });
});
const ERUNGS = ["R0", "R2", "R3", "R4a", "R4b", "R5", "R6"];
const GAPNAME = { R2: "idle + imbalance", R3: "config", R4a: "kernel", R4b: "power", R5: "hardware", R6: "redundant" };
reg("f_eff", { trace: "agentx", pt: "sat", y: "abs" }, s => {
  const rows = effPick(s.trace, s.pt), ideal = rows.find(o => o.layout === "virtual");
  const ser = rows.map(o => {
    const [c, st] = STY[o.layout];
    const pts = ERUNGS.map((k, i) => {
      const v = o[k], iv = ideal[k], prev = i ? o[ERUNGS[i - 1]] : null;
      let tip = `${TRN[o.trace]} · ${PTN[o.pt]} · c${o.c} · ${o.ep}<br><b>${k} = ${fmt(v, 1)}</b> GPU·s/1M prefill token`;
      if (prev != null) tip += `<br>比 ${ERUNGS[i - 1]} 少 ${fmt(prev - v, 1)}（${GAPNAME[k]}）`;
      tip += `<br>ideal 同级 ${fmt(iv, 1)}，比值 ${fmt(v / iv, 2)}×`;
      return { x: k, y: s.y === "abs" ? v : v / iv, tip };
    });
    return line(o.layout === "virtual" ? "ideal" : o.name, css(c), pts, Object.assign({ size: 7 }, st));
  });
  return base({ xAxis: ax("category", "阶梯（每级去掉一种损失）", { data: ERUNGS, boundaryGap: false }),
    yAxis: s.y === "abs" ? yax("log", "GPU·s / 1M prefill token（log）", { min: 20, max: 600 }) : yax("log", "÷ ideal 同级（log）"), series: ser });
});

/* ================= 1d explanations ================= */
reg("t_dp8", {}, () => {
  const rows = D.eff.filter(o => o.layout === "dp8").sort((a, b) => a.trace.localeCompare(b.trace) || a.c - b.c);
  return `<table><thead><tr><th class="l">DP8 点</th><th>c</th><th>R0</th><th>idle</th><th>不均衡</th><th>kernel（R2）</th><th>idle + 不均衡占 R0</th><th>TTFT p50 / p90 / p99（s，TTFT lane 的 c）</th></tr></thead><tbody>` +
    rows.map(o => { const t = ttftOf(o.trace, "dp8", o.pt);
      return `<tr><td class="l">${TRN[o.trace]} ${PTN[o.pt]}</td><td>${o.c}</td><td>${fmt(o.R0, 1)}</td><td>${fmt(o.idle, 1)}</td><td>${fmt(o.imbalance, 1)}</td><td>${fmt(o.R2, 1)}</td><td>${fmt((o.idle + o.imbalance) / o.R0 * 100, 0)}%</td><td>${t ? `${fmt(t.p50, 2)} / ${fmt(t.p90, 2)} / ${fmt(t.p99, 1)}（c${t.c}）` : "—"}</td></tr>`; }).join("") +
    `</tbody></table>`;
}, true);
reg("t_pp8", {}, () => {
  const rows = D.eff.filter(o => o.layout === "pp8" && !o.noan).sort((a, b) => a.trace.localeCompare(b.trace) || a.c - b.c);
  return `<table><thead><tr><th class="l">PP8 点</th><th>c</th><th>R6（集群）</th><th>ideal R6</th><th>差</th><th>PP8 MegaMoE R5</th><th>ideal MegaMoE R5</th><th>差</th></tr></thead><tbody>` +
    rows.map(o => { const i = D.eff.find(x => x.trace === o.trace && x.pt === o.pt && x.layout === "virtual"), m = kindOf(o.run, "moe"), mi = kindOf(i.run, "moe");
      return `<tr><td class="l">${TRN[o.trace]} ${PTN[o.pt]}</td><td>${o.c}</td><td>${fmt(o.R6, 1)}</td><td>${fmt(i.R6, 1)}</td><td class="best">${fmt(o.R6 - i.R6, 1)}</td><td>${fmt(m.R5, 1)}</td><td>${fmt(mi.R5, 1)}</td><td class="best">${fmt(m.R5 - mi.R5, 1)}</td></tr>`; }).join("") +
    `</tbody></table>`;
}, true);
reg("t_moe", { trace: "agentx", pt: "sat" }, s => {
  const rows = effPick(s.trace, s.pt);
  return `<table><thead><tr><th>部署（MegaMoE）</th><th class="l">EP · c</th><th class="l">瓶颈（抽样）</th><th>占 kernel 时间</th><th>实测</th><th>R3</th><th>R4a</th><th>R5</th><th>kernel_gap<br>（R3−R4a）</th><th>R4a ÷ 实测</th></tr></thead><tbody>` +
    rows.map(o => { const k = kindOf(o.run, "moe");
      return `<tr${o.layout === "virtual" ? ' style="background:var(--tag)"' : ""}><td>${o.layout === "virtual" ? "ideal" : o.name}</td><td class="l">${o.ep} · c${o.c}</td><td class="l">${BOUND[k.bound] || k.bound}</td><td>${fmt(k.share * 100, 1)}%</td><td>${fmt(k.observed, 2)}</td><td>${fmt(k.R3, 2)}</td><td>${fmt(k.R4a, 2)}</td><td>${fmt(k.R5, 2)}</td><td${k.kernel_gap > 5 ? ' class="best"' : ""}>${fmt(k.kernel_gap, 2)}</td><td>${fmt(k.R4a / k.observed, 2)}</td></tr>`; }).join("") + `</tbody></table>`;
}, true);
reg("t_tp8", {}, () => {
  let h = `<table><thead><tr><th class="l">AgentX 点</th><th class="l">类别</th><th>TP8 实测</th><th>ideal 实测</th><th>TP8 ÷ ideal</th><th>TP8 R5</th><th>TP8 R6</th><th>ideal R6</th></tr></thead><tbody>`;
  for (const pt of ["ttft", "sat"]) {
    const t = D.eff.find(o => o.trace === "agentx" && o.pt === pt && o.layout === "tp8"), i = D.eff.find(o => o.trace === "agentx" && o.pt === pt && o.layout === "virtual");
    for (const c of ["attn", "idx"]) { const a = kindOf(t.run, c), b = kindOf(i.run, c);
      h += `<tr><td class="l">${PTN[pt]}（TP8 c${t.c}）</td><td class="l">${CATN[c]}</td><td>${fmt(a.observed, 2)}</td><td>${fmt(b.observed, 2)}</td><td class="best">${fmt(a.observed / b.observed, 1)}×</td><td>${fmt(a.R5, 2)}</td><td>${fmt(a.R6, 2)}</td><td>${fmt(b.R6, 2)}</td></tr>`; }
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
const decLab = r => `${LAY[r.layout].replace(" attention", "")}${r.ep > 8 ? " EP" + r.ep : ""}\nc${r.concurrency}`;
const decPick = (grp, pol) => (D.dec_rungs || []).filter(r => r.policy === pol && DGRP[grp](r)).sort((a, b) => DLORD.indexOf(a.layout) - DLORD.indexOf(b.layout) || a.ep - b.ep || a.concurrency - b.concurrency);
const decKind = (run, pol, cat) => (D.dec_kinds || []).find(x => x.run === run && x.policy === pol && x.cat === cat);
function decStack(o, rung) {
  const out = {};
  for (const c of CATS) { const k = decKind(o.run, o.policy, c); if (!k) continue;
    const v = rung === "obs" ? k.observed - (k.routing_imbalance || 0) : k[rung]; if (v != null) out[c] = v; }
  if (rung === "obs") { out.idle = o.idle; out.imb = o.imbalance; }
  return out;
}
reg("dec_bd", { grp: "ep8k8", pol: "locked", rung: "obs", view: "abs" }, s => {
  if (!D.dec_rungs) return placeholder("decode optimality 尚未产出");
  const rows = decPick(s.grp, s.pol);
  decHeat(s);
  if (s.rung === "R6" && rows.every(r => r.R6 == null)) return placeholder("EP8 k0 没有 R6：log 缺逐请求的 KV 几何（见下）");
  const order = s.rung === "obs" ? [...CATS, "imb", "idle"] : CATS;
  const stacks = rows.map(o => s.rung === "R6" && o.R6 == null ? {} : decStack(o, s.rung));
  const series = order.filter(c => stacks.some(st => st[c] > 0)).map(c => ({
    name: CATN[c], type: "bar", stack: "a", barWidth: "58%", itemStyle: { color: css(CATC[c]) },
    data: rows.map((o, i) => {
      const v = stacks[i][c]; if (v == null) return { value: null };
      const tot = Object.values(stacks[i]).reduce((a, b) => a + b, 0), k = decKind(o.run, o.policy, c);
      let tip = `<b>${decName(o)}</b>（${decRole(o)}）· ${s.pol} · ${RUNGN[s.rung]}<br><b style="color:${css(CATC[c])}">${CATN[c]}</b> <b>${fmt(v, 1)}</b> GPU·s/1M 输出 token · 占本柱 ${fmt(v / tot * 100, 1)}%`;
      if (s.view === "rel") tip += `<br>÷ R0（${fmt(o.R0, 1)}）= ${fmt(v / o.R0, 3)}`;
      if (k) tip += `<br>效率：R4a÷实测 <b>${fmt(k.R4a / k.observed, 2)}</b> · R5÷实测 ${fmt(k.R5 / k.observed, 2)}<br>实测 ${fmt(k.observed, 1)}（路由不均衡 ${fmt(k.routing_imbalance, 1)}）· 瓶颈 ${BOUND[k.bound] || k.bound || "—"}`;
      if (c === "imb") tip += `<br>其中路由不均衡 ${fmt(o.imbalance_routing, 1)}`;
      tip += `<br>每卡 ${fmt(o.output_tok_s_per_gpu, 0)} 输出 tok/s（整个 run）` + (k ? `<br><i>点击查看 kernel 明细</i>` : "");
      return { value: s.view === "rel" ? v / o.R0 : v, tip, run: o.run, cat: c, pol: s.pol };
    }), tooltip: { formatter: p => p.data.tip } }));
  return base({ grid: { left: 80, right: 28, top: 50, bottom: 50 },
    xAxis: ax("category", "", { data: rows.map(decLab), axisLabel: { color: css("--muted"), fontSize: 11, interval: 0 } }),
    yAxis: yax("value", s.view === "rel" ? "÷ R0" : "GPU·s / 1M 输出 token"), series });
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
    `<span>实测 <b>${fmt(k.observed, 1)}</b>（路由不均衡 ${fmt(k.routing_imbalance, 1)}）</span><span>R3 ${fmt(k.R3, 1)} · R4a ${fmt(k.R4a, 1)} · R5 ${fmt(k.R5, 1)} · R6 ${k.R6 == null ? "n/a" : fmt(k.R6, 1)}</span>` +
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
    rows.map(o => `<tr><td class="l">${decName(o)}</td><td class="l">${decRole(o)}</td>` + DRUNGS.map(k => `<td>${fmt(o[k], 1)}</td>`).join("") + `<td>${fmt(o.imbalance_routing, 1)}</td><td>${fmt(o.R4a / o.R0, 2)}</td><td>${o.R6 == null ? "n/a" : fmt(o.R6 / o.R0, 2)}</td><td>${fmt(o.output_tok_s_per_gpu, 0)}</td></tr>`).join("") + `</tbody></table>`;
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
reg("t_impact", {}, () => {
  let body = "";
  const add = (rows, key, unit) => { const u = {}; rows.forEach(r => { if (r.routing === "uniform") u[r.point] = r[key]; });
    rows.forEach(r => { const rel = u[r.point] ? (r[key] / u[r.point] - 1) * 100 : null;
      body += `<tr><td>${r.point}<br><small style="color:var(--muted)">${unit}</small></td><td class="l">${r.routing === "borrowed" ? "<b>借用</b>" : r.routing}</td><td>${fmt(r.moe_ms, 2)}</td><td>${fmt(r.step_ms, 2)}</td><td>${fmt(r[key], 1)}</td><td>${r.routing === "uniform" ? "—" : (rel >= 0 ? "+" : "") + fmt(rel, 1) + "%"}</td><td>${fmt(r.ttft_p50_s, 3)} / ${fmt(r.ttft_p90_s, 3)} / ${fmt(r.ttft_p99_s, 3)}</td></tr>`; }); };
  add(D.impact_decode, "out_tok_s_gpu", "decode · 输出 tok/s/GPU");
  add(D.impact_prefill, "prefill_tok_s_gpu", "prefill · prefill tok/s/GPU");
  return `<table><thead><tr><th>研究点</th><th class="l">路由</th><th>MoE ms/步</th><th>步长 ms</th><th>吞吐 tok/s/GPU</th><th>相对 uniform</th><th>TTFT p50 / p90 / p99（s）</th></tr></thead><tbody>` + body + "</tbody></table>";
}, true);
reg("t_rungs", { pol: "unlocked" }, s => {
  const rows = D.rungs.filter(r => r.policy === s.pol);
  const nm = r => r.run.replace("EP64_agentx_", "").replace("_full_k8_", " · ").replace("_ep64", "").replace("owner_g8", "owner g8").replace("dp8", "DP attention（DP=EP）");
  const cols = ["R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "config_gap", "kernel_gap", "power_gap", "imbalance", "idle"];
  return `<table><thead><tr><th>EP64 运行（GPU·ms/输出 token）</th>` + cols.map(c => `<th>${c}</th>`).join("") + `</tr></thead><tbody>` +
    rows.map(r => `<tr><td>${nm(r)}</td>` + cols.map(c => `<td>${fmt(r[c], 4)}</td>`).join("") + `</tr>`).join("") + `</tbody></table>`;
}, true);

showRoute();
bindBdClick();
const _r = render; render = function (id) { _r(id); if (id === "pf_bd") bindBdClick(); if (id === "dec_bd") bindDecClick(); };
window.addEventListener("hashchange", () => { bindBdClick(); bindDecClick(); });
bindDecClick();
document.querySelectorAll("details").forEach(d => d.addEventListener("toggle", () => { if (d.open) renderVisible(false); }));

