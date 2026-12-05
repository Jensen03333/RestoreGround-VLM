"use strict";
(() => {
  const data = window.RESTOREGROUND;
  const byId = id => document.getElementById(id);
  if (!data || !data.records?.length || !data.cases?.length) {
    byId("problem").hidden = false;
    byId("problem").textContent = "展示数据未能打开。请将整个成果包解压到同一个文件夹，再打开 index.html。";
    return;
  }

  const arms = {base: "Base", clean: "Clean-only LoRA", mixed: "Mixed LoRA"};
  const views = {clean: "干净输入", gaussian: "高斯噪声", motion: "运动模糊", downsample: "降采样",
                 jpeg: "JPEG 压缩", nlm: "NLM 去噪", bicubic: "Bicubic 超分"};
  const statuses = {located: "已定位", invalid: "格式无效", not_found: "未找到", uncertain: "不确定", out_of_grid: "超出处理画布"};
  const strength = {mild: "轻度", medium: "中度", moderate: "中度", strong: "重度", clean: "干净"};
  const restores = {gaussian: "nlm", downsample: "bicubic"};
  const range = n => Number.isFinite(n) ? n.toFixed(3) : "—";
  const boxText = box => box ? "[" + box.map(x => Number.isInteger(x) ? x : x.toFixed(1)).join(", ") + "]" : "无";
  const thousands = n => n.toLocaleString("en-US");
  const key = (id, arm, view) => [id, arm, view].join("|");
  const index = new Map(data.records.map(r => [key(r.id, r.arm, r.v), r]));
  const list = (parent, child) => parent.appendChild(child);
  function el(tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  }
  function link(caption, path) {
    const a = el("a", caption);
    a.href = "./" + path;
    return a;
  }
  function button(label, fn, cls) {
    const b = el("button", label, cls);
    b.type = "button";
    b.addEventListener("click", fn);
    return b;
  }
  function options(select, pairs, all) {
    select.replaceChildren();
    if (all) select.add(new Option(all, ""));
    for (const [value, label] of pairs) select.add(new Option(label, value));
  }
  function table(parent, heads, rows) {
    const container = list(parent, el("div", undefined, "scroll"));
    const t = list(container, el("table"));
    const tr = list(list(t, el("thead")), el("tr"));
    for (const head of heads) list(tr, el("th", head));
    const body = list(t, el("tbody"));
    for (const row of rows) {
      const line = list(body, el("tr"));
      for (const val of row) list(line, el("td", String(val)));
    }
  }
  function block(parent, title, note) {
    const node = list(parent, el("div", undefined, "paper block"));
    list(node, el("h3", title));
    if (note) list(node, el("p", note, "desc"));
    return node;
  }
  function chart(parent, caption, path) {
    const box = list(parent, el("figure", undefined, "chart-card"));
    list(list(box, el("figcaption")), link(caption + " ↗", path));
    const img = list(box, el("img"));
    img.alt = caption; img.loading = "lazy"; img.src = "./" + path;
  }

  byId("dataset").textContent = data.dataset + " · " + (data.preview ? "验证集试跑" : "固定测试集") + " / " + data.model;
  byId("revision").textContent = "底座版本 " + data.revision.slice(0, 12);
  for (const [count, label] of [[data.records.length, "真实预测"], [Object.keys(data.samples).length, "指代表达"], [data.cases.length, "展示照片"]]) {
    const d = list(byId("overview"), el("div"));
    list(d, el("dt", label)); list(d, el("dd", thousands(count)));
  }
  if (data.preview) document.querySelectorAll("[data-final]").forEach(n => n.hidden = true);

  let caseNumber = 0, focusView = "clean", resultPage = 0, nativeOriginal = true;
  const perPage = 25;
  const caseSelect = byId("case-select"), armSelect = byId("arm"), degSelect = byId("degradation");
  const expressionSelect = byId("photo-expression");
  const policySelect = byId("policy");
  if (data.coordinates?.length) policySelect.add(new Option("处理后像素 · 事后诊断", "pixels"));
  const availableArms = Object.entries(arms).filter(([a]) => data.records.some(r => r.arm === a));
  options(armSelect, availableArms);
  options(degSelect, ["gaussian", "downsample", "motion", "jpeg"].map(v => [v, views[v]]));
  options(caseSelect, data.cases.map((c, i) => [i, String(i + 1).padStart(2, "0") + " · " + c.id + " · " + c.why]));
  const currentCase = () => data.cases[caseNumber];
  function score(r, policy) {
    if (policy === "pixels") return {box:r.pixel_box, status:r.pixel_status, iou:r.pixel_iou};
    return policy === "fence" ? {box: r.alt_box, status: r.alt_status, iou: r.alt_iou} : {box: r.box, status: r.status, iou: r.iou};
  }
  function svgNode(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [attr, value] of Object.entries(attrs)) node.setAttribute(attr, value);
    return node;
  }
  function annotatedImage(path, w, h, gt, predicted, title) {
    const svg = svgNode("svg", {viewBox: "0 0 " + w + " " + h, preserveAspectRatio: "xMidYMid meet", role: "img", "aria-label": title});
    list(svg, svgNode("image", {x: 0, y: 0, width: w, height: h, href: "./" + path}));
    function draw(coords, color, dash) {
      if (!coords) return;
      const [x1, y1, x2, y2] = coords;
      const attrs = {x: x1 * w / 1000, y: y1 * h / 1000, width: (x2 - x1) * w / 1000, height: (y2 - y1) * h / 1000,
                     fill: "none", stroke: color, "stroke-width": 2.5, "vector-effect": "non-scaling-stroke"};
      if (dash) attrs["stroke-dasharray"] = "7 3";
      list(svg, svgNode("rect", attrs));
    }
    if (byId("gt-toggle").checked) draw(gt, "#25dd91", false);
    if (byId("pred-toggle").checked) draw(predicted, "#ffa438", true);
    return svg;
  }
  function zoom(svg, title) {
    byId("zoom-title").textContent = title;
    byId("zoom-body").replaceChildren(svg.cloneNode(true));
    byId("zoom").showModal();
  }
  byId("close-zoom").onclick = () => byId("zoom").close();
  byId("zoom").addEventListener("click", event => { if (event.target === byId("zoom")) byId("zoom").close(); });

  function describe(container, r, policy, browsing) {
    container.hidden = false;
    container.replaceChildren();
    if (!r) {
      list(container, el("p", "当前模型在该输入上没有已记录的预测。"));
      return;
    }
    const info = list(container, el("div"));
    const sample = data.samples[r.id], sc = score(r, policy);
    list(info, el("h3", (browsing ? r.id + " · " : "") + views[r.v] + "的模型回复"));
    list(info, el("p", arms[r.arm] + " · " + r.e + " · " + statuses[sc.status] + " · IoU " + range(sc.iou) +
                      " · " + Number(r.latency).toFixed(2) + " 秒", "desc"));
    list(info, el("p", "GT " + boxText(sample.gt) + "　预测 " + boxText(sc.box), "desc"));
    if (policy === "fence") list(info, el("p", "诊断仅移除包住完整回复的一层 JSON 围栏。右侧保留原始生成。", "desc"));
    if (policy === "pixels") list(info, el("p", "去外围栏后，按 " + r.grid.join(" × ") + " 处理画布的像素解释原始整数。图上边框和上述坐标已换算至 0–1000。", "desc"));
    if (browsing) {
      list(info, el("p", sample.expression));
      const ix = data.cases.findIndex(c => data.samples[c.id].image === sample.image);
      if (ix >= 0) list(info, button("在样本对照中查看", () => {
        beginCase(ix, r.id); armSelect.value = r.arm; policySelect.value = "strict";
        degSelect.value = {clean: "gaussian", nlm: "gaussian", bicubic: "downsample"}[r.v] || r.v;
        focusView = r.v; renderCase(); location.hash = "cases";
      }));
      else list(info, el("p", "此表达的图片未收录于精简图库。", "desc"));
    }
    list(container, el("pre", r.raw));
  }

  function tile(parent, label, view, asset, dims, sample, r, note) {
    const card = list(parent, el("article", undefined, "image-card" + (focusView === view ? " active" : "")));
    const head = list(card, el("div", undefined, "tile-top"));
    list(head, el("strong", label)); list(head, el("small", dims[0] + " × " + dims[1]));
    const frame = list(card, el("div", undefined, "frame"));
    const sc = r ? score(r, policySelect.value) : null;
    const svg = list(frame, annotatedImage(asset, dims[0], dims[1], sample.gt, sc?.box, label + "与定位边框"));
    const bar = list(card, el("div", undefined, "tile-bot"));
    list(bar, el("strong", r ? "IoU " + range(sc.iou) : "此组合未评测"));
    list(bar, button("放大", () => zoom(svg, label + " · " + sample.expression)));
    const details = list(card, el("div", undefined, "tile-bot"));
    list(details, el("small", note));
    if (view === "clean") list(details, button(nativeOriginal ? "看模型输入" : "看原始照片", () => { nativeOriginal = !nativeOriginal; renderCase(); }));
    if (r) list(details, button("查看回复", () => { focusView = view; renderCase(); }));
  }
  function renderCase() {
    const c = currentCase(), id = expressionSelect.value, s = data.samples[id], photo = data.photos[s.image];
    const arm = armSelect.value, deg = degSelect.value, rest = restores[deg];
    const get = v => index.get(key(id, arm, v));
    byId("case-meta").textContent = "RefCOCOg " + id + "  /  COCO " + s.image;
    byId("expression").textContent = s.expression; byId("case-reason").textContent = c.why;
    byId("case-reason").hidden = id !== c.id;
    const grid = byId("image-grid");
    grid.replaceChildren();
    const clean = photo.views.clean;
    tile(grid, nativeOriginal ? "原始照片" : "干净模型输入", "clean",
         nativeOriginal ? photo.original : clean.path, nativeOriginal ? [photo.width, photo.height] : clean.size,
         s, get("clean"), nativeOriginal ? "干净输入预测映射至原图" : "推理前的干净参考图");
    const dv = photo.views[deg];
    tile(grid, views[deg], deg, dv.path, dv.size, s, get(deg), strength[dv.strength] || dv.strength);
    if (rest) {
      const rv = photo.views[rest];
      tile(grid, views[rest], rest, rv.path, rv.size, s, get(rest), "PSNR " + range(rv.psnr) + " dB · SSIM " + range(rv.ssim));
    } else {
      const empty = list(grid, el("article", undefined, "image-card empty"));
      list(list(empty, el("div", undefined, "tile-top")), el("strong", "复原对照"));
      list(empty, el("div", "该退化没有对应的复原实验。高斯噪声配对 NLM，降采样配对 Bicubic。", "frame"));
    }
    describe(byId("case-raw"), get(focusView), policySelect.value, false);
  }
  function beginCase(i, selectedId) {
    caseNumber = (i + data.cases.length) % data.cases.length;
    const c = currentCase();
    const photoId = data.samples[c.id].image;
    const expressions = Object.entries(data.samples).filter(([,s]) => s.image === photoId);
    options(expressionSelect, expressions.map(([id,s]) => [id, s.expression]));
    expressionSelect.value = selectedId || c.id;
    byId("expression-picker").hidden = expressions.length < 2;
    caseSelect.value = String(caseNumber); armSelect.value = c.arm; degSelect.value = c.variant;
    policySelect.value = c.policy || "strict"; focusView = c.focus; renderCase();
  }
  byId("prev-case").onclick = () => beginCase(caseNumber - 1);
  byId("next-case").onclick = () => beginCase(caseNumber + 1);
  caseSelect.onchange = () => beginCase(Number(caseSelect.value));
  expressionSelect.onchange = renderCase;
  armSelect.onchange = renderCase;
  degSelect.onchange = () => { focusView = degSelect.value; renderCase(); };
  for (const id of ["policy", "gt-toggle", "pred-toggle"]) byId(id).onchange = renderCase;

  options(byId("filter-arm"), availableArms, "全部模型");
  const distinct = field => [...new Set(data.records.map(r => r[field]))].sort();
  options(byId("filter-view"), distinct("v").map(v => [v, views[v]]), "全部输入");
  options(byId("filter-exp"), distinct("e").map(v => [v, v]), "全部实验");
  options(byId("filter-status"), distinct("status").map(v => [v, statuses[v]]), "全部状态");
  function renderList() {
    const query = byId("search").value.trim().toLowerCase();
    const filters = [["arm", "filter-arm"], ["e", "filter-exp"], ["v", "filter-view"], ["status", "filter-status"]]
      .map(([field, id]) => [field, byId(id).value]).filter(pair => pair[1]);
    const selected = data.records.filter(r => {
      if (filters.some(([field, val]) => r[field] !== val)) return false;
      if (!query) return true;
      const s = data.samples[r.id];
      return [r.id, s.image, s.expression].some(t => String(t).toLowerCase().includes(query));
    });
    const pages = Math.max(1, Math.ceil(selected.length / perPage));
    resultPage = Math.max(0, Math.min(resultPage, pages - 1));
    const body = byId("pred-body"); body.replaceChildren();
    for (const r of selected.slice(resultPage * perPage, (resultPage + 1) * perPage)) {
      const tr = list(body, el("tr")), first = list(tr, el("td"));
      list(first, button(r.id, () => {
        describe(byId("prediction-raw"), r, "strict", true);
        byId("prediction-raw").scrollIntoView({block: "nearest"});
      }, "row-link"));
      list(first, el("small", data.samples[r.id].expression));
      for (const value of [arms[r.arm], r.e + " · " + views[r.v], statuses[r.status], range(r.iou), Number(r.latency).toFixed(2) + " s"]) list(tr, el("td", value));
    }
    if (!selected.length) {
      const cell = list(list(body, el("tr")), el("td", "没有匹配的预测记录。"));
      cell.colSpan = 6;
    }
    byId("pred-total").textContent = "共 " + thousands(data.records.length) + " 条原始生成";
    byId("page-count").textContent = thousands(selected.length) + " 条匹配  ·  第 " + (resultPage + 1) + " / " + pages + " 页";
    byId("prev-page").disabled = resultPage === 0; byId("next-page").disabled = resultPage >= pages - 1;
  }
  const resetList = () => { resultPage = 0; byId("prediction-raw").hidden = true; renderList(); };
  byId("search").oninput = resetList;
  for (const id of ["filter-arm", "filter-view", "filter-status", "filter-exp"]) byId(id).onchange = resetList;
  byId("prev-page").onclick = () => { resultPage--; renderList(); };
  byId("next-page").onclick = () => { resultPage++; renderList(); };

  function renderMetrics() {
    const root = byId("metric-content");
    if (data.preview) { block(root, "验证集试跑", "正式指标在固定测试集全部评测后展示。"); return; }
    const test = block(root, "E1–E9 定位结果", "每条表达均进入分母。无效格式和弃答计零，定位成功阈值为 IoU ≥ 0.5。");
    const named = {E1:"Base · 干净", E2:"Base · 四类退化", E3:"Base · NLM", E4:"Base · Bicubic",
                   E5:"Clean-only · 干净", E6:"Clean-only · 四类退化", E7:"Mixed · 干净", E8:"Mixed · 四类退化", E9:"Mixed · 两类复原"};
    table(test, ["实验","模型与输入","预测数","mIoU","IoU@0.5","格式合法率","中位时延 / s"],
      Object.entries(data.experiments).map(([e, r]) => [e, named[e], thousands(r.n), range(r.miou), range(r.iou_at_50), range(r.format_validity), range(r.median_latency_s)]));
    const figures = list(root, el("div", undefined, "chart-grid"));
    chart(figures, "E1–E9 的严格 mIoU", "figures/grounding_iou.png");
    chart(figures, "Clean-only 与 Mixed 对照", "figures/clean_vs_mixed.png");
    chart(figures, "各退化与复原输入的定位表现", "figures/degradation_iou.png");
    chart(figures, "测试照片的 PSNR 与 SSIM", "figures/quality_comparison.png");
    const paired = block(root, "同图配对变化", "ΔIoU 为后者减去前者。95% 区间按照片聚类重采样，同图的表达和输入同时抽取。");
    const contrastLabels = {mixed_vs_clean_clean:"Clean-only → Mixed · 干净",mixed_vs_clean_degraded:"Clean-only → Mixed · 四类退化",
                            base_nlm:"Base · 高斯 → NLM",base_bicubic:"Base · 降采样 → Bicubic",
                            mixed_nlm:"Mixed · 高斯 → NLM",mixed_bicubic:"Mixed · 降采样 → Bicubic"};
    table(paired, ["比较","配对条数","平均 ΔIoU","95% 区间","提高 / 持平 / 降低"], data.contrasts.map(c => [
      contrastLabels[c.contrast], c.n, range(c.mean_delta_iou), range(c.ci_low) + " 至 " + range(c.ci_high), [c.higher,c.equal,c.lower].join(" / ")
    ]));
    const image = block(root, "复原图像质量", "固定测试集中按唯一照片汇总，参考为同一张干净图。");
    table(image, ["图像条件","照片","平均 PSNR / dB","平均 SSIM"], Object.entries(data.quality)
      .map(([v,q]) => [views[v], q.images, range(q.mean_psnr_db), range(q.mean_ssim)]));
    const diag = block(root, "严格解析与围栏诊断", "诊断只移除完整回复最外层的一对 JSON 围栏。");
    table(diag, ["实验","包含围栏","新增合法","严格 mIoU","去围栏 mIoU"], data.diagnostic.filter(r => r.variant === "all")
      .map(r => [r.experiment,r.single_fenced,r.valid_after_unwrap,range(r.strict_miou),range(r.fence_miou)]));
    if (data.coordinates?.length) {
      const units = block(root, "坐标单位的事后诊断", "观察 Base 回复后提出。所有模型均按实际图像处理器的像素画布解释同一份回复，越界框计零。严格主指标使用 0–1000 归一化坐标。");
      table(units, ["实验","画布内合法框","越界","仅去围栏 mIoU","按像素 mIoU","像素 IoU@0.5"],
        data.coordinates.filter(r => r.variant === "all").map(r => [r.experiment,r.in_bounds,r.out_of_grid,range(r.fence_only_miou),range(r.pixel_miou),range(r.pixel_iou_at_50)]));
      list(units, link("逐条坐标解读 CSV ↗", "metrics/coordinate_per_prediction.csv"));
    }
    const links = block(root, "评测文件");
    const bar = list(links, el("div", undefined, "resource-links"));
    for (const [text,path] of [["实验 JSON","metrics/experiments.json"],["测试表达与 GT","predictions/test_targets.jsonl"],["质量明细 CSV","metrics/restoration_per_image.csv"],
          ["复原配对 CSV","metrics/paired_changes.csv"],["同图更换表达 CSV","metrics/expression_alignment.csv"],["质量与定位相关性 CSV","metrics/quality_iou_correlation.csv"],
          ["格式诊断 CSV","metrics/format_sensitivity.csv"],["照片与许可","gallery/photo-sources.json"]]) list(bar, link(text,path));
    if (data.bad?.length) {
      const bad = block(root, "代表性失败样本");
      const g = list(bad, el("div", undefined, "chart-grid"));
      for (const r of data.bad) {
        chart(g, r.id + " · " + arms[r.arm] + " / " + views[r.variant] + " · IoU " + range(r.iou), r.file);
        list(g.lastElementChild, el("p", r.finding, "desc"));
      }
    }
  }
  function renderTraining() {
    const root = byId("training-content");
    if (data.preview) { block(root, "验证集试跑", "正式训练完成后展示损失曲线、配置和模型版本。"); return; }
    const run = block(root, "两组等预算 LoRA", "以相同的独立验证集 loss 选择最佳 Adapter。固定测试集使用各组最后一步的版本。");
    table(run, ["训练组","表达","优化步","平均训练 loss","最佳步","最佳验证 loss","峰值显存 / GiB","时长 / 分钟"],
      Object.entries(data.training).map(([a,t]) => [arms[a],t.examples,t.steps,range(t.train_loss),t.best_step,range(t.best_loss),(t.peak_bytes / 2**30).toFixed(2),(t.seconds/60).toFixed(1)]));
    const figs = list(root, el("div", undefined, "chart-grid"));
    chart(figs, "训练与验证 loss", "figures/training_loss.png");
    for (const [a,t] of Object.entries(data.training)) {
      const panel = block(root, arms[a] + " 训练档案", thousands(t.adapter_elements) + " 个 Adapter 参数 · " + t.validation_n + " 条验证表达");
      const bar = list(panel, el("div", undefined, "resource-links"));
      for (const [label, path] of [["训练配置","training/"+a+"/training-arguments.json"],["完整训练日志","training/"+a+"/trainer_state.json"],
           ["checkpoint 索引","training/"+a+"/checkpoint-index.json"],["模型版本与 SHA-256","models/"+a+"/versions.json"]]) list(bar, link(label,path));
    }
  }
  const panels = ["cases", "predictions", "metrics", "training"];
  function route() {
    const tab = panels.includes(location.hash.slice(1)) ? location.hash.slice(1) : "cases";
    for (const id of panels) {
      byId(id).hidden = id !== tab;
      const a = document.querySelector('nav a[href="#' + id + '"]');
      if (tab === id) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    }
    if (tab === "predictions") renderList();
  }
  const pairedCase = data.cases.findIndex(c => c.category === "配对变化");
  beginCase(Math.max(0, pairedCase)); renderMetrics(); renderTraining(); route();
  window.addEventListener("hashchange", route);
})();
