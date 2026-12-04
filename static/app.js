// Ethereal Atelier front end. Every photo is encoded once (/api/embed); any combination is then
// rescored from the cached embeddings (/api/score), so the page reacts instantly to changes.
// Visual and copy rules: docs/DESIGN.md.
"use strict";

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) n.append(c instanceof Node ? c : String(c));
  return n;
};
const icon = (name) => el("span", { class: `ph ph-${name}`, "aria-hidden": "true" });
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ------------------------------------------------------------------ messages
function toast(text) {
  const t = el("div", { class: "toast body-6", role: "status" }, text);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), 5000);
}
function showError(id, text) {
  const box = $(id);
  if (!box) return;
  box.textContent = text || "";
  box.hidden = !text;
}

// ------------------------------------------------------------------ items: photo + embedding cache
const items = new Map(); // id -> {id, src, color, emb, status: loading|ready|error, error}
let seq = 0;
const listeners = new Set();
const changed = () => listeners.forEach((fn) => fn());

// Phone photos can be 5 to 10 MB; the model looks at 224 by 224, so shrink before uploading.
async function shrink(file) {
  try {
    const bmp = await createImageBitmap(file);
    const s = Math.min(1, 640 / Math.max(bmp.width, bmp.height));
    const c = Object.assign(document.createElement("canvas"), { width: Math.round(bmp.width * s), height: Math.round(bmp.height * s) });
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height); // transparent PNGs become white, like product photos
    ctx.drawImage(bmp, 0, 0, c.width, c.height);
    return await new Promise((res) => c.toBlob(res, "image/jpeg", 0.9));
  } catch {
    return null; // for example HEIC in browsers that can't decode it
  }
}

let wakeTimer = null;
async function api(path, opts) {
  clearTimeout(wakeTimer);
  wakeTimer = setTimeout(() => toast("Waking up the server. On free hosting the first request after a quiet spell can take up to a minute."), 5000);
  try {
    let r;
    try { r = await fetch(path, opts); } catch { throw new Error("The server didn't respond. Check your connection and try again."); }
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || `The server returned an error (${r.status}). Try again in a moment.`);
    return data;
  } finally {
    clearTimeout(wakeTimer);
  }
}

/** Add image files; returns their item ids immediately (embeddings arrive asynchronously). */
function addFiles(files, errorBox) {
  const list = [...files].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|gif|heic)$/i.test(f.name));
  if (!list.length) { showError(errorBox, "That file isn't an image. Add a JPG, PNG or WebP photo."); return []; }
  showError(errorBox, "");
  const ids = list.map((f) => {
    const id = `u${++seq}`;
    items.set(id, { id, src: URL.createObjectURL(f), status: "loading" });
    return id;
  });
  changed();
  (async () => {
    const blobs = await Promise.all(list.map(shrink));
    const ok = [];
    blobs.forEach((b, k) => {
      if (b) ok.push([ids[k], b]);
      else Object.assign(items.get(ids[k]), { status: "error", error: "Can't read this format. Use JPG or PNG." });
    });
    for (let k = 0; k < ok.length; k += 12) {
      const chunk = ok.slice(k, k + 12);
      const fd = new FormData();
      chunk.forEach(([, b], j) => fd.append("images", b, `piece${k + j}.jpg`));
      try {
        const { items: out } = await api("/api/embed", { method: "POST", body: fd });
        out.forEach((o, j) => Object.assign(items.get(chunk[j][0]), { emb: o.embedding, color: o.color, status: "ready" }));
      } catch (e) {
        chunk.forEach(([id]) => Object.assign(items.get(id), { status: "error", error: "Couldn't analyse this photo." }));
        showError(errorBox, e.message);
      }
    }
    changed();
  })();
  return ids;
}

let examples = null;
async function loadExamples() {
  if (examples) return examples;
  examples = await (await fetch("/static/examples/examples.json")).json();
  for (const [id, it] of Object.entries(examples.items)) {
    if (!items.has(`x${id}`)) items.set(`x${id}`, { id: `x${id}`, src: it.src, color: it.color, emb: it.embedding, status: "ready" });
  }
  return examples;
}
const ex = (id) => `x${id}`;

/** Score outfits (arrays of ready item ids). Returns scores out of 100. */
async function scoreOutfits(outfits) {
  const ids = [...new Set(outfits.flat())];
  const pos = new Map(ids.map((id, k) => [id, k]));
  const { scores } = await api("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ embeddings: ids.map((id) => items.get(id).emb), outfits: outfits.map((o) => o.map((id) => pos.get(id))) }),
  });
  return scores;
}

const ready = (id) => items.get(id)?.status === "ready";
const band = (s) => (s >= 75 ? "high" : s >= 50 ? "mid" : "low");
const VERDICT = {
  high: ["These work together", "The pieces read as one deliberate outfit."],
  mid: ["Close, but not quite", "Most pieces agree; one is pulling against the rest."],
  low: ["These don't come together", "The model doesn't see these pieces as one outfit."],
};
// "+12", "−5" or "0"; direction class for colour
const fmtEffect = (e) => { const r = Math.round(e); return { text: r === 0 ? "0" : `${r > 0 ? "+" : "−"}${Math.abs(r)}`, dir: r > 0 ? "up" : r < 0 ? "down" : "flat" }; };

// ------------------------------------------------------------------ file picking: click, drop, paste
let pickTarget = null;
const fileInput = $("#file-input");
function pick(onFiles, { multiple = true } = {}) {
  pickTarget = onFiles;
  fileInput.multiple = multiple;
  fileInput.value = "";
  fileInput.click();
}
fileInput.addEventListener("change", () => { if (pickTarget && fileInput.files.length) pickTarget(fileInput.files); });
function droppable(node, onFiles) {
  node.addEventListener("dragover", (e) => { e.preventDefault(); node.classList.add("dragover"); });
  node.addEventListener("dragleave", () => node.classList.remove("dragover"));
  node.addEventListener("drop", (e) => {
    e.preventDefault(); node.classList.remove("dragover");
    if (e.dataTransfer.files.length) onFiles(e.dataTransfer.files);
  });
}
const skeleton = () => el("div", { class: "slot-skeleton", "aria-label": "Analysing photo" }, el("div", { class: "sk w-80" }), el("div", { class: "sk w-60" }));

function thumb(id, onRemove, label) {
  const it = items.get(id);
  return el("div", { class: "thumb" },
    el("img", { src: it.src, alt: label || "Piece" }),
    it.status === "loading" ? skeleton() : null,
    it.status === "error" ? el("div", { class: "slot-error caption-4" }, it.error) : null,
    el("button", { class: "icon-btn", type: "button", "aria-label": `Remove ${label || "piece"}`, onclick: onRemove }, icon("x")));
}

// ================================================================== CHECK
const BASE_SLOTS = [["top", "Top"], ["bottom", "Bottom"], ["shoes", "Shoes"], ["accessory", "Accessory"]];
const freshSlots = () => BASE_SLOTS.map(([key, label]) => ({ key, label, id: null }));
let slots = freshSlots();
let checkRun = 0;
let lastResult = null;

function setSlot(index, files) {
  const [id] = addFiles([files[0]], "#result-error");
  if (id) slots[index].id = id;
  [...files].slice(1).forEach((f) => {
    let k = slots.findIndex((s) => !s.id);
    if (k < 0 && slots.length < 6) { slots.push({ key: `extra${slots.length}`, label: "Extra piece", id: null }); k = slots.length - 1; }
    if (k >= 0) slots[k].id = addFiles([f], "#result-error")[0];
  });
  setActiveChip(null);
  renderSlots(); scheduleCheck();
}

function renderSlots() {
  $("#slots").replaceChildren(...slots.map((s, i) => {
    const it = s.id && items.get(s.id);
    const node = el("div", { class: `slot ${it ? "filled" : ""}` });
    if (!it) {
      node.append(el("button", { class: "slot-empty", type: "button", onclick: () => pick((f) => setSlot(i, f)), "aria-label": `Add a photo of your ${s.label.toLowerCase()}` },
        el("span", { class: "slot-plus", "aria-hidden": "true" }, icon("plus")),
        el("span", { class: "title-4" }, `Add ${s.label.toLowerCase()}`),
        el("span", { class: "caption-5 muted" }, "Click, drop or paste")));
    } else {
      const eff = lastResult?.effects?.get(s.id);
      const f = eff != null ? fmtEffect(eff) : null;
      node.append(
        el("img", { src: it.src, alt: s.label }),
        el("div", { class: "slot-label caption-3" }, it.color ? el("span", { class: "dot", style: `background:${it.color}` }) : null, s.label),
        f ? el("span", { class: `effect-tag caption-3 ${f.dir}` }, f.text) : null,
        el("div", { class: "slot-tools" },
          el("button", { class: "icon-btn", type: "button", title: "Replace photo", "aria-label": `Replace ${s.label}`, onclick: () => pick((fl) => setSlot(i, fl), { multiple: false }) }, icon("arrows-clockwise")),
          el("button", { class: "icon-btn", type: "button", title: "Remove", "aria-label": `Remove ${s.label}`, onclick: () => removeSlot(i) }, icon("x"))),
        it.status === "loading" ? skeleton() : null,
        it.status === "error" ? el("div", { class: "slot-error caption-1" }, `${it.error} Try another photo.`) : null);
    }
    droppable(node, (fl) => setSlot(i, fl));
    return node;
  }));
  $("#add-piece").hidden = slots.length >= 6;
}

function removeSlot(i) {
  if (i >= BASE_SLOTS.length) slots.splice(i, 1); else slots[i].id = null;
  setActiveChip(null); renderSlots(); scheduleCheck();
}

let checkTimer = null;
function scheduleCheck() { clearTimeout(checkTimer); checkTimer = setTimeout(runCheck, 120); }

function showState(state) {
  $("#result-empty").hidden = state !== "empty";
  $("#result-loading").hidden = state !== "loading";
  $("#result-body").hidden = state !== "result";
  if (state !== "result") $("#mini-score").hidden = true;
}

async function runCheck() {
  const filled = slots.filter((s) => s.id && items.get(s.id)?.status !== "error");
  const readyOnes = filled.filter((s) => ready(s.id));
  const loading = filled.some((s) => items.get(s.id).status === "loading");
  if (filled.length < 2) { lastResult = null; showState("empty"); return; }
  if (loading || readyOnes.length < 2) { showState("loading"); return; }
  const run = ++checkRun;
  const ids = readyOnes.map((s) => s.id);
  const outfits = [ids, ...(ids.length >= 3 ? ids.map((x) => ids.filter((y) => y !== x)) : [])];
  try {
    const sc = await scoreOutfits(outfits);
    if (run !== checkRun) return; // a newer change superseded this one
    showError("#result-error", "");
    const full = sc[0];
    lastResult = { full, effects: new Map(ids.length >= 3 ? ids.map((id, k) => [id, full - sc[k + 1]]) : []), slots: readyOnes };
    showResult();
  } catch (e) {
    if (run === checkRun) { showState(lastResult ? "result" : "empty"); showError("#result-error", `Scoring failed. ${e.message}`); }
  }
}

function showResult() {
  const { full, effects, slots: used } = lastResult;
  showState("result");
  const b = band(full);
  const fill = $("#ring-fill");
  fill.style.strokeDashoffset = String(326.7 * (1 - full / 100));
  fill.style.stroke = b === "high" ? "var(--good)" : b === "mid" ? "var(--accent)" : "var(--bad)";
  $("#ring").setAttribute("aria-label", `Compatibility score ${Math.round(full)} out of 100`);
  countUp($("#score-num"), Math.round(full));
  $("#verdict").textContent = VERDICT[b][0];
  $("#verdict-text").textContent = VERDICT[b][1];

  if (effects.size) {
    const max = Math.max(10, ...[...effects.values()].map(Math.abs));
    const rows = used.map((s) => ({ s, e: effects.get(s.id) })).sort((a, c) => c.e - a.e);
    $("#effects").replaceChildren(...rows.map(({ s, e }) => {
      const { text, dir } = fmtEffect(e);
      return el("li", {},
        el("img", { src: items.get(s.id).src, alt: "" }),
        el("div", { class: "bar", "aria-hidden": "true" }, el("span", { class: dir, style: `transform:scaleX(${Math.abs(e) / max})` })),
        el("span", { class: `val body-5 ${dir}` }, text),
        el("span", { class: "name caption-4" }, `${s.label}: ${dir === "up" && e >= 3 ? "lifts the outfit" : dir === "down" && e <= -3 ? "holds it back" : "neutral"}`));
    }));
    $("#effects-note").textContent = "Points the score would lose without that piece. A negative number means the outfit scores higher without it.";
  } else {
    $("#effects").replaceChildren();
    $("#effects-note").textContent = "Add a third piece to see what each one contributes.";
  }

  const sug = $("#suggest");
  const weakest = effects.size ? used.reduce((a, s) => (effects.get(s.id) < effects.get(a.id) ? s : a)) : null;
  if (weakest && full < 75 && effects.get(weakest.id) < 2) {
    sug.hidden = false;
    sug.replaceChildren(
      el("p", { class: "body-5" }, `The ${weakest.label.toLowerCase()} is pulling this outfit down. Try a few alternatives and let the model pick the best one.`),
      el("div", {}, el("button", { class: "btn btn-primary button-sm", type: "button", onclick: () => openComplete(used.filter((s) => s !== weakest).map((s) => s.id), weakest.id) }, `Find a better ${weakest.label.toLowerCase()}`, icon("arrow-right"))));
  } else sug.hidden = true;

  $("#palette").replaceChildren(...used.map((s) => el("div", { class: "swatch caption-5" }, el("i", { style: `background:${items.get(s.id).color || "#ccc"}` }), s.label)));
  const mini = $("#mini-score");
  mini.replaceChildren(el("b", { style: `background:${b === "high" ? "#bfe3cb" : b === "mid" ? "#f6d6c6" : "#f2c4c0"}` }, Math.round(full)), el("span", { class: "title-4" }, VERDICT[b][0]), icon("arrow-down"));
  mini.hidden = resultVisible;
  renderSlots();
}

function countUp(node, to) {
  if (reduceMotion) { node.textContent = String(to); return; }
  const from = Number(node.textContent) || 0;
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / 600);
    node.textContent = String(Math.round(from + (to - from) * (1 - Math.pow(1 - k, 3))));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setActiveChip(id) { $$("#check-examples .chip").forEach((c) => c.classList.toggle("active", c.dataset.id === id)); }

async function loadCheckExample(o) {
  await loadExamples();
  slots = freshSlots();
  o.items.forEach(([slot, id]) => { const s = slots.find((x) => x.key === slot); if (s) s.id = ex(id); });
  setActiveChip(o.id); showError("#result-error", ""); renderSlots(); runCheck();
}

$("#add-piece").addEventListener("click", () => {
  if (slots.length >= 6) return;
  slots.push({ key: `extra${slots.length}`, label: "Extra piece", id: null });
  renderSlots();
  pick((f) => setSlot(slots.length - 1, f));
});
$("#clear-check").addEventListener("click", () => { slots = freshSlots(); lastResult = null; setActiveChip(null); showError("#result-error", ""); renderSlots(); runCheck(); });

document.addEventListener("paste", (e) => {
  const files = [...(e.clipboardData?.files || [])].filter((f) => f.type.startsWith("image/"));
  if (!files.length || currentPanel() !== "home") return;
  let k = slots.findIndex((s) => !s.id);
  if (k < 0 && slots.length < 6) { slots.push({ key: `extra${slots.length}`, label: "Extra piece", id: null }); k = slots.length - 1; }
  if (k < 0) { showError("#result-error", "All six slots are full. Remove a piece first."); return; }
  setSlot(k, files);
});

// keep a phone shortcut to the score while the result card is off screen
let resultVisible = false;
new IntersectionObserver(([e]) => {
  resultVisible = e.isIntersecting;
  $("#mini-score").hidden = !lastResult || resultVisible || currentPanel() !== "home";
}, { threshold: 0.25 }).observe($("#result"));

// ================================================================== COMBINATIONS
const CATS = [["top", "Tops", true], ["bottom", "Bottoms", true], ["shoes", "Shoes", false], ["accessory", "Accessories", false]];
let wardrobe = { top: [], bottom: [], shoes: [], accessory: [] };

function renderWardrobe() {
  $("#wardrobe").replaceChildren(...CATS.map(([key, label, required]) => {
    const tray = el("div", { class: "tray" },
      ...wardrobe[key].map((id, k) => thumb(id, () => { wardrobe[key].splice(k, 1); renderWardrobe(); }, label.toLowerCase())),
      el("button", { class: "add-tile caption-4", type: "button", onclick: () => pick((f) => { wardrobe[key].push(...addFiles(f, "#combos-error")); renderWardrobe(); }), "aria-label": `Add ${label.toLowerCase()}` }, icon("plus"), "Add"));
    droppable(tray, (f) => { wardrobe[key].push(...addFiles(f, "#combos-error")); renderWardrobe(); });
    return el("div", { class: "card" }, el("h2", { class: "title-2" }, label, " ", el("span", { class: "caption-2 muted" }, required ? "required" : "optional")), tray);
  }));
  const groups = CATS.map(([k]) => wardrobe[k].filter((id) => items.get(id)?.status !== "error")).filter((g) => g.length);
  const n = groups.reduce((a, g) => a * g.length, 1);
  const ok = wardrobe.top.length && wardrobe.bottom.length;
  const pending = Object.values(wardrobe).flat().some((id) => items.get(id)?.status === "loading");
  $("#run-combos").disabled = !ok || pending;
  $("#combos-count").textContent = !ok ? "Add at least one top and one bottom." : pending ? "Analysing photos" : `${n} combination${n === 1 ? "" : "s"} to compare${n > 2000 ? ". The first 2,000 will be ranked." : "."}`;
}

async function runCombos() {
  const groups = CATS.map(([k, label]) => wardrobe[k].filter(ready).map((id) => ({ id, key: k, label }))).filter((g) => g.length);
  let combos = [[]];
  for (const g of groups) combos = combos.flatMap((c) => g.map((x) => [...c, x]));
  combos = combos.slice(0, 2000);
  const btn = $("#run-combos");
  btn.disabled = true; btn.textContent = "Ranking";
  $("#combos-results").replaceChildren(...Array.from({ length: 3 }, () => el("div", { class: "card outfit-card" }, el("div", { class: "sk sk-line w-60" }), el("div", { class: "sk", style: "height:64px" }))));
  try {
    const sc = await scoreOutfits(combos.map((c) => c.map((x) => x.id)));
    showError("#combos-error", "");
    const ranked = combos.map((c, k) => ({ c, s: sc[k] })).sort((a, b) => b.s - a.s);
    const card = ({ c, s }, label) => el("article", { class: "card outfit-card" },
      el("header", {}, el("span", { class: "caption-3 muted" }, label), el("span", { class: `badge body-5 ${band(s)}` }, Math.round(s))),
      el("div", { class: "outfit-thumbs" }, c.map((x) => el("img", { src: items.get(x.id).src, alt: x.label }))),
      el("button", { class: "btn btn-ghost button-sm", type: "button", onclick: () => openInCheck(c) }, "Open in outfit check", icon("arrow-right")));
    const worst = ranked.length > 8 ? ranked[ranked.length - 1] : null;
    $("#combos-results").replaceChildren(...[
      el("h2", { class: "heading-6 results-title" }, `Your strongest outfits out of ${ranked.length}`),
      ...ranked.slice(0, 6).map((r, k) => card(r, `Number ${k + 1}`)),
      worst ? el("h2", { class: "heading-6 results-title" }, "And the one to avoid") : null,
      worst ? card(worst, "Lowest score") : null].filter(Boolean));
  } catch (e) {
    $("#combos-results").replaceChildren();
    showError("#combos-error", `Ranking failed. ${e.message}`);
  } finally { btn.textContent = "Rank all combinations"; renderWardrobe(); }
}

function openInCheck(combo) {
  slots = freshSlots();
  combo.forEach((x) => { const s = slots.find((y) => y.key === x.key); if (s) s.id = x.id; });
  setActiveChip(null); location.hash = "check"; renderSlots(); runCheck();
}

$("#run-combos").addEventListener("click", runCombos);
$("#load-wardrobe").addEventListener("click", async () => {
  const e = await loadExamples();
  wardrobe = Object.fromEntries(Object.entries(e.wardrobe).map(([k, v]) => [k, v.map(ex)]));
  showError("#combos-error", ""); renderWardrobe(); runCombos();
});
$("#clear-wardrobe").addEventListener("click", () => { wardrobe = { top: [], bottom: [], shoes: [], accessory: [] }; showError("#combos-error", ""); $("#combos-results").replaceChildren(); renderWardrobe(); });

// ================================================================== COMPLETE A LOOK
let base = [], cands = [], originalId = null, completeRun = 0;

function renderComplete() {
  const mk = (arr, label, onAdd) => {
    const tray = el("div", { class: "tray" },
      ...arr.map((id, k) => thumb(id, () => { arr.splice(k, 1); if (id === originalId) originalId = null; renderComplete(); }, label)),
      el("button", { class: "add-tile caption-4", type: "button", onclick: () => pick((f) => onAdd(addFiles(f, "#complete-error"))), "aria-label": `Add ${label}` }, icon("plus"), "Add"));
    droppable(tray, (f) => onAdd(addFiles(f, "#complete-error")));
    return tray;
  };
  $("#base-tray").replaceWith(Object.assign(mk(base, "a piece you're wearing", (ids) => { base.push(...ids); renderComplete(); }), { id: "base-tray" }));
  $("#cand-tray").replaceWith(Object.assign(mk(cands, "an option", (ids) => { cands.push(...ids); renderComplete(); }), { id: "cand-tray" }));
  $("#base-count").textContent = base.length ? `${base.length} added` : "";
  $("#cand-count").textContent = cands.length ? `${cands.length} added` : "";
  scheduleComplete();
}

let completeTimer = null;
function scheduleComplete() { clearTimeout(completeTimer); completeTimer = setTimeout(runComplete, 150); }

async function runComplete() {
  const out = $("#complete-results");
  const b = base.filter(ready), c = cands.filter(ready);
  const pending = [...base, ...cands].some((id) => items.get(id)?.status === "loading");
  if (!b.length || c.length < 2) {
    out.replaceChildren(el("p", { class: "body-6 muted" }, pending ? "Analysing photos" : "Add at least one piece you're wearing and two options to compare."));
    return;
  }
  const run = ++completeRun;
  try {
    const sc = await scoreOutfits(c.map((id) => [...b, id]));
    if (run !== completeRun) return;
    showError("#complete-error", "");
    const ranked = c.map((id, k) => ({ id, s: sc[k] })).sort((x, y) => y.s - x.s);
    const best = ranked[0].s;
    out.replaceChildren(...[
      el("h2", { class: "heading-6" }, "The model's ranking"),
      ...ranked.map(({ id, s }, k) => el("div", { class: `card cand-row ${k === 0 ? "best" : ""}` },
        el("span", { class: "pos heading-6" }, k + 1),
        el("img", { src: items.get(id).src, alt: `Option ranked ${k + 1}` }),
        el("div", {},
          el("div", { class: "meter", "aria-hidden": "true" }, el("span", { style: `transform:scaleX(${Math.max(0.03, s / 100)})` })),
          el("div", { class: "tags" },
            k === 0 ? el("span", { class: "tag good caption-3" }, "Best match") : null,
            id === originalId ? el("span", { class: "tag orig caption-3" }, "The piece in the original outfit") : null,
            k > 0 && best - s < 3 ? el("span", { class: "tag caption-3" }, "Almost tied") : null)),
        el("span", { class: `badge body-5 ${band(s)}` }, Math.round(s)))),
      originalId ? el("p", { class: "body-6 muted" }, ranked[0].id === originalId
        ? "The model picked the piece from the original outfit."
        : "The original outfit used a different piece. With four options the model gets this right 60% of the time.") : null].filter(Boolean));
  } catch (e) {
    showError("#complete-error", `Ranking failed. ${e.message}`);
  }
}

function openComplete(baseIds, replacedId) {
  base = [...baseIds]; cands = replacedId ? [replacedId] : []; originalId = null;
  location.hash = "complete"; renderComplete();
  toast("Add a few alternatives for the missing piece. The current one is already listed for comparison.");
}

$("#load-complete").addEventListener("click", async () => {
  const e = await loadExamples();
  base = e.complete.base.map(ex); cands = e.complete.candidates.map(ex); originalId = ex(e.complete.candidates[e.complete.original]);
  showError("#complete-error", ""); renderComplete();
});
$("#clear-complete").addEventListener("click", () => { base = []; cands = []; originalId = null; showError("#complete-error", ""); renderComplete(); });

// ================================================================== routing and navigation
const PANELS = ["combos", "complete", "privacy", "terms"];
const currentPanel = () => (PANELS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "home");

function route() {
  const hash = location.hash.slice(1);
  const panel = currentPanel();
  $$("[data-panel]").forEach((p) => (p.hidden = p.dataset.panel !== panel));
  if (panel !== "home") window.scrollTo({ top: 0, behavior: "instant" });
  else if (hash) requestAnimationFrame(() => document.getElementById(hash)?.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" }));
  setCurrentNav(panel === "home" ? (["check", "how"].includes(hash) ? hash : null) : panel);
  $("#mini-score").hidden = panel !== "home" || !lastResult || resultVisible;
  closeMenu();
}
function setCurrentNav(key) {
  $$("[data-nav]").forEach((a) => (a.dataset.nav === key ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
}
window.addEventListener("hashchange", route);
// on the home page, mark whichever of the tool or how it works is on screen
const spy = new IntersectionObserver((entries) => {
  if (currentPanel() !== "home") return;
  const vis = entries.filter((e) => e.isIntersecting).map((e) => e.target.id);
  if (vis.length) setCurrentNav(vis[0]);
}, { rootMargin: "-45% 0px -45% 0px" });
["check", "how"].forEach((id) => spy.observe(document.getElementById(id)));

// focus the first empty card after the hero call to action scrolls to the tool
$("#hero-cta").addEventListener("click", () => setTimeout(() => $(".slot-empty")?.focus({ preventScroll: true }), 600));

// mobile menu: full height panel, links arrive one after another (60 ms apart, 400 ms max)
const menu = $("#mobile-menu"), toggle = $("#menu-toggle");
function openMenu() {
  menu.hidden = false;
  toggle.setAttribute("aria-expanded", "true"); toggle.setAttribute("aria-label", "Close menu");
  $$("a", menu).forEach((a, k) => (a.style.transitionDelay = `${Math.min(k * 60, 400)}ms`));
  requestAnimationFrame(() => requestAnimationFrame(() => menu.classList.add("open")));
}
function closeMenu() {
  menu.classList.remove("open"); menu.hidden = true;
  toggle.setAttribute("aria-expanded", "false"); toggle.setAttribute("aria-label", "Open menu");
}
toggle.addEventListener("click", () => (menu.hidden ? openMenu() : closeMenu()));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !menu.hidden) { closeMenu(); toggle.focus(); } });

// sections rise and fade in once
const revealer = new IntersectionObserver((entries) => entries.forEach((e) => {
  if (e.isIntersecting) { e.target.classList.add("in"); revealer.unobserve(e.target); }
}), { threshold: 0.12 });
$$(".reveal").forEach((n) => (reduceMotion ? n.classList.add("in") : revealer.observe(n)));

// tagline: each word goes from muted to full as it crosses a line 40% above the bottom of the screen
(function tagline() {
  const p = $("#tagline-text");
  const parts = [];
  p.childNodes.forEach((n) => {
    if (n.nodeType === Node.TEXT_NODE) n.textContent.split(/(\s+)/).forEach((w) => parts.push(/^\s+$/.test(w) || !w ? document.createTextNode(w) : el("span", { class: "w" }, w)));
    else parts.push(n.cloneNode(true));
  });
  p.replaceChildren(...parts);
  const words = $$(".w", p);
  if (reduceMotion) { words.forEach((w) => w.classList.add("on")); return; }
  const io = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add("on"); io.unobserve(e.target); }
  }), { rootMargin: "0px 0px -40% 0px", threshold: 1 });
  words.forEach((w) => io.observe(w));
})();

// ================================================================== FAQ (also published as FAQPage structured data)
const FAQ = [
  ["What does the score mean?", "It is the model's estimate, out of 100, that these pieces come from a real outfit rather than a random mix. Scores are calibrated on 300 held out outfits, so around 80 means roughly 80 in 100 outfits like this are real."],
  ["What kind of photos work best?", "One piece per photo on a plain, light background, like a product photo from a shop. Mirror selfies and photos with several items in them score less reliably, because the model was trained on product photos."],
  ["Are my photos stored?", "No. Each photo is resized, turned into 512 numbers and discarded. Nothing is written to disk or logged, and the numbers stay in your browser tab."],
  ["Why does a piece show a negative number?", "It is how many points the outfit gains without that piece. The model scores the outfit with and without each piece, so a negative number means the rest of the outfit works better on its own."],
  ["How was the model trained?", "On 33,990 real and fake outfits from the Polyvore Outfits benchmark. FashionCLIP reads each item and a small Transformer learns which sets belong together. Each training run took about two minutes on a free Kaggle GPU."],
  ["How accurate is it?", "On 30,290 outfits it never saw, it ranks a real outfit above a fake one 92.5% of the time, or 91.6% with photos only. Given an outfit with one piece missing, it picks the right piece out of four 60.2% of the time."],
  ["Does it understand my style or the occasion?", "No. It learned how pieces are combined on Polyvore, not your taste, your body or where you are going. Treat it as a second opinion, not a rule."],
  ["Why might an outfit I like score low?", "The model reflects mid 2010s Polyvore fashion and product photos. Unusual pairings, newer trends and photos that aren't product style can all score lower than they deserve."],
  ["Is it free?", "Yes. There is no sign up. The first request after a quiet spell can take up to a minute while the free server wakes up."],
  ["Who built it?", "Meghna Mandawra, a computer science student at VIT Chennai, as a machine learning portfolio project. The code, training notebook and results are on GitHub."],
];
$("#faq-list").replaceChildren(...FAQ.map(([q, a]) => el("details", {}, el("summary", { class: "title-3" }, q, icon("plus")), el("p", { class: "body-6" }, a))));
$("#faq-schema").textContent = JSON.stringify({ "@context": "https://schema.org", "@type": "FAQPage", mainEntity: FAQ.map(([q, a]) => ({ "@type": "Question", name: q, acceptedAnswer: { "@type": "Answer", text: a } })) });

// re-render the views that show items whenever an upload finishes
listeners.add(() => { renderSlots(); renderWardrobe(); scheduleCheck(); renderComplete(); });

// ================================================================== boot
(async function boot() {
  route(); renderSlots(); renderWardrobe(); renderComplete(); showState("empty");
  try {
    const e = await loadExamples();
    $("#check-examples").append(...e.outfits.map((o) => el("button", { class: "chip title-4", type: "button", "data-id": o.id, onclick: () => loadCheckExample(o) }, o.name)));
    const hero = e.outfits.find((o) => o.id === "denim");
    if (hero?.score) $("#hero-score").textContent = String(hero.score);
  } catch { /* examples are optional */ }
})();
