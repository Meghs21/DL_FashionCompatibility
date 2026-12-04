// Ethereal Atelier front end. Every photo is encoded once (/api/embed); any combination is then
// rescored from the cached embeddings (/api/score), so the UI reacts instantly to changes.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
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

// ------------------------------------------------------------------ items: photo + embedding cache
const items = new Map(); // id -> {id, src, color, emb, status: loading|ready|error, error}
let seq = 0;
const listeners = new Set();
const changed = () => listeners.forEach((fn) => fn());

function toast(text, kind = "") {
  const t = el("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status" }, text);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), kind === "error" ? 6000 : 4000);
}

// Phone photos can be 5-10 MB; the model looks at 224x224, so shrink before uploading.
async function shrink(file) {
  try {
    const bmp = await createImageBitmap(file);
    const s = Math.min(1, 640 / Math.max(bmp.width, bmp.height));
    const c = Object.assign(document.createElement("canvas"), { width: Math.round(bmp.width * s), height: Math.round(bmp.height * s) });
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height); // transparent PNGs -> white, like product photos
    ctx.drawImage(bmp, 0, 0, c.width, c.height);
    return await new Promise((res) => c.toBlob(res, "image/jpeg", 0.9));
  } catch {
    return null; // e.g. HEIC on browsers that can't decode it
  }
}

let slowTimer = null;
async function api(path, opts) {
  clearTimeout(slowTimer);
  slowTimer = setTimeout(() => toast("Waking up the server. On free hosting the first request after a quiet spell can take up to a minute."), 5000);
  try {
    const r = await fetch(path, opts);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || `Server error (${r.status})`);
    return data;
  } finally {
    clearTimeout(slowTimer);
  }
}

/** Add image files; returns their item ids immediately (embeddings arrive asynchronously). */
function addFiles(files) {
  const list = [...files].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|gif|heic)$/i.test(f.name));
  if (!list.length) { toast("That doesn't look like an image.", "error"); return []; }
  const ids = list.map((f) => {
    const id = `u${++seq}`;
    items.set(id, { id, src: URL.createObjectURL(f), status: "loading" });
    return id;
  });
  changed();
  (async () => {
    const blobs = await Promise.all(list.map(shrink));
    const fd = new FormData();
    const sent = [];
    blobs.forEach((b, k) => {
      if (b) { fd.append("images", b, `piece${k}.jpg`); sent.push(ids[k]); }
      else Object.assign(items.get(ids[k]), { status: "error", error: "Can't read this format" });
    });
    if (sent.length) {
      try {
        for (let k = 0; k < sent.length; k += 12) {
          const chunk = new FormData();
          fd.getAll("images").slice(k, k + 12).forEach((b, j) => chunk.append("images", b, `piece${k + j}.jpg`));
          const { items: out } = await api("/api/embed", { method: "POST", body: chunk });
          out.forEach((o, j) => Object.assign(items.get(sent[k + j]), { emb: o.embedding, color: o.color, status: "ready" }));
        }
      } catch (e) {
        sent.forEach((id) => { const it = items.get(id); if (it.status === "loading") Object.assign(it, { status: "error", error: "Couldn't analyse" }); });
        toast(e.message, "error");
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

/** Score outfits (arrays of item ids, all ready). Returns 0-100 scores. */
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
// "+12", "−5" or "0" (no "−0"); direction class for colour
const fmtEffect = (e) => { const r = Math.round(e); return { text: r === 0 ? "0" : `${r > 0 ? "+" : "−"}${Math.abs(r)}`, dir: r > 0 ? "up" : r < 0 ? "down" : "flat" }; };
const VERDICT = {
  high: ["These work together", "The pieces read as one deliberate outfit."],
  mid: ["Close, but not quite", "Most pieces agree; one is pulling against the rest."],
  low: ["These don't come together", "The model doesn't see these pieces as one outfit."],
};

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

function thumb(id, onRemove, extra) {
  const it = items.get(id);
  return el("div", { class: "thumb" },
    el("img", { src: it.src, alt: "" }),
    it.status !== "ready" ? el("div", { class: `slot-status ${it.status === "error" ? "error" : ""}` }, it.status === "error" ? it.error : "Analysing…") : null,
    extra || null,
    el("button", { class: "icon-btn", type: "button", "aria-label": "Remove", onclick: onRemove }, "✕"));
}

// ================================================================== CHECK
const BASE_SLOTS = [["top", "Top"], ["bottom", "Bottom"], ["shoes", "Shoes"], ["accessory", "Accessory"]];
let slots = BASE_SLOTS.map(([key, label]) => ({ key, label, id: null }));
let checkRun = 0;
let lastResult = null;

function setSlot(index, files) {
  const [id] = addFiles([files[0]]);
  if (id) slots[index].id = id;
  // more than one file dropped: fill the next empty slots
  [...files].slice(1).forEach((f) => {
    let k = slots.findIndex((s) => !s.id);
    if (k < 0 && slots.length < 6) { slots.push({ key: `extra${slots.length}`, label: "Extra piece", id: null }); k = slots.length - 1; }
    if (k >= 0) slots[k].id = addFiles([f])[0];
  });
  setActiveChip(null);
  renderSlots(); scheduleCheck();
}

function renderSlots() {
  const box = $("#slots");
  box.replaceChildren(...slots.map((s, i) => {
    const it = s.id && items.get(s.id);
    const node = el("div", { class: `slot ${it ? "filled" : ""}` });
    if (!it) {
      node.append(el("button", { class: "slot-empty", type: "button", onclick: () => pick((f) => setSlot(i, f)), "aria-label": `Add ${s.label.toLowerCase()} photo` },
        el("span", { class: "slot-plus", "aria-hidden": "true" }, "+"), el("strong", {}, `Add ${s.label.toLowerCase()}`), el("small", {}, "click, drop or paste")));
    } else {
      const eff = lastResult?.effects?.get(s.id);
      node.append(
        el("img", { src: it.src, alt: s.label }),
        el("div", { class: "slot-label" }, it.color ? el("span", { class: "dot", style: `background:${it.color}` }) : null, s.label),
        eff != null ? el("span", { class: `effect-tag ${fmtEffect(eff).dir}` }, fmtEffect(eff).text) : null,
        el("div", { class: "slot-tools" },
          el("button", { class: "icon-btn", type: "button", title: "Replace", "aria-label": `Replace ${s.label}`, onclick: () => pick((f) => setSlot(i, f), { multiple: false }) }, "↻"),
          el("button", { class: "icon-btn", type: "button", title: "Remove", "aria-label": `Remove ${s.label}`, onclick: () => { removeSlot(i); } }, "✕")),
        it.status !== "ready" ? el("div", { class: `slot-status ${it.status === "error" ? "error" : ""}` }, it.status === "error" ? `${it.error}. Try another photo.` : "Analysing…") : null);
    }
    droppable(node, (f) => setSlot(i, f));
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

async function runCheck() {
  const filled = slots.filter((s) => s.id && items.get(s.id)?.status !== "error");
  const readyOnes = filled.filter((s) => ready(s.id));
  const loading = filled.some((s) => items.get(s.id).status === "loading");
  $("#result-empty").hidden = filled.length >= 2;
  if (filled.length < 2) { $("#result-body").hidden = true; $("#result-loading").hidden = true; lastResult = null; $("#mini-score").hidden = true; return; }
  if (loading || readyOnes.length < 2) {
    $("#result-loading").hidden = false; $("#result-body").hidden = true;
    $("#loading-text").textContent = loading ? "Analysing your pieces…" : "Add at least two pieces";
    return;
  }
  const run = ++checkRun;
  const ids = readyOnes.map((s) => s.id);
  const outfits = [ids, ...(ids.length >= 3 ? ids.map((x) => ids.filter((y) => y !== x)) : [])];
  try {
    const sc = await scoreOutfits(outfits);
    if (run !== checkRun) return; // a newer change already superseded this one
    const full = sc[0];
    const effects = new Map(ids.length >= 3 ? ids.map((id, k) => [id, full - sc[k + 1]]) : []);
    lastResult = { full, effects, slots: readyOnes };
    showResult();
  } catch (e) {
    if (run === checkRun) { $("#result-loading").hidden = true; toast(e.message, "error"); }
  }
}

function showResult() {
  const { full, effects, slots: used } = lastResult;
  $("#result-loading").hidden = true; $("#result-body").hidden = false;
  const b = band(full);
  const fill = $("#ring-fill");
  fill.style.strokeDashoffset = String(326.7 * (1 - full / 100));
  fill.style.stroke = b === "high" ? "var(--good)" : b === "mid" ? "var(--accent)" : "var(--bad)";
  $("#ring").setAttribute("aria-label", `Compatibility score ${Math.round(full)} out of 100`);
  countUp($("#score-num"), Math.round(full));
  $("#verdict").textContent = VERDICT[b][0];
  $("#verdict-text").textContent = VERDICT[b][1];

  const list = $("#effects");
  if (effects.size) {
    const max = Math.max(10, ...[...effects.values()].map(Math.abs));
    const rows = used.map((s) => ({ s, e: effects.get(s.id) })).sort((a, b2) => b2.e - a.e);
    list.replaceChildren(...rows.map(({ s, e }) => {
      const w = `${(Math.abs(e) / max) * 50}%`;
      const { text, dir } = fmtEffect(e);
      return el("li", {},
        el("img", { src: items.get(s.id).src, alt: "" }),
        el("div", { class: "bar", "aria-hidden": "true" }, el("span", { class: dir, style: `width:${w}` })),
        el("span", { class: `val ${dir}` }, text),
        el("span", { class: "name" }, `${s.label}: ${e >= 3 ? "lifts the outfit" : e <= -3 ? "holds it back" : "neutral"}`));
    }));
    $("#effects-note").textContent = "Points the score would lose without that piece. Negative means the outfit scores higher without it.";
  } else {
    list.replaceChildren();
    $("#effects-note").textContent = "Add a third piece to see what each one contributes.";
  }

  // suggestion: the weakest piece, with a one-click route to Complete a look
  const sug = $("#suggest");
  const weakest = effects.size ? used.reduce((a, s) => (effects.get(s.id) < effects.get(a.id) ? s : a)) : null;
  if (weakest && full < 75 && effects.get(weakest.id) < 2) {
    sug.hidden = false;
    sug.replaceChildren(
      el("p", {}, `The ${weakest.label.toLowerCase()} is pulling this outfit down. Try a few alternatives and let the model pick the best one.`),
      el("div", {}, el("button", { class: "btn primary small", type: "button", onclick: () => openComplete(used.filter((s) => s !== weakest).map((s) => s.id), weakest.id) }, `Find a better ${weakest.label.toLowerCase()} →`)));
  } else sug.hidden = true;

  $("#palette").replaceChildren(...used.map((s) => el("div", { class: "swatch" }, el("i", { style: `background:${items.get(s.id).color || "#ccc"}` }), s.label)));
  const mini = $("#mini-score");
  mini.replaceChildren(el("b", { style: `background:${b === "high" ? "#bfe3cb" : b === "mid" ? "#f6d6c6" : "#f2c4c0"}` }, Math.round(full)), VERDICT[b][0], " ↓");
  mini.hidden = false;
  renderSlots(); // show effect tags on the cards
}

// hide the phone shortcut while the full result is already on screen, or when there's no result
new IntersectionObserver(([e]) => { if (lastResult) $("#mini-score").hidden = e.isIntersecting || currentTab() !== "check"; }, { threshold: 0.25 }).observe($("#result"));
$("#mini-score").addEventListener("click", () => $("#result").scrollIntoView({ behavior: "smooth", block: "start" }));

function countUp(node, to) {
  const from = Number(node.textContent) || 0;
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / 600);
    node.textContent = String(Math.round(from + (to - from) * (1 - Math.pow(1 - k, 3))));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setActiveChip(id) { document.querySelectorAll("#check-examples .chip").forEach((c) => c.classList.toggle("active", c.dataset.id === id)); }

async function loadCheckExample(o) {
  await loadExamples();
  slots = BASE_SLOTS.map(([key, label]) => ({ key, label, id: null }));
  o.items.forEach(([slot, id]) => { const s = slots.find((x) => x.key === slot); if (s) s.id = ex(id); });
  setActiveChip(o.id); renderSlots(); runCheck();
}

$("#add-piece").addEventListener("click", () => {
  if (slots.length >= 6) return;
  slots.push({ key: `extra${slots.length}`, label: "Extra piece", id: null });
  renderSlots();
  pick((f) => setSlot(slots.length - 1, f));
});
$("#clear-check").addEventListener("click", () => { slots = BASE_SLOTS.map(([key, label]) => ({ key, label, id: null })); lastResult = null; setActiveChip(null); renderSlots(); runCheck(); });

document.addEventListener("paste", (e) => {
  const files = [...(e.clipboardData?.files || [])].filter((f) => f.type.startsWith("image/"));
  if (!files.length || currentTab() !== "check") return;
  let k = slots.findIndex((s) => !s.id);
  if (k < 0 && slots.length < 6) { slots.push({ key: `extra${slots.length}`, label: "Extra piece", id: null }); k = slots.length - 1; }
  if (k < 0) { toast("All six slots are full. Remove a piece first."); return; }
  setSlot(k, files);
});

// ================================================================== COMBINATIONS
const CATS = [["top", "Tops", true], ["bottom", "Bottoms", true], ["shoes", "Shoes", false], ["accessory", "Accessories", false]];
let wardrobe = { top: [], bottom: [], shoes: [], accessory: [] };

function renderWardrobe() {
  $("#wardrobe").replaceChildren(...CATS.map(([key, label, required]) => {
    const tray = el("div", { class: "tray" },
      ...wardrobe[key].map((id, k) => thumb(id, () => { wardrobe[key].splice(k, 1); renderWardrobe(); })),
      el("button", { class: "add-tile", type: "button", onclick: () => pick((f) => { wardrobe[key].push(...addFiles(f)); renderWardrobe(); }), "aria-label": `Add ${label.toLowerCase()}` }, el("b", {}, "+"), "Add"));
    droppable(tray, (f) => { wardrobe[key].push(...addFiles(f)); renderWardrobe(); });
    return el("div", { class: "card" }, el("h3", {}, label, " ", el("span", { class: "muted" }, required ? "· required" : "· optional")), tray);
  }));
  const groups = CATS.map(([k]) => wardrobe[k].filter((id) => items.get(id)?.status !== "error")).filter((g) => g.length);
  const n = groups.reduce((a, g) => a * g.length, 1);
  const ok = wardrobe.top.length && wardrobe.bottom.length;
  const pending = Object.values(wardrobe).flat().some((id) => items.get(id)?.status === "loading");
  $("#run-combos").disabled = !ok || pending;
  $("#combos-count").textContent = !ok ? "Add at least one top and one bottom." : pending ? "Analysing photos…" : `${n} combination${n === 1 ? "" : "s"} to compare${n > 2000 ? " (the first 2,000 will be ranked)" : ""}.`;
}

async function runCombos() {
  const groups = CATS.map(([k, label]) => wardrobe[k].filter(ready).map((id) => ({ id, key: k, label }))).filter((g) => g.length);
  let combos = [[]];
  for (const g of groups) combos = combos.flatMap((c) => g.map((x) => [...c, x]));
  combos = combos.slice(0, 2000);
  const btn = $("#run-combos");
  btn.disabled = true; btn.textContent = "Ranking…";
  try {
    const sc = await scoreOutfits(combos.map((c) => c.map((x) => x.id)));
    const ranked = combos.map((c, k) => ({ c, s: sc[k] })).sort((a, b) => b.s - a.s);
    const card = ({ c, s }, k, label) => el("article", { class: "card outfit-card" },
      el("header", {}, el("span", { class: "rank" }, label || `#${k + 1}`), el("span", { class: `badge ${band(s)}` }, Math.round(s))),
      el("div", { class: "outfit-thumbs" }, c.map((x) => el("img", { src: items.get(x.id).src, alt: x.label }))),
      el("button", { class: "btn ghost small", type: "button", onclick: () => openInCheck(c) }, "Open in outfit check →"));
    const top = ranked.slice(0, 6);
    const worst = ranked.length > 8 ? ranked[ranked.length - 1] : null;
    $("#combos-results").replaceChildren(...[
      el("h2", { class: "section-title", style: "grid-column:1/-1" }, `Your strongest outfits out of ${ranked.length}`),
      ...top.map((r, k) => card(r, k)),
      worst ? el("h2", { class: "section-title", style: "grid-column:1/-1" }, "And the one to avoid") : null,
      worst ? card(worst, 0, "Lowest") : null].filter(Boolean));
    $("#combos-results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) { toast(e.message, "error"); }
  finally { btn.textContent = "Rank all combinations"; renderWardrobe(); }
}

function openInCheck(combo) {
  slots = BASE_SLOTS.map(([key, label]) => ({ key, label, id: null }));
  combo.forEach((x) => { const s = slots.find((y) => y.key === x.key); if (s) s.id = x.id; });
  setActiveChip(null); go("check"); renderSlots(); runCheck();
}

$("#run-combos").addEventListener("click", runCombos);
$("#load-wardrobe").addEventListener("click", async () => {
  const e = await loadExamples();
  wardrobe = Object.fromEntries(Object.entries(e.wardrobe).map(([k, v]) => [k, v.map(ex)]));
  $("#combos-results").replaceChildren(); renderWardrobe(); runCombos();
});
$("#clear-wardrobe").addEventListener("click", () => { wardrobe = { top: [], bottom: [], shoes: [], accessory: [] }; $("#combos-results").replaceChildren(); renderWardrobe(); });

// ================================================================== COMPLETE A LOOK
let base = [], cands = [], originalId = null, completeRun = 0;

function renderComplete() {
  const mk = (arr, label, onAdd) => {
    const tray = el("div", { class: "tray" },
      ...arr.map((id, k) => thumb(id, () => { arr.splice(k, 1); originalId = arr === cands && id === originalId ? null : originalId; renderComplete(); scheduleComplete(); })),
      el("button", { class: "add-tile", type: "button", onclick: () => pick((f) => { onAdd(addFiles(f)); }), "aria-label": label }, el("b", {}, "+"), "Add"));
    droppable(tray, (f) => onAdd(addFiles(f)));
    return tray;
  };
  $("#base-tray").replaceWith(Object.assign(mk(base, "Add a piece you're wearing", (ids) => { base.push(...ids); renderComplete(); }), { id: "base-tray" }));
  $("#cand-tray").replaceWith(Object.assign(mk(cands, "Add an option", (ids) => { cands.push(...ids); renderComplete(); }), { id: "cand-tray" }));
  $("#base-count").textContent = `· ${base.length}`;
  $("#cand-count").textContent = `· ${cands.length}`;
  scheduleComplete();
}

let completeTimer = null;
function scheduleComplete() { clearTimeout(completeTimer); completeTimer = setTimeout(runComplete, 150); }

async function runComplete() {
  const out = $("#complete-results");
  const b = base.filter(ready), c = cands.filter(ready);
  const pending = [...base, ...cands].some((id) => items.get(id)?.status === "loading");
  if (!b.length || c.length < 2) {
    out.replaceChildren(el("p", { class: "muted" }, pending ? "Analysing photos…" : "Add at least one piece you're wearing and two options to compare."));
    return;
  }
  const run = ++completeRun;
  try {
    const sc = await scoreOutfits(c.map((id) => [...b, id]));
    if (run !== completeRun) return;
    const ranked = c.map((id, k) => ({ id, s: sc[k] })).sort((x, y) => y.s - x.s);
    const best = ranked[0].s;
    out.replaceChildren(...[
      el("h2", { class: "section-title" }, "The model's ranking"),
      ...ranked.map(({ id, s }, k) => el("div", { class: `card cand-row ${k === 0 ? "best" : ""}` },
        el("span", { class: "pos" }, k + 1),
        el("img", { src: items.get(id).src, alt: `Option ${k + 1}` }),
        el("div", {},
          el("div", { class: "meter", "aria-hidden": "true" }, el("span", { style: `width:${Math.max(3, s)}%` })),
          el("div", { class: "cand-tags" },
            k === 0 ? el("span", { class: "tag good" }, "Best match") : null,
            id === originalId ? el("span", { class: "tag orig" }, "The piece in the original outfit") : null,
            k > 0 && best - s < 3 ? el("span", { class: "tag" }, "Almost tied") : null)),
        el("span", { class: `badge ${band(s)}` }, Math.round(s)))),
      originalId ? el("p", { class: "note" }, ranked[0].id === originalId
        ? "The model picked the piece from the original outfit."
        : "The original outfit used a different piece. The model gets this right 60% of the time with four options.") : null].filter(Boolean));
  } catch (e) { toast(e.message, "error"); }
}

function openComplete(baseIds, replacedId) {
  base = [...baseIds]; cands = replacedId ? [replacedId] : []; originalId = null;
  go("complete"); renderComplete();
  toast("Add a few alternatives for the missing piece: the current one is already in the list for comparison.");
}

$("#load-complete").addEventListener("click", async () => {
  const e = await loadExamples();
  base = e.complete.base.map(ex); cands = e.complete.candidates.map(ex); originalId = ex(e.complete.candidates[e.complete.original]);
  renderComplete();
});
$("#clear-complete").addEventListener("click", () => { base = []; cands = []; originalId = null; renderComplete(); });

// ================================================================== tabs (hash routing)
const TABS = ["check", "combos", "complete", "how"];
const currentTab = () => (TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "check");
function go(tab) { if (location.hash.slice(1) !== tab) location.hash = tab; else showTab(); }
function showTab() {
  const t = currentTab();
  document.querySelectorAll("[data-panel]").forEach((p) => (p.hidden = p.dataset.panel !== t));
  document.querySelectorAll("[data-tab]").forEach((a) => a.setAttribute("aria-selected", String(a.dataset.tab === t)));
  $("#mini-score").hidden = t !== "check" || !lastResult;
  window.scrollTo({ top: 0 });
}
window.addEventListener("hashchange", showTab);

// re-render whichever views show items whenever an upload finishes
listeners.add(() => { renderSlots(); renderWardrobe(); scheduleCheck(); renderComplete(); });

// ================================================================== boot
(async function boot() {
  showTab(); renderSlots(); renderWardrobe(); renderComplete();
  try {
    const e = await loadExamples();
    $("#check-examples").append(...e.outfits.map((o) => el("button", { class: "chip", type: "button", "data-id": o.id, onclick: () => loadCheckExample(o) }, o.name)));
    if (e.credit) $("#credit").textContent = `${e.credit} Your photos are processed in memory and not stored.`;
  } catch { /* examples are optional */ }
})();
