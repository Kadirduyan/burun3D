// Uygulama: Kisi 1-2-3 kuyrugu, yukleme -> is -> goruntuleyici, araclar, karsilastirma, disa aktarma.
import * as api from "./api.js";
import { renderZones, escapeHtml } from "./upload.js";
import { Viewer, STD_VIEWS } from "./viewer.js";
import { fmtValue, stepFor, MEASURES } from "./tools.js";
import { buildPafta, canvasToPdf, download } from "./pafta.js";

const $ = (id) => document.getElementById(id);
const IMG_RE = /\.(jpe?g|png|webp|heic|heif)$/i;
const VID_RE = /\.(mp4|mov|m4v|webm)$/i;

const persons = [1, 2, 3].map((n) => ({
  key: `kisi${n}`, label: `Kişi ${n}`,
  files: {}, video: null, urls: {}, check: null, assignNotes: {},
  job: null, status: "empty", queuePos: null, session: null, result: null,
  t0: null, t1: null, values: null, history: [],
}));
let active = persons[0];
window.burun3d = { viewer: null, persons };  // konsoldan dogrulama icin (model acilinca viewer eklenir)
let viewer = null;
let checkTimer = null;
let checkSeq = 0;

// ------------------------------------------------------------------ yardimcilar
function toast(msg, ms = 3200) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), ms);
}
const secs = (s) => `${s.toFixed(1).replace(".", ",")} sn`;
const isImg = (f) => f.type.startsWith("image/") || IMG_RE.test(f.name);
const isVid = (f) => f.type.startsWith("video/") || VID_RE.test(f.name);

function setUrl(p, slot, file) {
  if (p.urls[slot]) URL.revokeObjectURL(p.urls[slot]);
  p.urls[slot] = file ? URL.createObjectURL(file) : null;
}

// ------------------------------------------------------------------ sekmeler + sure
const BADGE = { empty: "", ready: "Hazır değil", queued: "Sırada", running: "Çalışıyor", done: "Model hazır", failed: "Hata" };

function renderTabs() {
  const nav = $("personTabs");
  nav.innerHTML = "";
  for (const p of persons) {
    const b = document.createElement("button");
    b.className = "tab" + (p === active ? " on" : "");
    let badge = BADGE[p.status] || "";
    if (p.status === "queued" && p.queuePos) badge = `Sırada ${p.queuePos}.`;
    const cls = p.status === "done" ? "done" : p.status === "failed" ? "fail" : ["queued", "running"].includes(p.status) ? "run" : "";
    b.innerHTML = `${p.label}${badge ? ` <span class="badge ${cls}">${badge}</span>` : ""}`;
    b.addEventListener("click", () => switchPerson(p));
    nav.appendChild(b);
  }
}

function tickTimer() {
  const p = active;
  const el = $("timerValue");
  if (p.t0) {
    const end = p.t1 ?? performance.now();
    el.textContent = secs((end - p.t0) / 1000);
    $("timer").style.background = p.t1 ? "rgba(111,227,196,.25)" : "rgba(255,210,122,.25)";
  } else {
    el.textContent = "—";
    $("timer").style.background = "";
  }
  if (p.t0 && !p.t1 && !$("progressBox").hidden) $("progressTime").textContent = secs((performance.now() - p.t0) / 1000);
  requestAnimationFrame(tickTimer);
}

function switchPerson(p) {
  active = p;
  renderTabs();
  if (p.status === "done" && p.session) openViewer(p);
  else showUpload();
}

// ------------------------------------------------------------------ yukleme ekrani
function showUpload() {
  $("viewerScreen").hidden = true;
  $("uploadScreen").hidden = false;
  $("uploadTitle").textContent = `${active.label} — Fotoğrafları yükleyin`;
  renderUpload();
  renderProgress();
}

function renderUpload() {
  renderZones($("zones"), active, {
    onFile: (slot, f) => setSlot(active, slot, f),
    onClear: (slot) => setSlot(active, slot, null),
  });
  const p = active;
  const missing = api.REQUIRED.filter((v) => !p.files[v]);
  const busy = ["queued", "running"].includes(p.status);
  $("btnGenerate").disabled = missing.length > 0 || busy;
  $("btnGenerate").textContent = busy ? "Model hazırlanıyor…" : "3D modeli oluştur";
  const ready = readyPersons();
  $("btnGenerateAll").hidden = ready.length < 2;
  $("btnGenerateAll").textContent = `Tüm kişileri sırayla oluştur (${ready.map((q) => q.label.replace("Kişi ", "")).join(" → ")})`;
  const s = $("checkSummary");
  if (missing.length) s.innerHTML = `<span class="muted">Eksik zorunlu fotoğraf: ${missing.length}</span>`;
  else if (p.check && p.check.ok) s.innerHTML = `<span style="color:var(--ok)">✔ Fotoğraflar uygun.</span>`;
  else if (p.check) s.innerHTML = `<span style="color:var(--warn)">Bazı fotoğraflarda uyarı var — yine de devam edebilirsiniz.</span>`;
  else s.innerHTML = `<span class="muted">Fotoğraflar kontrol ediliyor…</span>`;
}

function setSlot(p, slot, file) {
  if (slot === "video") {
    if (file && !isVid(file)) return toast("Bu alan video içindir.");
    p.video = file;
  } else {
    if (file && !isImg(file)) return toast("Bu alana fotoğraf bırakın.");
    if (file) p.files[slot] = file; else delete p.files[slot];
    delete p.assignNotes[slot];
  }
  setUrl(p, slot, file);
  if (p.status === "empty") p.status = "ready";
  if (p === active) renderUpload();
  scheduleCheck(p);
}

function scheduleCheck(p) {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(() => runCheck(p), 250);
}

async function runCheck(p) {
  if (!Object.keys(p.files).length) { p.check = null; if (p === active) renderUpload(); return; }
  const seq = ++checkSeq;
  try {
    const res = await api.check(p.files);
    if (seq !== checkSeq) return;
    p.check = res;
  } catch (e) {
    p.check = null;
    toast("Kontrol yapılamadı: " + e.message);
  }
  if (p === active && !$("uploadScreen").hidden) renderUpload();
}

/** Toplu birakma: adsiz fotograflari sunucu gorunumlere dagitir */
async function dropAll(fileList) {
  const p = active;
  const files = [...fileList];
  const vids = files.filter(isVid), imgs = files.filter(isImg);
  if (vids.length) { p.video = vids[0]; setUrl(p, "video", vids[0]); }
  if (!imgs.length) { renderUpload(); return; }
  $("checkSummary").innerHTML = `<span class="muted">${imgs.length} fotoğraf inceleniyor, açılar bulunuyor…</span>`;
  try {
    const res = await api.assign(imgs);
    let placed = 0;
    const unplaced = [];
    for (const r of res) {
      const f = imgs[r.index];
      if (r.view && !r.duplicate) {
        p.files[r.view] = f;
        setUrl(p, r.view, f);
        p.assignNotes[r.view] = `Otomatik yerleştirildi${r.yaw !== null && r.yaw !== undefined ? ` (açı ${Math.round(r.yaw)}°)` : ""}`;
        placed++;
      } else unplaced.push(`${f.name} (${r.note || (r.duplicate ? "aynı açıdan daha iyisi var" : "yüz bulunamadı")})`);
    }
    if (p.status === "empty") p.status = "ready";
    toast(`${placed} fotoğraf yerleştirildi${unplaced.length ? `, ${unplaced.length} kullanılmadı: ${unplaced.join(", ")}` : ""}${vids.length ? ", video eklendi" : ""}.`, 4500);
  } catch (e) {
    toast("Otomatik yerleştirme yapılamadı: " + e.message);
  }
  if (p === active) renderUpload();
  scheduleCheck(p);
}

// ------------------------------------------------------------------ is gonderme + ilerleme
function showModal(check, onForce) {
  const list = $("modalList");
  const msgs = check?.messages?.length ? check.messages : ["Fotoğraf kontrolünden geçmedi."];
  list.innerHTML = msgs.map((m) => `<li class="${/eksik/i.test(m) ? "error" : ""}">${escapeHtml(m)}</li>`).join("");
  $("modalTitle").textContent = check?.can_force ? "Bazı fotoğraflarda sorun olabilir" : "Zorunlu fotoğraf eksik";
  $("modalForce").hidden = !check?.can_force;
  $("modal").hidden = false;
  $("modalCancel").onclick = () => ($("modal").hidden = true);
  $("modalForce").onclick = () => { $("modal").hidden = true; onForce(); };
}

/** Zorunlu fotograflari tam, kuyrukta/calismakta olmayan kisiler (Kisi 1 -> 2 -> 3 sirasi) */
function readyPersons() {
  return persons.filter((q) => api.REQUIRED.every((v) => q.files[v]) && !["queued", "running"].includes(q.status));
}

/** Tek tik: hazir kisiler sirayla sunucu kuyruguna (GPU'da teker teker islenir). Uyarili kisi atlanir. */
async function submitAll() {
  const skipped = [];
  for (const q of readyPersons()) {
    if (q.check && !q.check.ok) { skipped.push(q.label); continue; }
    await submit(q);
  }
  if (skipped.length) toast(`${skipped.join(", ")}: fotoğraflarda uyarı var — kişinin sekmesinden onaylayın.`);
  else toast("Kişiler sırayla kuyruğa alındı.");
}

async function submit(p, force = false) {
  if (!force && p.check && !p.check.ok) {
    return showModal(p.check, () => submit(p, true));
  }
  p.t0 = performance.now();
  p.t1 = null;
  p.status = "queued";
  p.stage = "Fotoğraflar gönderiliyor…";
  p.progress = 0;
  renderTabs();
  renderUpload();
  renderProgress();
  try {
    const { status, body } = await api.createJob(p.key, p.files, p.video, force);
    if (status === 422) {
      p.status = "ready"; p.t0 = null;
      p.check = body.check;
      renderTabs(); renderUpload(); renderProgress();
      return showModal(body.check, () => submit(p, true));
    }
    p.job = body.job.id;
    p.queuePos = body.queue_position;
    poll(p);
  } catch (e) {
    p.status = "failed"; p.error = e.message;
    renderTabs(); renderUpload(); renderProgress();
  }
}

async function poll(p) {
  try {
    const j = await api.getJob(p.job);
    p.status = j.status;
    p.stage = j.stage;
    p.progress = j.progress;
    p.queuePos = j.queue_position;
    p.serverElapsed = j.elapsed_s;
    p.result = j.result;
    if (j.status === "done") {
      // F18: sure model hazir oldugu anda durur (kuyrukta arka planda biten kisi, sekmesi acilana kadar sayiyordu)
      if (p.t0 && !p.t1) p.t1 = performance.now();
      p.session = j.session;
      p.values = null; p.history = [];
      renderTabs();
      if (p === active) openViewer(p);
      else toast(`${p.label} modeli hazır.`);
      return;
    }
    if (j.status === "failed") {
      p.error = j.error;
      renderTabs();
      if (p === active) { renderUpload(); renderProgress(); }
      return;
    }
  } catch (e) {
    p.stage = "Sunucuya ulaşılamıyor, tekrar deneniyor…";
  }
  renderTabs();
  if (p === active && !$("uploadScreen").hidden) renderProgress();
  setTimeout(() => poll(p), 400);
}

function renderProgress() {
  const p = active, box = $("progressBox");
  if (!["queued", "running", "failed"].includes(p.status)) { box.hidden = true; return; }
  box.hidden = false;
  let stage = p.stage || "Sırada bekliyor…";
  if (p.status === "queued") stage = p.queuePos ? `Sırada bekliyor (${p.queuePos}. sıra — önceki kişiler GPU'da)` : "Sırada bekliyor…";
  if (p.status === "failed") stage = "Model üretilemedi";
  $("progressStage").textContent = stage;
  $("progressBar").style.width = `${Math.round((p.progress || 0) * 100)}%`;
  $("progressBar").style.background = p.status === "failed" ? "var(--err)" : "";
  const notes = [];
  if (p.result?.video_message && p.result.video_used) notes.push(p.result.video_message);
  if (p.result?.forced) notes.push("Uyarılara rağmen devam edildi.");
  if (p.status === "failed") notes.push(p.error || "Bilinmeyen hata");
  $("progressNote").textContent = notes.join(" · ");
}

// ------------------------------------------------------------------ goruntuleyici
async function openViewer(p) {
  $("uploadScreen").hidden = true;
  $("viewerScreen").hidden = false;
  if (!viewer) initViewer();
  if (viewer.session !== p.session) {
    $("stageInfo").textContent = "Model yükleniyor…";
    try {
      await viewer.load(p.session);
    } catch (e) {
      $("stageInfo").textContent = "";
      toast("Model açılamadı: " + e.message, 6000);
      return showUpload();
    }
  }
  if (!p.values) p.values = viewer.def.zeroValues();
  if (p.t0 && !p.t1) p.t1 = performance.now();   // F18: yuklemeden duzenlenebilir modele
  buildToolPanel();
  viewer.setValues(p.values);
  const r = p.result || {};
  const info = [];
  if (r.video_used) info.push(`Videodan ${r.video_frames_used} net kare seçildi`);
  if (r.vggt_used !== undefined) info.push(r.vggt_used ? "VGGT derinliği kullanıldı" : "VGGT atlandı");
  if (viewer.meta?.scale?.ipd_mm) info.push(`Göz bebekleri arası ${String(viewer.meta.scale.ipd_mm).replace(".", ",")} mm`);
  if (p.t0 && p.t1) info.push(`Süre ${secs((p.t1 - p.t0) / 1000)}`);
  $("stageInfo").textContent = info.join(" · ");
  renderTabs();
}

function initViewer() {
  viewer = new Viewer($("glCanvas"), $("overlay"), $("stage"));
  window.burun3d = { viewer, persons };  // konsoldan dogrulama icin
  const vb = $("viewButtons");
  for (const v of STD_VIEWS) {
    const b = document.createElement("button");
    b.textContent = v.label;
    b.dataset.view = v.id;
    b.addEventListener("click", () => { viewer.setView(v.id); markView(v.id); });
    vb.appendChild(b);
  }
  $("modeButtons").addEventListener("click", (e) => {
    const m = e.target.dataset?.mode;
    if (!m) return;
    viewer.setMode(m);
    for (const b of $("modeButtons").children) b.classList.toggle("on", b.dataset.mode === m);
    updateStageLabels();
  });
  $("btnMeasure").addEventListener("click", () => {
    viewer.showMeasure = !viewer.showMeasure;
    $("btnMeasure").setAttribute("aria-pressed", viewer.showMeasure);
  });
  $("btnHeat").addEventListener("click", () => {
    viewer.setHeat(!viewer.showHeat);
    $("btnHeat").setAttribute("aria-pressed", viewer.showHeat);
    updateHeatLegend();
  });
  // perde
  const handle = $("curtainHandle");
  let drag = false;
  const moveTo = (x) => {
    const r = $("stage").getBoundingClientRect();
    viewer.curtain = Math.min(0.97, Math.max(0.03, (x - r.left) / r.width));
    handle.style.left = `${viewer.curtain * 100}%`;
  };
  handle.addEventListener("pointerdown", (e) => { drag = true; handle.setPointerCapture(e.pointerId); e.stopPropagation(); });
  handle.addEventListener("pointermove", (e) => drag && moveTo(e.clientX));
  handle.addEventListener("pointerup", () => (drag = false));
  handle.style.left = "50%";

  $("btnUndo").addEventListener("click", undo);
  $("btnReset").addEventListener("click", resetTools);
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !$("viewerScreen").hidden) { e.preventDefault(); undo(); }
  });
  $("btnGlbOrig").addEventListener("click", () => exportOriginal());
  $("btnGlbEdit").addEventListener("click", () => exportEdited());
  $("btnChanges").addEventListener("click", () => { const b = changesBlob(); saveExport("changes.json", b); download(b, `${active.key}_changes.json`); });
  $("btnPaftaPng").addEventListener("click", () => exportPafta("png"));
  $("btnPaftaPdf").addEventListener("click", () => exportPafta("pdf"));
  $("btnNew").addEventListener("click", () => showUpload());
  viewer.onMeasure = () => updateHeatLegend();
  updateStageLabels();
}

function markView(id) {
  for (const b of $("viewButtons").children) b.classList.toggle("on", b.dataset.view === id);
}

function updateStageLabels() {
  const m = viewer.mode;
  $("labelLeft").hidden = m === "single";
  $("labelRight").textContent = m === "single" ? (toolsChanged() ? "Sonrası" : "Model") : "Sonrası";
  $("curtainHandle").hidden = m !== "curtain";
}

function updateHeatLegend() {
  $("heatLegend").hidden = !viewer?.showHeat;
  if (viewer?.showHeat) $("heatMax").textContent = `${viewer.heatMax} mm`;
}

const toolsChanged = () => active.values && Object.values(active.values).some((v) => Math.abs(v) > 1e-9);

// ------------------------------------------------------------------ araclar
function buildToolPanel() {
  const meta = viewer.meta;
  const basic = $("toolsBasic"), extra = $("toolsExtra");
  basic.innerHTML = ""; extra.innerHTML = "";
  for (const t of Object.values(meta.tools)) {
    const el = document.createElement("div");
    el.className = "tool";
    el.dataset.tool = t.id;
    const step = stepFor(t.unit);
    el.innerHTML = `
      <div class="row"><span class="name">${escapeHtml(t.name)}</span><span class="val"></span></div>
      <div class="range-row"><span>${fmtValue(t.min, t.unit)}</span>
        <input type="range" min="${t.min}" max="${t.max}" step="${step}" value="${active.values[t.id] || 0}" aria-label="${escapeHtml(t.name)}">
        <span>${fmtValue(t.max, t.unit)}</span></div>`;
    const input = el.querySelector("input");
    let before = null;
    const focus = () => {
      for (const o of document.querySelectorAll(".tool")) o.classList.toggle("active", o === el);
      if (viewer.currentView !== t.view) { viewer.setView(t.view); markView(t.view); }
    };
    input.addEventListener("pointerdown", () => { before = { ...active.values }; focus(); });
    input.addEventListener("focus", focus);
    input.addEventListener("keydown", () => { if (!before) before = { ...active.values }; });
    input.addEventListener("input", () => {
      if (!before) before = { ...active.values };
      active.values[t.id] = parseFloat(input.value);
      viewer.setValues(active.values);
      refreshToolValues();
    });
    input.addEventListener("change", () => {
      if (before && before[t.id] !== active.values[t.id]) active.history.push({ values: before, tool: t.id, to: active.values[t.id] });
      before = null;
      refreshToolValues();
    });
    el.addEventListener("click", (e) => { if (e.target !== input) focus(); });
    (t.basic ? basic : extra).appendChild(el);
  }
  refreshToolValues();
}

function refreshToolValues() {
  for (const el of document.querySelectorAll(".tool")) {
    const t = viewer.meta.tools[el.dataset.tool];
    const v = active.values[t.id] || 0;
    const val = el.querySelector(".val");
    val.textContent = fmtValue(v, t.unit);
    val.classList.toggle("zero", Math.abs(v) < 1e-9);
    const input = el.querySelector("input");
    if (parseFloat(input.value) !== v) input.value = v;
  }
  $("btnUndo").disabled = !active.history.length;
  $("btnReset").disabled = !toolsChanged();
  updateStageLabels();
}

function undo() {
  const h = active.history.pop();
  if (!h) return;
  active.values = { ...h.values };
  viewer.setValues(active.values);
  refreshToolValues();
}

function resetTools() {
  if (!toolsChanged()) return;
  active.history.push({ values: { ...active.values }, tool: "reset", to: 0 });
  active.values = viewer.def.zeroValues();
  viewer.setValues(active.values);
  refreshToolValues();
}

// ------------------------------------------------------------------ disa aktarma
function changesBlob() {
  const meta = viewer.meta;
  const tools = Object.values(meta.tools);
  const data = {
    person: active.key,
    session: active.session,
    created: new Date().toISOString(),
    model: "model.glb (düzenlenmemiş)",
    units: { mm: "milimetre", "°": "derece", "%": "yüzde" },
    video_used: !!(active.result?.video_used ?? meta.video_used),
    video_frames_used: active.result?.video_frames_used ?? meta.video_frames_used ?? 0,
    values: Object.fromEntries(tools.map((t) => [t.id, active.values[t.id] || 0])),
    changes: tools.filter((t) => Math.abs(active.values[t.id] || 0) > 1e-9)
      .map((t) => ({ tool: t.id, name: t.name, value: active.values[t.id], unit: t.unit, view: t.view })),
    history: active.history.map((h) => ({ tool: h.tool, to: h.to })),
    measurements: Object.fromEntries(MEASURES.filter((m) => viewer.measureBefore[m.id] !== undefined).map((m) => [m.id, {
      name: m.name, unit: m.kind === "dist" ? "mm" : "°",
      before: +viewer.measureBefore[m.id].toFixed(2), after: +viewer.measureAfter[m.id].toFixed(2),
    }])),
    note: "Değerler modelde birebir mm/derece değişimdir; mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla kalibre edilmiştir.",
  };
  return new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
}

async function exportOriginal() {
  const r = await fetch(api.sessionUrl(active.session, "model.glb"));
  if (!r.ok) return toast("Model indirilemedi.");
  download(await r.blob(), `${active.key}_model.glb`);
}

async function exportEdited() {
  toast("Düzenlenmiş model hazırlanıyor…");
  try { const b = await viewer.exportEditedGlb(); saveExport("model_duzenlenmis.glb", b); download(b, `${active.key}_model_duzenlenmis.glb`); }
  catch (e) { toast("Dışa aktarılamadı: " + e.message); }
}

async function exportPafta(kind) {
  toast("Pafta hazırlanıyor…");
  await new Promise((r) => setTimeout(r, 30));
  const canvas = buildPafta(viewer, {
    personLabel: active.label, session: active.session, date: new Date().toLocaleString("tr-TR"),
    tools: Object.values(viewer.meta.tools), values: active.values,
    measureBefore: viewer.measureBefore, measureAfter: viewer.measureAfter,
  });
  if (kind === "png") {
    const blob = await new Promise((r) => canvas.toBlob(r, "image/png"));
    saveExport("pafta.png", blob);
    download(blob, `${active.key}_pafta.png`);
  } else {
    const pdf = await canvasToPdf(canvas);
    saveExport("pafta.pdf", pdf);
    download(pdf, `${active.key}_pafta.pdf`);
  }
  saveExport("changes.json", changesBlob());
}

/** Disa aktarilan dosyanin bir kopyasi oturum klasorune (sessions/<kisi>/<zaman>/exports/) */
async function saveExport(name, blob) {
  if (!active.session) return;
  try {
    const fd = new FormData();
    fd.append("name", name);
    fd.append("file", blob, name);
    const r = await fetch(`/api/sessions/${active.session}/exports`, { method: "POST", body: fd });
    if (!r.ok) console.warn("oturuma kaydedilemedi", name, r.status);
  } catch (e) { console.warn("oturuma kaydedilemedi", name, e); }
}

// ------------------------------------------------------------------ kayitli modeller
async function loadSaved() {
  try {
    const list = await api.listModels();
    const ul = $("savedList");
    ul.innerHTML = list.length ? "" : "<li class='muted'>Henüz model yok.</li>";
    for (const m of list) {
      const li = document.createElement("li");
      li.innerHTML = `<a>${escapeHtml(m.person)} · ${escapeHtml(m.created)}</a> <span class="muted small">(${(m.bytes / 1e6).toFixed(1).replace(".", ",")} MB)</span>`;
      li.querySelector("a").addEventListener("click", () => openSession(m.session));
      ul.appendChild(li);
    }
  } catch { /* sunucu yoksa sessiz */ }
}

function openSession(session) {
  const p = active;
  p.session = session; p.status = "done"; p.values = null; p.history = []; p.t0 = null; p.t1 = null; p.result = null;
  renderTabs();
  openViewer(p);
}

// ------------------------------------------------------------------ baslat
function init() {
  const drop = $("dropAll");
  $("fileAll").addEventListener("change", (e) => { dropAll(e.target.files); e.target.value = ""; });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); dropAll(e.dataTransfer.files); });
  $("btnGenerate").addEventListener("click", () => submit(active));
  $("btnGenerateAll").addEventListener("click", () => submitAll());
  $("savedBox").addEventListener("toggle", () => $("savedBox").open && loadSaved());
  renderTabs();
  showUpload();
  requestAnimationFrame(tickTimer);
  const q = new URLSearchParams(location.search);
  if (q.get("session")) openSession(q.get("session"));
  api.health().then((h) => {
    if (h?.errors?.pipeline) toast(/flame/i.test(h.errors.pipeline) ? "3D kafa şablonu (FLAME) dosyaları eksik: yeni model üretilemez, kayıtlı modeller açılabilir." : "3D akış hazır değil: " + h.errors.pipeline, 7000);
  }).catch(() => toast("Sunucuya ulaşılamıyor. Önce sunucuyu başlatın.", 6000));
}
init();
