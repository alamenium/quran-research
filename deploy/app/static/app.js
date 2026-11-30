/* TrueVerse v2-c2c ui.
 * one circle button. record, identify, show the ayahs.
 * the ring around the button is a real web audio waveform, not a fake animation. */

const $ = id => document.getElementById(id);

const btnRecord   = $("btn-record");
const btnIcon     = $("btn-icon");
const btnAgain    = $("btn-again");
const recLabel    = $("recorder-label");
const resultEl    = $("result");
const resultRef   = $("result-ref");
const versesEl    = $("verses");
const errorMsg    = $("error-msg");
const canvas      = $("viz-canvas");
const ctx         = canvas.getContext("2d");
// local-only controls (present in markup, revealed by initLocal when available)
const btnFile     = $("btn-file");
const fileInput   = $("file-input");
const localPanel  = $("local-panel");
const compareTog  = $("compare-toggle");
const batchBox    = $("batch-result");

// ── State ────────────────────────────────────────────────────────────────────
const STATE = { IDLE: 0, RECORDING: 1, PROCESSING: 2 };
let state = STATE.IDLE;
let mediaRec = null, stream = null, chunks = [];
let audioCtx = null, analyser = null, vizFrame = null;
let compareMode = false;   // when on, audio is sent to /compare (v2-c2c vs v1-textmatch)

// ── Arabic numerals ───────────────────────────────────────────────────────────
const toArab = n => String(n).replace(/\d/g, d => "٠١٢٣٤٥٦٧٨٩"[+d]);

// ── Bismillah detection (same logic as original Tarteel) ─────────────────────
const BSM_STRIP = "بسم الله الرحمن الرحيم";
const BSM_WORDS = 4;
const stripDia  = s => (s||"").replace(/[ً-ٰٟۖ-ۭـ]/g,"");

function hasBismillah(surah, text) {
  if (surah === 1 || surah === 9) return false;
  return stripDia(text).startsWith(stripDia(BSM_STRIP));
}

// ── Visualizer ────────────────────────────────────────────────────────────────
function startViz(srcStream) {
  audioCtx  = new AudioContext();
  analyser  = audioCtx.createAnalyser();
  analyser.fftSize = 256;
  audioCtx.createMediaStreamSource(srcStream).connect(analyser);
  const buf = new Uint8Array(analyser.frequencyBinCount);
  const W = canvas.offsetWidth * window.devicePixelRatio;
  canvas.width = canvas.height = W;
  const R = W / 2, BAR = W * 0.06, GAP = W * 0.36;

  function draw() {
    analyser.getByteFrequencyData(buf);
    ctx.clearRect(0, 0, W, W);
    const bars = 48;
    for (let i = 0; i < bars; i++) {
      const amp   = buf[Math.floor(i * buf.length / bars)] / 255;
      const angle = (i / bars) * Math.PI * 2 - Math.PI / 2;
      const len   = GAP * 0.15 + amp * GAP * 0.55;
      const x1    = R + Math.cos(angle) * GAP;
      const y1    = R + Math.sin(angle) * GAP;
      const x2    = R + Math.cos(angle) * (GAP + len);
      const y2    = R + Math.sin(angle) * (GAP + len);
      const alpha = 0.35 + amp * 0.65;
      ctx.strokeStyle = `rgba(184, 152, 106, ${alpha})`;
      ctx.lineWidth   = BAR;
      ctx.lineCap     = "round";
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    vizFrame = requestAnimationFrame(draw);
  }
  draw();
}

function stopViz() {
  if (vizFrame) { cancelAnimationFrame(vizFrame); vizFrame = null; }
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// ── Icons ─────────────────────────────────────────────────────────────────────
const ICON_MIC = `<svg class="icon-mic" width="28" height="28" viewBox="0 0 24 24" fill="none">
  <rect x="9" y="2" width="6" height="11" rx="3" fill="#8a7e6b"/>
  <path d="M19 11a7 7 0 0 1-14 0M12 19v3M8 22h8" stroke="#8a7e6b" stroke-width="1.8" stroke-linecap="round" fill="none"/>
</svg>`;
const ICON_STOP    = `<span class="icon-stop"></span>`;
const ICON_SPINNER = `<span class="icon-spinner"></span>`;

// ── Transition helpers ────────────────────────────────────────────────────────
function setIdle() {
  state = STATE.IDLE;
  btnRecord.className = "";
  btnIcon.innerHTML   = ICON_MIC;
  recLabel.textContent = "Tap to recite";
  btnRecord.disabled  = false;
}

function setRecording() {
  state = STATE.RECORDING;
  btnRecord.className = "recording";
  btnIcon.innerHTML   = ICON_STOP;
  recLabel.textContent = "Recording… tap to stop";
}

function setProcessing() {
  state = STATE.PROCESSING;
  btnRecord.className = "processing";
  btnIcon.innerHTML   = ICON_SPINNER;
  recLabel.textContent = "Identifying…";
  btnRecord.disabled  = true;
}

// ── Live (accumulating) recording ────────────────────────────────────────────
// As you recite, we periodically send EVERYTHING captured so far to /identify.
// Because each request carries full context (not an isolated chunk), the match
// stays accurate and naturally grows: 36:1 -> 36:1-2 -> 36:1-5.
const LIVE_INTERVAL_MS = 1600;   // how often to re-identify while reciting
let liveTimer = null;
let inFlight = false;
let mimeType = "audio/webm";
let lastSeq = 0;        // request sequence, so a slow response can't overwrite a newer one
let renderedSeq = 0;

async function startRecording() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
  } catch {
    recLabel.textContent = "Microphone access denied";
    return;
  }
  chunks = [];
  lastSeq = renderedSeq = 0;
  mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
  mediaRec = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  mediaRec.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data); };
  mediaRec.onstop = onRecordingStop;
  // timeslice => fires ondataavailable periodically so `chunks` keeps growing
  mediaRec.start(800);

  setRecording();
  startViz(stream);
  // show the result panel immediately; it fills in as you recite
  resultEl.hidden = false;
  versesEl.innerHTML = "";
  errorMsg.hidden = true;
  resultRef.textContent = "Listening…";

  // compare mode runs two models, so it's a single pass on stop (not live).
  if (compareMode) {
    resultRef.textContent = "Recording… tap to compare";
  } else {
    liveTimer = setInterval(sendSnapshot, LIVE_INTERVAL_MS);
  }
}

function stopRecording() {
  if (!mediaRec) return;
  clearInterval(liveTimer); liveTimer = null;
  stopViz();
  setProcessing();
  mediaRec.stop();                 // flushes a final chunk -> onRecordingStop
  stream.getTracks().forEach(t => t.stop());
}

// Send the audio captured so far (full clip from the start) for a live update.
async function sendSnapshot(isFinal = false) {
  if (inFlight || chunks.length === 0) return;
  inFlight = true;
  const seq = ++lastSeq;
  const blob = new Blob(chunks, { type: mimeType || "audio/webm" });
  const fd = new FormData();
  fd.append("audio", blob, "rec.webm");
  try {
    const resp = await fetch("/identify", { method: "POST", body: fd });
    if (resp.ok) {
      const data = await resp.json();
      // only render if this is the newest response we've seen
      if (seq >= renderedSeq) { renderedSeq = seq; renderResult(data, !isFinal); }
    }
  } catch { /* transient during streaming; keep going */ }
  inFlight = false;
}

async function onRecordingStop() {
  // one final, authoritative pass over the complete recording
  inFlight = false;
  if (compareMode) {
    await runCompare(new Blob(chunks, { type: mimeType || "audio/webm" }), "rec.webm")
      .catch(() => showError("compare failed"));
  } else {
    await sendSnapshot(true);
  }
  setIdle();
}

// ── Rendering ─────────────────────────────────────────────────────────────────
function buildVerseEl(ayah, text, isFirst, surah) {
  const span = document.createElement("span");
  span.className = "verse verse--recited";
  span.setAttribute("data-ayah", ayah);

  const textEl = document.createElement("span");
  textEl.className = "verse-text";

  let words = text.split(/\s+/).filter(Boolean);
  if (isFirst && hasBismillah(surah, text)) words = words.slice(BSM_WORDS);

  words.forEach((w, i) => {
    const wEl = document.createElement("span");
    wEl.className = "word";
    wEl.textContent = w;
    textEl.appendChild(wEl);
    if (i < words.length - 1) textEl.appendChild(document.createTextNode(" "));
  });

  const marker = document.createElement("span");
  marker.className = "verse-marker";
  marker.textContent = ` ۝${toArab(ayah)} `;

  span.appendChild(textEl);
  span.appendChild(marker);
  return span;
}

function renderResult(d, live = false) {
  if (!d.found || !d.verses?.length) {
    // while recording, short audio often hasnt matched yet. keep "listening"
    // instead of flashing an error, only show "no match" on the final pass.
    if (live) {
      resultRef.textContent = "Listening…";
      return;
    }
    versesEl.innerHTML = "";
    showError(d.transcript ? `heard: "${d.transcript}" but no match` : "no verse matched, try again");
    resultRef.textContent = "";
    return;
  }

  versesEl.innerHTML = "";
  errorMsg.hidden = true;
  resultEl.hidden = false;

  const { surah, ayah, ayah_end, surah_name_en, score, transcript, candidates } = d;
  const ref = refStr(surah, ayah, ayah_end);
  resultRef.textContent = `${surah_name_en}  ·  ${ref}  ·  ${Math.round(score * 100)}%${live ? "  ·  ●" : ""}`;

  // primary match
  versesEl.appendChild(renderGroup(d));

  // ranked alternatives (subset-ambiguity / close calls)
  if (candidates && candidates.length) {
    const altHead = document.createElement("div");
    altHead.className = "alt-head";
    altHead.textContent = candidates.length === 1
      ? "Other possible match"
      : `Other possible matches (${candidates.length})`;
    versesEl.appendChild(altHead);

    candidates.forEach(c => {
      const g = renderGroup(c);
      g.classList.add("verse-group--alt");
      versesEl.appendChild(g);
    });
  }

  // transcript (small, below)
  if (transcript) {
    const t = document.createElement("p");
    t.className = "transcript-line";
    t.dir = "rtl";
    t.textContent = transcript;
    versesEl.appendChild(t);
  }
}

function refStr(surah, ayah, ayah_end) {
  return ayah_end && ayah_end !== ayah ? `${surah}:${ayah}–${ayah_end}` : `${surah}:${ayah}`;
}

// Build a complete verse-group element from a match record {surah, ayah,
// ayah_end, surah_name_en, score, verses[]}.
function renderGroup(m) {
  const { surah, ayah, ayah_end, surah_name_en, score, verses } = m;
  const group = document.createElement("div");
  group.className = "verse-group";

  const header = document.createElement("div");
  header.className = "surah-header";
  const nameEl = document.createElement("span");
  nameEl.textContent = surah_name_en;
  const refEl = document.createElement("span");
  refEl.className = "ref-num";
  refEl.textContent = `${refStr(surah, ayah, ayah_end)}${score != null ? "  ·  " + Math.round(score * 100) + "%" : ""}`;
  header.appendChild(nameEl);
  header.appendChild(refEl);
  group.appendChild(header);

  const firstText = verses[0]?.text_uthmani || "";
  if (hasBismillah(surah, firstText)) {
    const bsm = document.createElement("div");
    bsm.className = "bismillah";
    bsm.dir = "rtl"; bsm.lang = "ar";
    bsm.textContent = firstText.split(/\s+/).slice(0, BSM_WORDS).join(" ");
    group.appendChild(bsm);
  }

  const body = document.createElement("div");
  body.className = "verse-body";
  body.dir = "rtl"; body.lang = "ar";
  verses.forEach((v, i) => {
    body.appendChild(buildVerseEl(v.ayah, v.text_uthmani, i === 0, surah));
    if (i < verses.length - 1) body.appendChild(document.createTextNode(" "));
  });
  group.appendChild(body);
  return group;
}

function showError(msg) {
  resultEl.hidden = false;
  versesEl.innerHTML = "";
  errorMsg.hidden = false;
  errorMsg.textContent = msg;
}

// ── Event wiring ──────────────────────────────────────────────────────────────
btnRecord.addEventListener("click", () => {
  if (state === STATE.IDLE)      startRecording();
  else if (state === STATE.RECORDING) stopRecording();
});

btnAgain.addEventListener("click", () => {
  resultEl.hidden = true;
  setIdle();
});

// Size canvas on load + resize
function sizeCanvas() {
  const w = canvas.offsetWidth;
  canvas.width = canvas.height = w * window.devicePixelRatio;
}
window.addEventListener("resize", sizeCanvas);
sizeCanvas();

// ══════════════════════════════════════════════════════════════════════════════
// File drop-in, compare, and local batch tests.
// These work against /compare and /local/* which only exist when the server runs
// from the repo checkout. The file-drop itself works everywhere (it's just an
// alternate input source for /identify or /compare).
// ══════════════════════════════════════════════════════════════════════════════

// ── small helpers ──────────────────────────────────────────────────────────────
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g,
  c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = x => (Number(x) * 100).toFixed(1) + "%";
const fmtMB = b => b ? Math.round(b / 1048576) + " MB" : "—";

// ── file drop / picker ──────────────────────────────────────────────────────────
function handleFile(file) {
  if (!file) return;
  if (state === STATE.RECORDING) stopRecording();
  resultEl.hidden = false;
  versesEl.innerHTML = "";
  errorMsg.hidden = true;
  setProcessing();
  recLabel.textContent = compareMode ? "Comparing…" : "Identifying…";
  resultRef.textContent = `${file.name}…`;
  (compareMode ? runCompare(file, file.name) : runIdentify(file, file.name))
    .catch(() => showError("could not process that file"))
    .finally(setIdle);
}

async function runIdentify(blob, filename) {
  const fd = new FormData();
  fd.append("audio", blob, filename);
  const resp = await fetch("/identify", { method: "POST", body: fd });
  if (!resp.ok) { showError("server error"); return; }
  renderResult(await resp.json(), false);
}

function wireFiles() {
  btnFile.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", e => {
    if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
    fileInput.value = "";
  });
  // drag + drop anywhere on the page
  let depth = 0;
  window.addEventListener("dragenter", e => {
    e.preventDefault(); depth++; document.body.classList.add("dragging");
  });
  window.addEventListener("dragover", e => e.preventDefault());
  window.addEventListener("dragleave", e => {
    e.preventDefault(); if (--depth <= 0) document.body.classList.remove("dragging");
  });
  window.addEventListener("drop", e => {
    e.preventDefault(); depth = 0; document.body.classList.remove("dragging");
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFile(f);
  });
}

// ── compare (v2-c2c vs v1-textmatch) ───────────────────────────────────────────────────
async function runCompare(blob, filename) {
  resultEl.hidden = false;
  errorMsg.hidden = true;
  versesEl.innerHTML = "";
  resultRef.textContent = "Comparing…";
  const fd = new FormData();
  fd.append("audio", blob, filename);
  const resp = await fetch("/compare", { method: "POST", body: fd });
  if (!resp.ok) { showError("compare failed"); return; }
  renderCompare(await resp.json());
}

function renderCompare(d) {
  versesEl.innerHTML = "";
  errorMsg.hidden = true;
  resultEl.hidden = false;
  const { ours, v1, agreement, model_size } = d;
  resultRef.textContent = agreement.match ? "Both models agree" : "Models differ";

  const banner = el("div", "compare-banner " + (agreement.match ? "agree" : "differ"));
  banner.textContent = agreement.match
    ? `Both agree — ${refStr(ours.surah, ours.ayah, ours.ayah_end)}`
    : `Models differ — ${agreement.overlap} ayah${agreement.overlap === 1 ? "" : "s"} in common`;
  versesEl.appendChild(banner);

  const grid = el("div", "compare-grid");
  grid.appendChild(compareCol("TrueVerse v2-c2c", ours, model_size && model_size.ours));
  grid.appendChild(compareCol("TrueVerse v1-textmatch", v1, model_size && model_size.v1));
  versesEl.appendChild(grid);
}

function compareCol(title, side, sizeBytes) {
  const col = el("div", "compare-col");
  const head = el("div", "compare-col-head");
  head.appendChild(el("span", "compare-col-title", title));
  head.appendChild(el("span", "compare-col-meta", fmtMB(sizeBytes)));
  col.appendChild(head);

  if (side && side.found && side.verses && side.verses.length) {
    col.appendChild(renderGroup(side));
    if (side.transcript) {
      const t = el("p", "transcript-line", side.transcript);
      t.dir = "rtl";
      col.appendChild(t);
    }
  } else {
    const msg = side && side.error ? `error: ${side.error}`
      : side && side.transcript ? `heard “${side.transcript}” — no match`
      : "no verse matched";
    col.appendChild(el("div", "compare-none", msg));
  }
  return col;
}

// ── local panel + batch tests ────────────────────────────────────────────────────
async function initLocal() {
  let info;
  try { info = await (await fetch("/local/status")).json(); }
  catch { return; }
  if (!info || !info.local) return;

  localPanel.hidden = false;
  compareTog.addEventListener("change", e => { compareMode = e.target.checked; });

  // lock the professional test unless the (~25GB) reciter set is downloaded
  const rec = info.reciters || {};
  const proBtn = $("pro-btn"), proN = $("pro-n"), lock = $("pro-lock-msg"), proEm = $("pro-em");
  if (!rec.available) {
    proBtn.disabled = true; proN.disabled = true; proBtn.classList.add("locked");
    lock.hidden = false;
    lock.textContent = "Professional reciters aren’t downloaded yet — run "
      + "tools/download_reciters.py to fetch them, then this test unlocks.";
  } else {
    proEm.textContent = `${rec.count} reciters`;
  }

  // lock corpus-based tests if their corpus isn't present
  const corp = info.corpora || {};
  if (!corp.set_a) lockBtn("set_a", "Set A not found");
  if (!corp.personal193) lockBtn("personal193", "personal-193 corpus not built");

  document.querySelectorAll(".test-btn").forEach(b => {
    b.addEventListener("click", () => {
      if (b.disabled) return;
      const test = b.dataset.test;
      const spec = test === "pro"
        ? { test: "pro", n: parseInt(proN.value || "50", 10) }
        : { test };
      startBatch(spec);
    });
  });
}

function lockBtn(test, msg) {
  const b = document.querySelector(`.test-btn[data-test="${test}"]`);
  if (b) { b.disabled = true; b.classList.add("locked"); b.title = msg; }
}

function setBatchBusy(busy) {
  document.querySelectorAll(".test-btn").forEach(b => {
    if (!b.classList.contains("locked")) b.disabled = busy;
  });
  const proN = $("pro-n");
  if (proN && !proN.classList.contains("locked") && !$("pro-btn").classList.contains("locked")) {
    proN.disabled = busy;
  }
}

async function startBatch(spec) {
  setBatchBusy(true);
  batchBox.hidden = false;
  batchBox.innerHTML = `<div class="batch-head">starting ${esc(spec.test)}…</div>`;
  try {
    const resp = await fetch("/local/batch", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    });
    if (!resp.ok) {
      const e = await resp.json().catch(() => ({}));
      batchBox.innerHTML = `<div class="batch-err">${esc(e.detail || ("error " + resp.status))}</div>`;
      setBatchBusy(false);
      return;
    }
    const { job_id } = await resp.json();
    pollBatch(job_id);
  } catch (e) {
    batchBox.innerHTML = `<div class="batch-err">${esc(String(e))}</div>`;
    setBatchBusy(false);
  }
}

async function pollBatch(id) {
  try {
    const s = await (await fetch(`/local/batch/${id}`)).json();
    renderBatch(s);
    if (s.state === "running" || s.state === "starting") {
      setTimeout(() => pollBatch(id), 700);
    } else {
      setBatchBusy(false);
    }
  } catch {
    setTimeout(() => pollBatch(id), 1500);
  }
}

function renderBatch(s) {
  batchBox.hidden = false;
  if (s.state === "error") {
    batchBox.innerHTML = `<div class="batch-err">batch failed: ${esc(s.error || "unknown")}</div>`;
    return;
  }
  let html = `<div class="batch-head">${esc(s.desc || s.test)} · ${esc(s.state)}`
    + (s.elapsed ? ` · ${s.elapsed}s` : "") + `</div>`;

  const impls = Object.keys(s.progress || {});
  if (s.state !== "done" && impls.length) {
    html += impls.map(l => {
      const p = s.progress[l] || {};
      const t = p.total || 0, dn = p.done || 0;
      const w = t ? Math.round(100 * dn / t) : 0;
      return `<div class="bar-row"><span>${esc(l)}</span>`
        + `<div class="bar"><i style="width:${w}%"></i></div>`
        + `<span>${dn}/${t || "?"}</span></div>`;
    }).join("");
  }
  if (s.result && s.result.results) html += batchTable(s.result);
  batchBox.innerHTML = html;
}

function batchTable(r) {
  const labels = Object.keys(r.results);
  let t = `<table class="batch-tbl"><thead><tr><th></th><th>Recall</th>`
    + `<th>Prec</th><th>Acc</th><th>SeqAcc</th><th>ms/clip</th></tr></thead><tbody>`;
  labels.forEach(l => {
    const m = r.results[l];
    const ms = (m.wall_time_s && m.n) ? Math.round(m.wall_time_s / m.n * 1000) : 0;
    t += `<tr><td class="lbl">${esc(l)}</td><td>${pct(m.recall)}</td>`
      + `<td>${pct(m.precision)}</td><td>${pct(m.acc)}</td>`
      + `<td>${pct(m.seq)}</td><td>${ms}</td></tr>`;
  });
  t += `</tbody></table>`;
  const h = r.head_to_head;
  if (h) {
    t += `<div class="batch-h2h">exact-sequence head-to-head — `
      + Object.keys(h).map(k => `${esc(k.replace(/_/g, " "))}: ${h[k]}`).join(" · ")
      + `</div>`;
  }
  return t;
}

// ── boot ──────────────────────────────────────────────────────────────────────
wireFiles();
initLocal();
