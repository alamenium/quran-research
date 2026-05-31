/* c2c-direct front-end controller.
 * Reuses the original Tarteel UI shell + CSS, but instead of running a model in
 * the browser it records audio and sends it to our /identify server endpoint,
 * then renders the matched verse(s) with the same warm verse-card design. */

const $ = (id) => document.getElementById(id);
const readyState = $("ready-state");
const recordingState = $("recording-state");
const identifying = $("identifying-status");
const postRecording = $("post-recording");
const versesEl = $("verses");
const indicator = $("listening-indicator");
const modelStatus = $("model-status");
const permPrompt = $("permission-prompt");

let mediaRecorder = null;
let chunks = [];
let stream = null;

const BISMILLAH = "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ";
const BSM_WORDS = 4;

function toArabicNum(n) {
  return String(n).replace(/\d/g, (d) => "٠١٢٣٤٥٦٧٨٩"[+d]);
}
function stripDia(s) {
  return (s || "").normalize("NFC").replace(/[ً-ْٰٓ-ٕـ]/g, "");
}

function show(el, on) { el.hidden = !on; }

async function startRecording() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    show(permPrompt, true);
    return;
  }
  show(permPrompt, false);
  chunks = [];
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.ondataavailable = (e) => chunks.push(e.data);
  mediaRecorder.onstop = submit;
  mediaRecorder.start();

  show(readyState, false);
  show(postRecording, false);
  versesEl.innerHTML = "";
  show(recordingState, true);
  indicator.classList.add("active", "audio-detected");
}

function stopRecording() {
  if (!mediaRecorder) return;
  mediaRecorder.stop();
  stream.getTracks().forEach((t) => t.stop());
  indicator.classList.remove("active", "audio-detected");
  show(recordingState, false);
  show(identifying, true);
  modelStatus.textContent = "Identifying…";
}

async function submit() {
  const blob = new Blob(chunks, { type: "audio/webm" });
  const fd = new FormData();
  fd.append("audio", blob, "recording.webm");
  try {
    const r = await fetch("/identify", { method: "POST", body: fd });
    const data = await r.json();
    render(data);
  } catch (e) {
    modelStatus.textContent = "Error — try again";
  }
  show(identifying, false);
  show(postRecording, true);
}

function render(d) {
  versesEl.innerHTML = "";
  if (!d.found) {
    modelStatus.textContent = "Not recognized — try again";
    const note = document.createElement("p");
    note.className = "loading-status-sub";
    note.style.textAlign = "center";
    note.style.marginTop = "2rem";
    note.textContent = d.transcript ? `heard: ${d.transcript}` : "Could not identify the verse.";
    versesEl.appendChild(note);
    return;
  }
  modelStatus.textContent = `${d.surah_name_en} ${d.surah}:${d.ayah}${d.ayah_end ? "-" + d.ayah_end : ""}`;

  const group = document.createElement("div");
  group.className = "verse-group";

  const header = document.createElement("div");
  header.className = "surah-header";
  const ref = d.ayah_end ? `${d.surah}:${d.ayah}–${d.ayah_end}` : `${d.surah}:${d.ayah}`;
  header.textContent = `${d.surah_name_en}  ·  ${ref}`;
  group.appendChild(header);

  const fullText = d.text || "";
  const hasBsm = d.surah !== 1 && d.surah !== 9 && stripDia(fullText).startsWith(stripDia(BISMILLAH));
  if (hasBsm) {
    const bsm = document.createElement("div");
    bsm.className = "bismillah";
    bsm.dir = "rtl"; bsm.lang = "ar";
    bsm.textContent = fullText.split(/\s+/).slice(0, BSM_WORDS).join(" ");
    group.appendChild(bsm);
  }

  const body = document.createElement("div");
  body.className = "verse-body";
  body.dir = "rtl"; body.lang = "ar";

  // The server returns concatenated uthmani text for the span; show it as one
  // recited verse block (single-clip identification, no per-word streaming).
  const verseEl = document.createElement("span");
  verseEl.className = "verse verse--recited";
  const textEl = document.createElement("span");
  textEl.className = "verse-text";
  let words = fullText.split(/\s+/).filter(Boolean);
  if (hasBsm) words = words.slice(BSM_WORDS);
  words.forEach((w, i) => {
    const wEl = document.createElement("span");
    wEl.className = "word";
    wEl.textContent = w;
    textEl.appendChild(wEl);
    if (i < words.length - 1) textEl.appendChild(document.createTextNode(" "));
  });
  verseEl.appendChild(textEl);
  const marker = document.createElement("span");
  marker.className = "verse-marker";
  marker.textContent = ` ۝${toArabicNum(d.ayah_end || d.ayah)} `;
  verseEl.appendChild(marker);
  body.appendChild(verseEl);
  group.appendChild(body);
  versesEl.appendChild(group);
}

$("btn-start").addEventListener("click", startRecording);
$("btn-stop").addEventListener("click", stopRecording);
$("btn-restart").addEventListener("click", () => {
  show(postRecording, false);
  versesEl.innerHTML = "";
  show(readyState, true);
  modelStatus.textContent = "Ready";
});
