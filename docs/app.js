import { letterboxParams, toTensorData, decode, nms, masksUnion } from "./yolo.js";
import { analyzeSurface, analyzeObstacles, decide, onSurface } from "./guide.js";

const ort = window.ort;
const $ = id => document.getElementById(id);
const video = $("video"), view = $("view"), ctx = view.getContext("2d");
const durum = $("durum"), uyari = $("uyari"), olcum = $("olcum");

let info, yuzey, engel, S, running = false, alternate = false, frameNo = 0;
let lastSurf = { mask: null }, lastObs = [];
const pre = document.createElement("canvas");
const pctx = pre.getContext("2d", { willReadFrequently: true });
const maskCv = document.createElement("canvas");
const mctx = maskCv.getContext("2d");
const times = { yuzey: [], engel: [], toplam: [] };
const state = {};
let backend = "?";
// Saha ölçümü: her kare ve her uyarı kaydedilir, "Ölçümleri indir (CSV)" ile dışa aktarılır.
// ses_ms = kare yakalandı -> ses başladı (H2 ölçütü: <= 500 ms)
const kayit = [];
const TUTMA_MS = 500;      // yüzey maskesinin kayıptan sonra korunma süresi
let basla = 0;

// ---------- konuşma ----------
const speech = { last: {}, lastAt: 0, current: 0, voice: null, on: true };
function pickVoice() {
  const v = speechSynthesis.getVoices();
  speech.voice = v.find(x => x.lang && x.lang.toLowerCase().startsWith("tr")) || null;
}
speechSynthesis.onvoiceschanged = pickVoice;
function say(text, priority = 1, force = false, tCap = null) {
  const now = performance.now();
  if (!speech.on || !text) return;
  if (!force) {
    if (speech.last[text] && now - speech.last[text] < 4000) return;          // aynı uyarıyı 4 sn tekrarlama
    if (speechSynthesis.speaking && priority <= speech.current) return;      // önemsizse sözü kesme
  }
  if (speechSynthesis.speaking) speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "tr-TR"; u.rate = 1.1;
  if (tCap != null) {
    const satir = { zaman: new Date().toISOString(), tur: "uyari", mesaj: text, oncelik: priority,
      karar_ms: +(now - tCap).toFixed(1), ses_ms: "" };
    kayit.push(satir);
    u.onstart = () => { satir.ses_ms = +(performance.now() - tCap).toFixed(1); };
  }
  if (speech.voice) u.voice = speech.voice;
  speechSynthesis.speak(u);
  speech.last[text] = now; speech.lastAt = now; speech.current = priority;
  if (priority >= 3 && navigator.vibrate) navigator.vibrate(200);
}

// ---------- modeller ----------
async function loadModels() {
  info = await (await fetch("models/info.json")).json();
  S = info.imgsz;
  pre.width = pre.height = S;
  const P = info.yuzey.proto;
  maskCv.width = maskCv.height = P;
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@" + window.ORT_VERSION + "/dist/";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  const tryEp = async eps => {
    const a = await ort.InferenceSession.create("models/" + info.yuzey.file, { executionProviders: eps });
    const b = await ort.InferenceSession.create("models/" + info.engel.file, { executionProviders: eps });
    return [a, b];
  };
  const want = $("webgpu").checked && navigator.gpu;
  try {
    [yuzey, engel] = await tryEp(want ? ["webgpu", "wasm"] : ["wasm"]);
    backend = want ? "WebGPU" : "WASM";
  } catch (e) {
    console.warn("WebGPU açılmadı, WASM'a geçiliyor", e);
    [yuzey, engel] = await tryEp(["wasm"]);
    backend = "WASM";
  }
}

// ---------- kamera / video ----------
async function startCamera() {
  const s = await navigator.mediaDevices.getUserMedia({
    audio: false, video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  video.srcObject = s;
  await video.play();
}
function startFile(file) {
  video.srcObject = null;
  video.src = URL.createObjectURL(file);
  video.loop = true; video.muted = true;
  return video.play();
}

// ---------- bir kare ----------
async function step() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return;
  const tCap = performance.now();          // kare yakalama anı (gecikme ölçümünün başlangıcı)
  const lb = letterboxParams(vw, vh, S);
  pctx.fillStyle = "rgb(114,114,114)";
  pctx.fillRect(0, 0, S, S);
  pctx.drawImage(video, lb.dx, lb.dy, lb.nw, lb.nh);
  const input = new ort.Tensor("float32", toTensorData(pctx.getImageData(0, 0, S, S).data, S), [1, 3, S, S]);
  const t0 = performance.now();
  const runY = !alternate || frameNo % 2 === 0, runE = !alternate || frameNo % 2 === 1;

  if (runY) {
    const ty = performance.now();
    const o = await yuzey.run({ [yuzey.inputNames[0]]: input });
    const det = o[yuzey.outputNames[0]], pro = o[yuzey.outputNames[1]];
    const N = det.dims[2], nm = pro.dims[1], P = pro.dims[2];
    // Yüzey için eşik, engel eşiğinden 0,10 düşük (gri/aşınmış yüzeyde güven 0,3 civarında gidip geliyor)
    const confY = Math.max(0.15, $("conf").valueAsNumber - 0.10);
    const d = nms(decode(det.data, N, 1, confY, nm), 0.5, 8);
    // Zamansal yumuşatma: yüzey tek bir karede kaybolursa son maske TUTMA_MS boyunca korunur (titremeyi önler)
    const tNow = performance.now();
    if (d.length) { lastSurf = { mask: masksUnion(d, pro.data, nm, P, S), P, at: tNow }; }
    else if (!lastSurf.mask || tNow - (lastSurf.at || 0) > TUTMA_MS) { lastSurf = { mask: null, P, at: lastSurf.at }; }
    times.yuzey.push(performance.now() - ty);
  }
  if (runE) {
    const te = performance.now();
    const o = await engel.run({ [engel.inputNames[0]]: input });
    const det = o[engel.outputNames[0]];
    const nc = det.dims[1] - 4;
    lastObs = nms(decode(det.data, det.dims[2], nc, $("conf").valueAsNumber), 0.5, 20);
    times.engel.push(performance.now() - te);
  }
  times.toplam.push(performance.now() - t0);
  for (const k in times) if (times[k].length > 60) times[k].shift();
  frameNo++;
  kayit.push({ zaman: new Date().toISOString(), tur: "kare", yuzey_ms: runY ? +times.yuzey.at(-1).toFixed(1) : "",
    engel_ms: runE ? +times.engel.at(-1).toFixed(1) : "", kare_ms: +(performance.now() - tCap).toFixed(1), engel_sayisi: lastObs.length });
  if (kayit.length > 30000) kayit.splice(0, 5000);

  // karar + ses
  const surf = lastSurf.mask ? analyzeSurface(lastSurf.mask, lastSurf.P, lb)
    : { coverage: 0, bandCoverage: 0, offset: 0, top: 1 };
  const obs = analyzeObstacles(lastObs, info.engel.names, lb);
  for (const o of obs) o.onSurface = onSurface(o, lastSurf.mask, lastSurf.P, S);
  state.now = performance.now();
  const k = decide(surf, obs, state);
  if (k && k.text) { uyari.textContent = k.text; say(k.text, k.priority, false, tCap); }
  else if (k) uyari.textContent = "Yüzey üzerindesiniz";

  draw(lb, obs);
}

// ---------- çizim ----------
function draw(lb, obs) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const W = view.clientWidth, H = Math.round(W * vh / vw);
  if (view.width !== W || view.height !== H) { view.width = W; view.height = H; }
  ctx.drawImage(video, 0, 0, W, H);
  if (lastSurf.mask) {
    const P = lastSurf.P, img = mctx.createImageData(P, P);
    for (let i = 0; i < P * P; i++) if (lastSurf.mask[i]) {
      img.data[4 * i] = 255; img.data[4 * i + 1] = 215; img.data[4 * i + 3] = 130;
    }
    mctx.putImageData(img, 0, 0);
    const r = P / S;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(maskCv, lb.dx * r, lb.dy * r, lb.nw * r, lb.nh * r, 0, 0, W, H);
  }
  const sx = W / lb.nw, sy = H / lb.nh;
  ctx.lineWidth = 3; ctx.font = "bold 16px system-ui";
  for (const o of obs) {
    const x = (o.x1 - lb.dx) * sx, y = (o.y1 - lb.dy) * sy, w = (o.x2 - o.x1) * sx, h = (o.y2 - o.y1) * sy;
    ctx.strokeStyle = o.inCorridor && o.near ? "#ff2d2d" : "#3fa9ff";
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(`${o.name} ${o.score.toFixed(2)}`, x + 4, Math.max(16, y - 4));
  }
  const ort_ = a => a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0;
  olcum.textContent =
    `${backend} · ${S}px · yüzey ${ort_(times.yuzey).toFixed(0)} ms · engel ${ort_(times.engel).toFixed(0)} ms · ` +
    `kare ${ort_(times.toplam).toFixed(0)} ms (${(1000 / Math.max(1, ort_(times.toplam))).toFixed(1)} FPS)`;
}

async function loop() {
  while (running) {
    try { await step(); } catch (e) { console.error(e); durum.textContent = "Hata: " + e.message; }
    await new Promise(r => requestAnimationFrame(r));
  }
}

// ---------- düğmeler ----------
async function begin(kaynak) {
  $("baslat").disabled = $("dosya").disabled = true;
  pickVoice();
  say("Engelsiz Yol Göstericisi başlatılıyor", 1, true);      // iOS: ses ilk dokunuşta açılmalı
  try {
    durum.textContent = "Modeller yükleniyor…";
    if (!yuzey) await loadModels();
    durum.textContent = "Kamera açılıyor…";
    if (kaynak) await startFile(kaynak); else await startCamera();
    try { await navigator.wakeLock?.request("screen"); } catch (_) { /* yoksa sorun değil */ }
    alternate = $("sirali").checked;
    durum.textContent = `Çalışıyor (${backend})`;
    document.body.classList.add("calisiyor");
    running = true; basla = performance.now();
    loop();
  } catch (e) {
    durum.textContent = "Başlatılamadı: " + e.message;
    $("baslat").disabled = $("dosya").disabled = false;
  }
}
$("baslat").onclick = () => begin(null);
$("dosya").onchange = e => e.target.files[0] && begin(e.target.files[0]);
$("ses").onchange = e => { speech.on = e.target.checked; if (!speech.on) speechSynthesis.cancel(); };
$("sirali").onchange = e => { alternate = e.target.checked; };
$("durdur").onclick = () => {
  running = false; speechSynthesis.cancel();
  video.srcObject?.getTracks().forEach(t => t.stop());
  document.body.classList.remove("calisiyor");
  $("baslat").disabled = $("dosya").disabled = false;
  durum.textContent = "Durduruldu";
};
function ozet() {
  const u = kayit.filter(r => r.tur === "uyari"), ses = u.map(r => r.ses_ms).filter(x => x !== "").sort((a, b) => a - b);
  const kare = kayit.filter(r => r.tur === "kare"), sn = (performance.now() - basla) / 1000;
  const q = p => ses.length ? ses[Math.min(ses.length - 1, Math.floor(ses.length * p))].toFixed(0) : "-";
  return `süre ${sn.toFixed(0)} sn, ${kare.length} kare (${(kare.length / Math.max(1, sn)).toFixed(2)} FPS), ` +
    `${u.length} uyarı, ses gecikmesi ortanca ${q(0.5)} ms, %95 ${q(0.95)} ms, ` +
    `<=500 ms: ${ses.length ? Math.round(100 * ses.filter(x => x <= 500).length / ses.length) : "-"}%`;
}
$("csv").onclick = () => {
  const kol = ["zaman", "tur", "mesaj", "oncelik", "karar_ms", "ses_ms", "yuzey_ms", "engel_ms", "kare_ms", "engel_sayisi"];
  const k = v => { const s = v == null ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const satirlar = [`# ${backend} ${S}px | ${navigator.userAgent}`, `# ${ozet()}`, kol.join(",")]
    .concat(kayit.map(r => kol.map(c => k(r[c])).join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\ufeff" + satirlar.join("\n")], { type: "text/csv;charset=utf-8" }));
  a.download = `saha_olcum_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.csv`;
  document.body.appendChild(a); a.click(); a.remove();
  durum.textContent = "Ölçüm indirildi: " + ozet();
};
$("kopyala").onclick = () => {
  const m = a => a.length ? (a.reduce((s, v) => s + v, 0) / a.length).toFixed(1) : "-";
  const t = `cihaz: ${navigator.userAgent}\narka uç: ${backend}, giriş: ${S}px, sıralı: ${alternate}\n` +
    `yüzey ${m(times.yuzey)} ms, engel ${m(times.engel)} ms, kare ${m(times.toplam)} ms (son ${times.toplam.length} kare)`;
  navigator.clipboard?.writeText(t);
  durum.textContent = "Ölçüm panoya kopyalandı";
};
