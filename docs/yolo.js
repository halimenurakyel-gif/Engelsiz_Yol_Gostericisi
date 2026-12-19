// YOLO11 (Ultralytics ONNX) ön/son işleme — tarayıcıda ve Node'da (test) çalışır.
// Model çıktıları (imgsz = S):
//   tespit : output0 [1, 4+nc, N]
//   bölütleme: output0 [1, 4+nc+32, N], output1 [1, 32, S/4, S/4]

export function letterboxParams(vw, vh, S) {
  const scale = Math.min(S / vw, S / vh);
  const nw = Math.round(vw * scale), nh = Math.round(vh * scale);
  return { scale, nw, nh, dx: Math.floor((S - nw) / 2), dy: Math.floor((S - nh) / 2), S };
}

// RGBA (S*S*4) -> Float32 CHW [0,1]
export function toTensorData(rgba, S) {
  const n = S * S, out = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = rgba[j] / 255;
    out[i + n] = rgba[j + 1] / 255;
    out[i + 2 * n] = rgba[j + 2] / 255;
  }
  return out;
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return u > 0 ? inter / u : 0;
}

export function nms(dets, thr = 0.5, maxDet = 30) {
  dets.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of dets) {
    if (keep.length >= maxDet) break;
    if (keep.every(k => k.cls !== d.cls || iou(k, d) < thr)) keep.push(d);
  }
  return keep;
}

// data: Float32Array [C*N] (channel-first), C = 4 + nc (+ nm)
export function decode(data, N, nc, conf, nm = 0) {
  const dets = [];
  for (let i = 0; i < N; i++) {
    let best = -1, bs = conf;
    for (let c = 0; c < nc; c++) {
      const s = data[(4 + c) * N + i];
      if (s > bs) { bs = s; best = c; }
    }
    if (best < 0) continue;
    const cx = data[i], cy = data[N + i], w = data[2 * N + i], h = data[3 * N + i];
    const d = { x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, score: bs, cls: best };
    if (nm) {
      const coef = new Float32Array(nm);
      for (let k = 0; k < nm; k++) coef[k] = data[(4 + nc + k) * N + i];
      d.coef = coef;
    }
    dets.push(d);
  }
  return dets;
}

// protos: Float32Array [nm * P * P]; döner: Uint8Array P*P (0/1) birleşik maske
export function masksUnion(dets, protos, nm, P, S) {
  const out = new Uint8Array(P * P);
  const r = P / S;
  for (const d of dets) {
    const x1 = Math.max(0, Math.floor(d.x1 * r)), y1 = Math.max(0, Math.floor(d.y1 * r));
    const x2 = Math.min(P, Math.ceil(d.x2 * r)), y2 = Math.min(P, Math.ceil(d.y2 * r));
    for (let y = y1; y < y2; y++) {
      for (let x = x1; x < x2; x++) {
        const p = y * P + x;
        let v = 0;
        for (let k = 0; k < nm; k++) v += d.coef[k] * protos[k * P * P + p];
        if (v > 0) out[p] = 1;          // sigmoid(v) > 0.5  <=>  v > 0
      }
    }
  }
  return out;
}
