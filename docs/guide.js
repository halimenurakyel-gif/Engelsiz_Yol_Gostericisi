// Karar mantığı: yüzey maskesi + engel kutularından kullanıcıya verilecek TEK uyarıyı seçer.
// Tüm koordinatlar letterbox (S x S) uzayındadır; lb = letterboxParams(...)

const AD = { arac: "araç", insan: "insan", engel: "engel", zemin_hasari: "zeminde bozukluk" };

export function analyzeSurface(mask, P, lb) {
  const r = P / lb.S;
  const x0 = Math.round(lb.dx * r), y0 = Math.round(lb.dy * r);
  const w = Math.round(lb.nw * r), h = Math.round(lb.nh * r);
  const bandTop = y0 + Math.round(0.6 * h);
  let total = 0, band = 0, sumx = 0, topRow = Infinity, sumxAll = 0;
  for (let y = y0; y < y0 + h; y++) {
    for (let x = x0; x < x0 + w; x++) {
      if (!mask[y * P + x]) continue;
      total++; sumxAll += x;
      if (y < topRow) topRow = y;
      if (y >= bandTop) { band++; sumx += x; }
    }
  }
  const bandArea = w * (y0 + h - bandTop);
  return {
    coverage: total / (w * h),
    bandCoverage: bandArea ? band / bandArea : 0,
    offset: band ? (sumx / band - (x0 + w / 2)) / (w / 2) : (total ? (sumxAll / total - (x0 + w / 2)) / (w / 2) : 0),
    top: total ? (topRow - y0) / h : 1,             // 0 = görüntünün tepesi, 1 = alt
  };
}

export function analyzeObstacles(dets, names, lb) {
  const out = [];
  for (const d of dets) {
    const xc = ((d.x1 + d.x2) / 2 - lb.dx) / lb.nw;
    const yb = (d.y2 - lb.dy) / lb.nh;
    const bh = (d.y2 - d.y1) / lb.nh;
    const left = (d.x1 - lb.dx) / lb.nw, right = (d.x2 - lb.dx) / lb.nw;
    const inCorridor = (left < 0.7 && right > 0.3) || Math.abs(xc - 0.5) < 0.2;
    const near = yb > 0.6 && bh > 0.12;
    out.push({ ...d, name: names[d.cls], xc, yb, inCorridor, near, veryNear: yb > 0.85 });
  }
  return out;
}

// Engel kutusunun alt kenarı çevresinde sarı yüzey maskesi var mı? (engel yüzeyin üzerinde mi)
export function onSurface(o, mask, P, S) {
  if (!mask) return false;
  const r = P / S, h = o.y2 - o.y1;
  const xs = Math.max(0, Math.floor(o.x1 * r)), xe = Math.min(P, Math.ceil(o.x2 * r));
  const ys = Math.max(0, Math.floor((o.y2 - 0.1 * h) * r)), ye = Math.min(P, Math.ceil((o.y2 + 0.06 * S) * r));
  let n = 0, t = 0;
  for (let y = ys; y < ye; y++) for (let x = xs; x < xe; x++) { t++; if (mask[y * P + x]) n++; }
  return t > 0 && n / t > 0.1;
}

// state: { lostFrames }  -> { key, text, priority } ya da null
export function decide(surf, obs, state) {
  // 1) Sarı yüzeyin üzerinde duran engel: projenin asıl hedefi (engellenmiş yüzey)
  const blocked = obs.filter(o => o.onSurface && o.name !== "zemin_hasari" && o.yb > 0.45).sort((a, b) => b.yb - a.yb)[0];
  if (blocked) {
    const ad = AD[blocked.name] || blocked.name;
    return { key: "yuzeyde_" + blocked.name, text: `Dikkat, sarı yüzeyin üzerinde ${ad}`, priority: 4 };
  }
  const front = obs.filter(o => o.inCorridor && o.near).sort((a, b) => b.yb - a.yb)[0];
  if (front) {
    const ad = AD[front.name] || front.name;
    const yon = front.xc < 0.4 ? " solda" : front.xc > 0.6 ? " sağda" : "";
    if (front.name === "zemin_hasari")
      return { key: "zemin", text: `Dikkat, önünüzde ${ad}`, priority: 2 };
    return { key: "engel_" + front.name, text: `Dikkat, ${front.veryNear ? "çok yakında" : "önünüzde"}${yon} ${ad}`, priority: 3 };
  }
  // "Görünmüyor" uyarısı ancak yüzey en az 1 saniye boyunca hiç görülmezse verilir (kare sayısından bağımsız)
  if (surf.coverage < 0.004) {
    if (!state.lostSince) state.lostSince = state.now || 0;
    return (state.now || 0) - state.lostSince >= 1000 ? { key: "yok", text: "Sarı yüzey görünmüyor", priority: 1 } : null;
  }
  state.lostSince = 0;
  if (surf.bandCoverage < 0.01)
    return { key: "ileride", text: `Sarı yüzey ileride${surf.offset < -0.3 ? ", solda" : surf.offset > 0.3 ? ", sağda" : ""}`, priority: 1 };
  if (surf.top > 0.55)
    return { key: "bitiyor", text: "Sarı yüzey bitiyor", priority: 1 };
  if (surf.offset < -0.3) return { key: "sol", text: "Yüzey solunuzda, biraz sola", priority: 1 };
  if (surf.offset > 0.3) return { key: "sag", text: "Yüzey sağınızda, biraz sağa", priority: 1 };
  return { key: "ortada", text: "", priority: 0 };     // yolda: sessiz kal
}
