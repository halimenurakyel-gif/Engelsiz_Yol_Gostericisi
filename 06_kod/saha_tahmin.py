"""
Saha görüntülerinde UÇTAN UCA sistem denemesi: aynı karede
  - yüzey modeli (YOLO11n-seg, sarı hissedilebilir yüzey maskesi)
  - engel modeli (YOLO11n, araç / insan / engel / zemin hasarı kutuları)
birlikte çalıştırılır.

Çıktılar (08_sonuclar/saha_tahmin/):
  goruntuler/<ad>.jpg   : maske + kutular çizilmiş her görüntü (rapora şekil için)
  saha_tahmin.csv       : görüntü başına koşul (gündüz/gece/kar), yüzey bulundu mu, yüzey alanı %, engel sayıları, süreler
  ozet.txt              : koşul bazında özet + GPU/CPU hız ölçümü + ONNX dışa aktarım boyutu/hızı
  sekil_saha.jpg        : 3 koşuldan 2'şer örnekle 3x2 şekil

Not: Bu NİTEL bir denemedir (saha etiketi yok). Sayısal saha IoU'su, elle etiketlenen
53 + 4 görüntülük test kümesiyle ayrıca ölçülecek.

Kullanım:  python 06_kod/saha_tahmin.py
"""
import argparse
import csv
import re
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

RESIM = (".jpg", ".jpeg", ".png")
RENK = {"arac": (255, 128, 0), "insan": (0, 0, 255), "engel": (255, 0, 255), "zemin_hasari": (0, 165, 255)}
SARI = (0, 215, 255)


def kosul(ad: str) -> str:
    if ad.lower().startswith("kar"):
        return "kar"
    m = re.search(r"20\d{6}_(\d{2})\d{4}", ad)
    if m and (int(m.group(1)) >= 18 or int(m.group(1)) < 7):
        return "gece"
    return "gunduz"


def ciz(img, ry, re_, isimler):
    h, w = img.shape[:2]
    maske = np.zeros((h, w), np.uint8)
    if ry.masks is not None:
        for p in ry.masks.xy:
            if len(p) >= 3:
                cv2.fillPoly(maske, [p.astype(np.int32)], 255)
    out = img.copy()
    renkli = np.zeros_like(img)
    renkli[:] = SARI
    out = np.where(maske[..., None] > 0, cv2.addWeighted(img, 0.5, renkli, 0.5, 0), out)
    kont, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, kont, -1, SARI, max(2, w // 400))
    sayac = {k: 0 for k in RENK}
    kalin = max(2, w // 300)
    for b in re_.boxes:
        ad = isimler[int(b.cls)]
        sayac[ad] = sayac.get(ad, 0) + 1
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        r = RENK.get(ad, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), r, kalin)
        etiket = f"{ad} {float(b.conf):.2f}"
        fs = max(0.5, w / 1600)
        (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), r, -1)
        cv2.putText(out, etiket, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    alan = 100.0 * float((maske > 0).mean())
    return out, alan, sayac


def kucult(img, gen=960):
    h, w = img.shape[:2]
    return cv2.resize(img, (gen, int(h * gen / w)), interpolation=cv2.INTER_AREA) if w > gen else img


def toplam_ms(r):
    s = r.speed
    return s.get("preprocess", 0) + s.get("inference", 0) + s.get("postprocess", 0)


def sekil(secim, yol, baslik):
    karolar = []
    for p, k in secim:
        im = cv2.imread(str(p))
        im = cv2.resize(im, (480, 640), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (480, 44), (0, 0, 0), -1)
        cv2.putText(im, baslik[k], (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
        karolar.append(im)
    while len(karolar) < 6:
        karolar.append(np.full((640, 480, 3), 255, np.uint8))
    satir1 = np.hstack(karolar[0:3])
    satir2 = np.hstack(karolar[3:6])
    cv2.imwrite(str(yol), np.vstack([satir1, satir2]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yuzey", default="runs/segment/07_modeller/birlesik_y11n/weights/best.pt")
    ap.add_argument("--engel", default="runs/detect/07_modeller/engel_y11n/weights/best.pt")
    ap.add_argument("--girdi", nargs="+",
                    default=[str(Path.home() / "Desktop" / "Camera" / "veri_seti"), "04_etiketli/saha_test_kar"])
    ap.add_argument("--cikti", default="08_sonuclar/saha_tahmin")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    cikti = Path(a.cikti)
    (cikti / "goruntuler").mkdir(parents=True, exist_ok=True)
    ym, em = YOLO(a.yuzey), YOLO(a.engel)
    isimler = em.names

    resimler = []
    for g in a.girdi:
        g = Path(g)
        if g.exists():
            resimler += sorted(p for p in g.iterdir() if p.suffix.lower() in RESIM)
        else:
            print(f"UYARI: klasör yok: {g}")
    print(f"{len(resimler)} görüntü işlenecek")

    satirlar = []
    for i, p in enumerate(resimler, 1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        ry = ym.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        re_ = em.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        out, alan, say = ciz(img, ry, re_, isimler)
        hedef = cikti / "goruntuler" / (p.stem + ".jpg")
        cv2.imwrite(str(hedef), kucult(out), [cv2.IMWRITE_JPEG_QUALITY, 90])
        satirlar.append({
            "dosya": p.name, "kosul": kosul(p.name),
            "yuzey_bulundu": int(alan > 0), "yuzey_alan_yuzde": round(alan, 2),
            **{f"n_{k}": say.get(k, 0) for k in RENK},
            "yuzey_ms": round(toplam_ms(ry), 1), "engel_ms": round(toplam_ms(re_), 1),
            "_yol": hedef,
        })
        if i % 20 == 0:
            print(f"  {i}/{len(resimler)}")

    alanlar = [k for k in satirlar[0] if not k.startswith("_")] if satirlar else []
    with open(cikti / "saha_tahmin.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        w.writerows(satirlar)

    rapor = ["SAHA DENEMESİ (nitel, etiketsiz)", f"Görüntü sayısı: {len(satirlar)}", ""]
    rapor.append("Koşul    | n   | yüzey bulunan % | ort. yüzey alanı % | ort. engel/görüntü")
    for k in ("gunduz", "gece", "kar"):
        s = [r for r in satirlar if r["kosul"] == k]
        if not s:
            continue
        bul = 100 * sum(r["yuzey_bulundu"] for r in s) / len(s)
        ort_alan = statistics.mean(r["yuzey_alan_yuzde"] for r in s)
        ort_eng = statistics.mean(sum(r[f"n_{c}"] for c in RENK) for r in s)
        rapor.append(f"{k:8s} | {len(s):3d} | {bul:15.1f} | {ort_alan:18.2f} | {ort_eng:.2f}")
    toplam_sayi = {c: sum(r[f"n_{c}"] for r in satirlar) for c in RENK}
    rapor.append(f"Toplam tespit: {toplam_sayi}")
    rapor.append("")

    # --- hız ölçümü (GPU = ilk geçişteki süreler, CPU = 20 görüntüde ayrıca) ---
    if satirlar:
        gy = statistics.mean(r["yuzey_ms"] for r in satirlar[3:] or satirlar)
        ge = statistics.mean(r["engel_ms"] for r in satirlar[3:] or satirlar)
        rapor.append(f"GPU (RTX 4050) süre/görüntü: yüzey {gy:.1f} ms, engel {ge:.1f} ms, iki model {gy + ge:.1f} ms")
    ornek = [cv2.imread(str(p)) for p in resimler[:23]]
    ornek = [x for x in ornek if x is not None]
    cy, ce = [], []
    for j, img in enumerate(ornek):
        ry = ym.predict(img, imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)[0]
        re_ = em.predict(img, imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)[0]
        if j >= 3:                       # ilk 3 ısınma
            cy.append(toplam_ms(ry))
            ce.append(toplam_ms(re_))
    if cy:
        rapor.append(f"CPU süre/görüntü: yüzey {statistics.mean(cy):.1f} ms, engel {statistics.mean(ce):.1f} ms, "
                     f"iki model {statistics.mean(cy) + statistics.mean(ce):.1f} ms "
                     f"(≈ {1000 / (statistics.mean(cy) + statistics.mean(ce)):.1f} FPS)")

    # --- ONNX dışa aktarım (telefona taşımanın ilk adımı) ---
    for ad, yol in (("yuzey", a.yuzey), ("engel", a.engel)):
        try:
            onnx = Path(YOLO(yol).export(format="onnx", imgsz=a.imgsz, simplify=True, verbose=False))
            mb = onnx.stat().st_size / 1e6
            m = YOLO(str(onnx), task="segment" if ad == "yuzey" else "detect")
            sure = []
            for j, img in enumerate(ornek[:13]):
                r = m.predict(img, imgsz=a.imgsz, device="cpu", verbose=False)[0]
                if j >= 3:
                    sure.append(toplam_ms(r))
            rapor.append(f"ONNX {ad}: {mb:.1f} MB, CPU {statistics.mean(sure):.1f} ms/görüntü  ({onnx})")
        except Exception as e:                       # noqa: BLE001
            rapor.append(f"ONNX {ad}: dışa aktarılamadı ({type(e).__name__}: {e})")

    # --- şekil: her koşuldan 2 örnek (yüzey bulunan, en çok engel içeren) ---
    secim = []
    for k in ("gunduz", "gece", "kar"):
        s = [r for r in satirlar if r["kosul"] == k]
        s.sort(key=lambda r: (r["yuzey_bulundu"], sum(r[f"n_{c}"] for c in RENK)), reverse=True)
        secim += [(r["_yol"], k) for r in s[:2]]
    sekil(secim, cikti / "sekil_saha.jpg", {"gunduz": "Gunduz", "gece": "Gece", "kar": "Kar / buz"})
    rapor.append("")
    rapor.append("Şekil: " + ", ".join(Path(p).name for p, _ in secim))

    (cikti / "ozet.txt").write_text("\n".join(rapor), encoding="utf-8")
    print("\n".join(rapor))
    print(f"\n-> {cikti}")


if __name__ == "__main__":
    main()
