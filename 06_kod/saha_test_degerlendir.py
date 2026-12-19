"""
ELLE ETİKETLENMİŞ saha test kümesinde (Roboflow 'saha_test' projesi, YOLO formatı) yüzey modelini
ve klasik HSV hattını aynı ölçütle (piksel IoU) karşılaştırır; sonucu koşul bazında verir:
    gunduz  (güzergâh 1-3, 16 görüntü)
    gece    (güzergâh 5, 37 görüntü)
    kar     (8 Aralık karlı/buzlu fotoğraflar, 4 görüntü)

Yüzey modeli (birlesik_y11n) YALNIZCA açık veriyle eğitildi; bu görüntülerin hiçbiri eğitimde yok.
Yani bu, modelin hiç görmediği gerçek Samsun kaldırımlarındaki başarımıdır.

Girdi: Roboflow'dan indirilen zip (İndirilenler'deki en yeni 'saha_test*.zip') ya da açılmış klasör.
Çıktı: 08_sonuclar/saha_test/  ->  saha_test_iou.csv, ozet.txt, sekil_saha_test.jpg

Kullanım:  python 06_kod/saha_test_degerlendir.py            (zip'i kendisi bulur)
           python 06_kod/saha_test_degerlendir.py --girdi <zip ya da klasör>
"""
import argparse
import csv
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onisleme as o  # noqa: E402
from karsilastir import iou, yolo_maskesi  # noqa: E402
from onisleme_degerlendir import etiket_maskesi  # noqa: E402

SARI = (0, 215, 255)
YESIL = (0, 200, 0)


def kosul(ad):
    if ad.lower().startswith("kar"):
        return "kar"
    m = re.search(r"20\d{6}_(\d{2})\d{4}", ad)
    return "gece" if m and (int(m.group(1)) >= 18 or int(m.group(1)) < 7) else "gunduz"


def girdi_bul(verilen):
    if verilen:
        p = Path(verilen)
    else:
        adaylar = sorted((Path.home() / "Downloads").glob("saha_test*.zip"), key=lambda x: x.stat().st_mtime)
        if not adaylar:
            raise SystemExit("İndirilenler'de saha_test*.zip bulunamadı. Roboflow'dan YOLOv11 formatında indirin.")
        p = adaylar[-1]
    if p.suffix.lower() == ".zip":
        hedef = Path("04_etiketli/saha_test_export")
        if hedef.exists():
            import shutil
            shutil.rmtree(hedef)
        with zipfile.ZipFile(p) as z:
            z.extractall(hedef)
        print(f"Açıldı: {p.name} -> {hedef}")
        return hedef
    return p


def bindir(img, maske, renk, alfa=0.45):
    katman = np.zeros_like(img)
    katman[:] = renk
    out = np.where(maske[..., None] > 0, cv2.addWeighted(img, 1 - alfa, katman, alfa, 0), img)
    kont, _ = cv2.findContours((maske > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, kont, -1, renk, max(2, img.shape[1] // 300))
    return out


def karo(img, baslik, gen=360, yuk=480):
    k = cv2.resize(img, (gen, yuk), interpolation=cv2.INTER_AREA)
    cv2.rectangle(k, (0, 0), (gen, 34), (0, 0, 0), -1)
    cv2.putText(k, baslik, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", default=None)
    ap.add_argument("--model", default="runs/segment/07_modeller/birlesik_y11n/weights/best.pt")
    ap.add_argument("--cikti", default="08_sonuclar/saha_test")
    a = ap.parse_args()

    kok = girdi_bul(a.girdi)
    resimler = sorted(p for p in kok.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                      and p.parent.name == "images")
    if not resimler:
        raise SystemExit(f"{kok} içinde images/ klasörü bulunamadı")
    model = YOLO(a.model)
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    satirlar, ornek = [], {}
    for f in resimler:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        lbl = f.parent.parent / "labels" / (f.stem + ".txt")
        gercek = etiket_maskesi(str(lbl), h, w) if lbl.exists() else np.zeros((h, w), np.uint8)
        # Klasik hat 640 piksel genişlikte ayarlandı (çekirdek boyutları sabit piksel) -> aynı ölçekte çalıştır
        olc = 640 / w
        kucuk = cv2.resize(img, (640, int(h * olc)), interpolation=cv2.INTER_AREA) if w > 640 else img
        _, klasik, _ = o.isle(kucuk, o.VARSAYILAN_ALT, o.VARSAYILAN_UST)
        klasik = cv2.resize(klasik, (w, h), interpolation=cv2.INTER_NEAREST)
        t = time.perf_counter()
        r = model.predict(img, imgsz=640, verbose=False)[0]
        ms = (time.perf_counter() - t) * 1000
        yolo = yolo_maskesi(r, h, w)
        ki, yi = iou(klasik, gercek), iou(yolo, gercek)
        k = kosul(f.name)
        bos = int((gercek > 0).sum() == 0)
        satirlar.append({"dosya": f.name, "kosul": k, "etiket_bos": bos,
                         "klasik_iou": "" if ki is None else round(float(ki), 4),
                         "yolo_iou": "" if yi is None else round(float(yi), 4), "yolo_ms": round(ms, 1)})
        if not bos and yi is not None:
            ornek.setdefault(k, []).append((yi, f, img, gercek, klasik, yolo))

    with open(cikti / "saha_test_iou.csv", "w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(satirlar[0]))
        wr.writeheader()
        wr.writerows(satirlar)

    rap = ["SAHA TEST KÜMESİ (elle etiketli, eğitimde hiç kullanılmadı) - piksel IoU",
           f"Model: {a.model}", "",
           f"{'Koşul':8s}{'n':>4s}{'YOLO ort.':>11s}{'YOLO medyan':>13s}{'Klasik ort.':>13s}{'YOLO>Klasik':>13s}{'YOLO IoU<0.5':>14s}"]
    for k in ("gunduz", "gece", "kar", "TOPLAM"):
        s = [r for r in satirlar if (k == "TOPLAM" or r["kosul"] == k) and r["yolo_iou"] != "" and r["klasik_iou"] != ""
             and not r["etiket_bos"]]
        if not s:
            continue
        y = np.array([r["yolo_iou"] for r in s], float)
        c = np.array([r["klasik_iou"] for r in s], float)
        rap.append(f"{k:8s}{len(s):4d}{y.mean():11.3f}{np.median(y):13.3f}{c.mean():13.3f}"
                   f"{(y > c).mean():13.1%}{(y < 0.5).mean():14.1%}")
    bos = [r for r in satirlar if r["etiket_bos"]]
    if bos:
        rap.append(f"\nYüzeysiz (boş) etiketli görüntü: {len(bos)} (IoU hesabına girmez)")
    (cikti / "ozet.txt").write_text("\n".join(rap), encoding="utf-8")
    print("\n".join(rap))

    # Şekil: her koşuldan medyana en yakın örnek -> [etiket | klasik | YOLO]
    satir_karolar = []
    for k, ad in (("gunduz", "Gunduz"), ("gece", "Gece"), ("kar", "Kar")):
        if k not in ornek:
            continue
        lst = sorted(ornek[k], key=lambda x: x[0])
        yi, f, img, g, kl, yo = lst[len(lst) // 2]
        ki = iou(kl, g) or 0.0
        satir_karolar.append(np.hstack([
            karo(bindir(img, g, YESIL), f"{ad} - elle etiket"),
            karo(bindir(img, kl, SARI), f"Klasik HSV  IoU={ki:.2f}"),
            karo(bindir(img, yo, SARI), f"YOLO  IoU={yi:.2f}"),
        ]))
    if satir_karolar:
        cv2.imwrite(str(cikti / "sekil_saha_test.jpg"), np.vstack(satir_karolar), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\n-> {cikti}")


if __name__ == "__main__":
    main()
