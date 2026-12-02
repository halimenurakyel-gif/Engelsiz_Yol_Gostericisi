"""
Klasik ön işleme hattı (onisleme.py) ile YOLO segmentasyon modelini
AYNI test görüntülerinde, AYNI ölçütle (piksel IoU) karşılaştırır.

Kullanım (Anaconda Prompt, "conda activate yolo", proje ana dizini):
    python 06_kod/karsilastir.py --ad tactile_y11n --veri 00_hazir_veri/tactile

Çıktı: 08_sonuclar/<ad>/karsilastirma.csv (görüntü başına) ve ekrana özet
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onisleme as o  # noqa: E402
from degerlendir import agirlik_bul  # noqa: E402
from onisleme_degerlendir import etiket_maskesi  # noqa: E402


def iou(a, b):
    birlesim = ((a > 0) | (b > 0)).sum()
    return ((a > 0) & (b > 0)).sum() / birlesim if birlesim else None


def yolo_maskesi(sonuc, h, w):
    m = np.zeros((h, w), np.uint8)
    if sonuc.masks is not None:
        for p in sonuc.masks.xy:
            if len(p) >= 3:
                cv2.fillPoly(m, [p.astype(np.int32)], 255)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--ad", required=True)
    ap.add_argument("--bolum", default="test")
    a = ap.parse_args()

    model = YOLO(str(agirlik_bul(a.ad)))
    resimler = sorted((Path(a.veri) / a.bolum / "images").glob("*.jpg"))
    satirlar, k_iou, y_iou, k_ms, y_ms = [], [], [], [], []

    for f in resimler:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        gercek = etiket_maskesi(str(f.parent.parent / "labels" / (f.stem + ".txt")), h, w)

        t = time.perf_counter()
        _, klasik, _ = o.isle(img, o.VARSAYILAN_ALT, o.VARSAYILAN_UST)
        k_ms.append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        r = model.predict(img, imgsz=640, device=0, verbose=False)[0]
        y_ms.append((time.perf_counter() - t) * 1000)
        yolo = yolo_maskesi(r, h, w)

        ki, yi = iou(klasik, gercek), iou(yolo, gercek)
        if ki is not None and yi is not None:
            k_iou.append(ki)
            y_iou.append(yi)
            satirlar.append([f.name, round(ki, 4), round(yi, 4)])

    cikti = Path("08_sonuclar") / a.ad
    cikti.mkdir(parents=True, exist_ok=True)
    with open(cikti / "karsilastirma.csv", "w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["goruntu", "klasik_iou", "yolo_iou"])
        wr.writerows(satirlar)

    k, y = np.array(k_iou), np.array(y_iou)
    print(f"\n===== KARŞILAŞTIRMA ({a.bolum}, {len(k)} görüntü, piksel IoU) =====")
    print(f"{'Yöntem':28s}{'Ort. IoU':>10s}{'Medyan':>10s}{'IoU<0.5 oranı':>16s}{'ms/görüntü':>12s}")
    print(f"{'Klasik (HSV+morfoloji)':28s}{k.mean():10.3f}{np.median(k):10.3f}{(k < 0.5).mean():16.1%}{np.median(k_ms):12.1f}")
    print(f"{'YOLO segmentasyon':28s}{y.mean():10.3f}{np.median(y):10.3f}{(y < 0.5).mean():16.1%}{np.median(y_ms):12.1f}")
    print(f"YOLO'nun daha iyi olduğu görüntü oranı: {(y > k).mean():.1%}")
    print(f"\nAyrıntı: {cikti / 'karsilastirma.csv'}")


if __name__ == "__main__":
    main()
