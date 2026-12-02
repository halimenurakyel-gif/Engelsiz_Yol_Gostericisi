"""
Ön işleme hattının (onisleme.py) başarısını etiketli veriyle ölçer.

Her görüntü için klasik hattın ürettiği sarı yüzey maskesi ile veri setindeki
gerçek çokgen etiketlerinden oluşturulan maske karşılaştırılır ve IoU
(Intersection over Union = kesişim / birleşim) hesaplanır.

Kullanım (proje ana dizinindeyken):
    python 06_kod/onisleme_degerlendir.py --veri 00_hazir_veri/tactile --bolum test
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onisleme as o  # noqa: E402


def etiket_maskesi(etiket_yolu, h, w):
    """YOLO segmentasyon etiketini (normalize çokgen) ikili maskeye çevirir."""
    m = np.zeros((h, w), np.uint8)
    if not os.path.exists(etiket_yolu):
        return m
    for satir in open(etiket_yolu, encoding="utf-8"):
        v = list(map(float, satir.split()[1:]))
        if len(v) < 6:
            continue
        p = (np.array(v).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(m, [p], 255)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, help="YOLO formatındaki veri seti klasörü")
    ap.add_argument("--bolum", default="test", choices=["train", "valid", "test"])
    a = ap.parse_args()

    ious = []
    for f in sorted(glob.glob(os.path.join(a.veri, a.bolum, "images", "*.jpg"))):
        img = cv2.imread(f)
        h, w = img.shape[:2]
        etiket = f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
        gercek = etiket_maskesi(etiket, h, w)
        _, tahmin, _ = o.isle(img, o.VARSAYILAN_ALT, o.VARSAYILAN_UST)
        kesisim = ((tahmin > 0) & (gercek > 0)).sum()
        birlesim = ((tahmin > 0) | (gercek > 0)).sum()
        if birlesim:
            ious.append(kesisim / birlesim)

    if not ious:
        print("Görüntü bulunamadı.")
        return
    print(f"{a.bolum}: {len(ious)} görüntü | ortalama IoU = {np.mean(ious):.3f} | medyan IoU = {np.median(ious):.3f}")


if __name__ == "__main__":
    main()
