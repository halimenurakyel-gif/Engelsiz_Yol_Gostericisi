"""
Engelsiz Yol Göstericisi - Ön işleme hattı (klasik görüntü işleme)

Adımlar:
  1. Gaussian bulanıklaştırma   -> gürültü azaltma
  2. CLAHE (LAB uzayında L kanalı) -> ışık/gölge farklarını dengeleme
  3. HSV eşikleme               -> sarı renkli bölgeleri ayırma
  4. Morfolojik kapama + açma   -> kabartma boşluklarını doldurma, gürültü silme
  5. Kontur analizi             -> küçük parçaları eleme, sarı yüzeyin parça
                                   sayısı ve kapladığı alanı ölçme (süreklilik ipucu)

Her görüntü için adımları yan yana gösteren bir panel kaydeder (rapor/sunum için).

Kullanım (proje ana dizinindeyken):
    python 06_kod/onisleme.py --girdi ornek.jpg
    python 06_kod/onisleme.py --girdi 03_kareler/G1_gunes_kirik_01
    python 06_kod/onisleme.py --girdi 03_kareler --max 20

Gerekli paket:  pip install opencv-python numpy
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

RESIM_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}

# Sarı için HSV aralığı (OpenCV'de H: 0-179). Kendi verinize göre ayarlayın.
VARSAYILAN_ALT = (12, 50, 100)   # solmuş sarıyı da yakalamak için S düşük tutuldu
VARSAYILAN_UST = (40, 255, 255)


def gaussian(img, k=5):
    return cv2.GaussianBlur(img, (k, k), 0)


def clahe_uygula(img, clip=2.0, grid=8):
    """Sadece parlaklık (L) kanalına CLAHE uygular, renkleri bozmaz."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def hsv_maske(img, alt, ust):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(alt), np.array(ust))


def morfoloji(maske, k_kapa=9, k_ac=5):
    """Önce kapama (kabartmalar arasındaki boşlukları doldurur), sonra açma (küçük gürültüyü siler)."""
    kapa = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_kapa, k_kapa))
    ac = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ac, k_ac))
    kapali = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, kapa, iterations=2)
    return cv2.morphologyEx(kapali, cv2.MORPH_OPEN, ac, iterations=1)


def kontur_filtre(maske, min_oran=0.002):
    """Görüntü alanının min_oran'ından küçük parçaları atar."""
    h, w = maske.shape
    min_alan = min_oran * h * w
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    buyukler = [c for c in konturlar if cv2.contourArea(c) >= min_alan]
    temiz = np.zeros_like(maske)
    cv2.drawContours(temiz, buyukler, -1, 255, thickness=cv2.FILLED)
    return temiz, buyukler


def isle(img, alt, ust):
    adimlar = {"1. Orijinal": img}
    g = gaussian(img)
    adimlar["2. Gaussian"] = g
    c = clahe_uygula(g)
    adimlar["3. CLAHE"] = c
    m = hsv_maske(c, alt, ust)
    adimlar["4. HSV maske"] = m
    mo = morfoloji(m)
    adimlar["5. Morfoloji"] = mo
    son, konturlar = kontur_filtre(mo)

    kaplama = img.copy()
    kaplama[son > 0] = (0.5 * kaplama[son > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.drawContours(kaplama, konturlar, -1, (0, 0, 255), 2)
    adimlar["6. Sonuc"] = kaplama

    olcum = {
        "parca_sayisi": len(konturlar),
        "sari_alan_orani": round(float((son > 0).mean()), 4),
    }
    return adimlar, son, olcum


def panel_olustur(adimlar, genislik=360):
    kutular = []
    for ad, im in adimlar.items():
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        h, w = im.shape[:2]
        im = cv2.resize(im, (genislik, int(h * genislik / w)))
        cv2.rectangle(im, (0, 0), (genislik, 28), (0, 0, 0), -1)
        cv2.putText(im, ad, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        kutular.append(im)
    ust = np.hstack(kutular[:3])
    alt = np.hstack(kutular[3:6])
    return np.vstack([ust, alt])


def resimleri_bul(girdi, en_fazla):
    p = Path(girdi)
    if p.is_file():
        return [p]
    liste = sorted(x for x in p.rglob("*") if x.suffix.lower() in RESIM_UZANTILARI)
    if en_fazla and len(liste) > en_fazla:
        adim = len(liste) / en_fazla
        liste = [liste[int(i * adim)] for i in range(en_fazla)]
    return liste


def main():
    ap = argparse.ArgumentParser(description="Sarı hissedilebilir yüzey ön işleme hattı")
    ap.add_argument("--girdi", required=True, help="Resim dosyası veya klasör")
    ap.add_argument("--cikti", default="ciktilar/onisleme", help="Çıktı klasörü")
    ap.add_argument("--max", type=int, default=0, help="Klasörden en fazla kaç resim (0 = hepsi)")
    ap.add_argument("--alt", type=int, nargs=3, default=VARSAYILAN_ALT, metavar=("H", "S", "V"))
    ap.add_argument("--ust", type=int, nargs=3, default=VARSAYILAN_UST, metavar=("H", "S", "V"))
    a = ap.parse_args()

    resimler = resimleri_bul(a.girdi, a.max)
    if not resimler:
        print(f"'{a.girdi}' içinde resim bulunamadı.")
        return

    cikti = Path(a.cikti)
    (cikti / "paneller").mkdir(parents=True, exist_ok=True)
    (cikti / "maskeler").mkdir(parents=True, exist_ok=True)

    satirlar = []
    for r in resimler:
        img = cv2.imread(str(r))
        if img is None:
            print(f"  ! Okunamadı: {r}")
            continue
        adimlar, maske, olcum = isle(img, tuple(a.alt), tuple(a.ust))
        cv2.imwrite(str(cikti / "paneller" / f"{r.stem}_panel.jpg"), panel_olustur(adimlar))
        cv2.imwrite(str(cikti / "maskeler" / f"{r.stem}_maske.png"), maske)
        satirlar.append([r.name, olcum["parca_sayisi"], olcum["sari_alan_orani"]])
        print(f"  {r.name}: {olcum['parca_sayisi']} parça, sarı alan oranı {olcum['sari_alan_orani']:.2%}")

    with open(cikti / "olcumler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["resim", "parca_sayisi", "sari_alan_orani"])
        w.writerows(satirlar)
    print(f"\n{len(satirlar)} resim işlendi -> {cikti}/ (paneller, maskeler, olcumler.csv)")


if __name__ == "__main__":
    main()
