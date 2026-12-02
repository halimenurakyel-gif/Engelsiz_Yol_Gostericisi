"""
Engelsiz Yol Göstericisi - Videodan kare çıkarma scripti

02_ham_video klasöründeki videolardan belirli aralıklarla kare alır,
bulanık ve birbirine çok benzeyen kareleri atar, sonucu 03_kareler
klasörüne her video için ayrı alt klasörde kaydeder.

Kullanım (proje klasörünün içindeyken):
    python kareleri_cikar.py
    python kareleri_cikar.py --aralik 0.5 --bulaniklik 80

Gerekli paket:  pip install opencv-python numpy
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

VIDEO_UZANTILARI = {".mp4", ".mov", ".avi", ".mkv", ".3gp"}


def bulaniklik_skoru(gri):
    """Laplacian varyansı: düşükse kare bulanıktır."""
    return cv2.Laplacian(gri, cv2.CV_64F).var()


def benzerlik_farki(gri1, gri2):
    """İki küçültülmüş kare arasındaki ortalama piksel farkı (0-255)."""
    a = cv2.resize(gri1, (64, 64))
    b = cv2.resize(gri2, (64, 64))
    return float(np.mean(cv2.absdiff(a, b)))


def video_isle(video_yolu, cikti_kok, aralik_sn, bulaniklik_esik, fark_esik, max_kenar):
    cap = cv2.VideoCapture(str(video_yolu))
    if not cap.isOpened():
        print(f"  ! Açılamadı: {video_yolu.name}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    adim = max(1, int(round(fps * aralik_sn)))
    hedef = cikti_kok / video_yolu.stem
    hedef.mkdir(parents=True, exist_ok=True)

    kayitlar = []
    onceki_gri = None
    sayac = kaydedilen = bulanik = tekrar = 0

    while True:
        ok, kare = cap.read()
        if not ok:
            break
        if sayac % adim != 0:
            sayac += 1
            continue

        # Çok büyük kareleri küçült (etiketleme ve eğitim için yeterli)
        h, w = kare.shape[:2]
        olcek = max_kenar / max(h, w)
        if olcek < 1:
            kare = cv2.resize(kare, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA)

        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        skor = bulaniklik_skoru(gri)

        if skor < bulaniklik_esik:
            bulanik += 1
        elif onceki_gri is not None and benzerlik_farki(gri, onceki_gri) < fark_esik:
            tekrar += 1
        else:
            zaman = sayac / fps
            ad = f"{video_yolu.stem}_{kaydedilen:05d}.jpg"
            cv2.imwrite(str(hedef / ad), kare, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kayitlar.append([video_yolu.name, ad, f"{zaman:.2f}", f"{skor:.1f}"])
            onceki_gri = gri
            kaydedilen += 1
        sayac += 1

    cap.release()
    print(f"  {video_yolu.name}: {kaydedilen} kare kaydedildi "
          f"({bulanik} bulanık, {tekrar} tekrar atıldı)")
    return kayitlar


def main():
    p = argparse.ArgumentParser(description="Videolardan kare çıkar")
    p.add_argument("--girdi", default="02_ham_video", help="Video klasörü")
    p.add_argument("--cikti", default="03_kareler", help="Kare klasörü")
    p.add_argument("--aralik", type=float, default=1.0,
                   help="Kaç saniyede bir kare alınsın (varsayılan 1.0)")
    p.add_argument("--bulaniklik", type=float, default=100.0,
                   help="Bu değerin altındaki kareler bulanık sayılır (varsayılan 100)")
    p.add_argument("--fark", type=float, default=6.0,
                   help="Önceki kareye bu kadar benziyorsa atılır (varsayılan 6)")
    p.add_argument("--max-kenar", type=int, default=1280,
                   help="Uzun kenarın en fazla piksel sayısı (varsayılan 1280)")
    a = p.parse_args()

    girdi, cikti = Path(a.girdi), Path(a.cikti)
    videolar = sorted(v for v in girdi.iterdir() if v.suffix.lower() in VIDEO_UZANTILARI)
    if not videolar:
        print(f"'{girdi}' klasöründe video bulunamadı.")
        return

    cikti.mkdir(parents=True, exist_ok=True)
    print(f"{len(videolar)} video işlenecek...")
    tum_kayitlar = []
    for v in videolar:
        tum_kayitlar += video_isle(v, cikti, a.aralik, a.bulaniklik, a.fark, a.max_kenar)

    # Hangi kare hangi videonun kaçıncı saniyesinden geldi - rapor ve
    # eğitim/test ayrımı (video bazında) için gerekli
    with open(cikti / "kare_listesi.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["video", "kare", "saniye", "netlik_skoru"])
        yaz.writerows(tum_kayitlar)

    print(f"\nToplam {len(tum_kayitlar)} kare -> {cikti}/  (liste: kare_listesi.csv)")


if __name__ == "__main__":
    main()
