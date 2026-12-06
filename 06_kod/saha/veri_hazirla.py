"""Saha çekimlerini tek bir veri seti klasöründe toplar.

- Telefonun "Kopya" dosyalarını ve verilen tarih önekleri dışındaki dosyaları almaz
- Fotoğrafları kopyalar, videolardan saniyede FPS_HEDEF kare çıkarır

Kullanım:
    python 06_kod/saha/veri_hazirla.py --kaynak C:/Users/Admin/Desktop/Camera --tarih 20261203 20261204
"""
import argparse, glob, os, shutil
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--kaynak", required=True, help="Fotoğraf ve videoların bulunduğu klasör")
ap.add_argument("--cikti", default=None, help="Varsayılan: <kaynak>/veri_seti")
ap.add_argument("--tarih", nargs="+", required=True, help="Alınacak dosya adı önekleri (ör. 20261204)")
ap.add_argument("--fps", type=float, default=2, help="Videolardan saniyede alınacak kare sayısı")
a = ap.parse_args()

HEDEF = a.cikti or os.path.join(a.kaynak, "veri_seti")
os.makedirs(HEDEF, exist_ok=True)

def yol_dosyasi(ad):
    return "Kopya" not in ad and any(ad.startswith(t) for t in a.tarih)

foto = 0
for f in sorted(glob.glob(os.path.join(a.kaynak, "*.jpg"))):
    ad = os.path.basename(f)
    if yol_dosyasi(ad):
        shutil.copy2(f, os.path.join(HEDEF, ad))
        foto += 1

kare = 0
for v in sorted(glob.glob(os.path.join(a.kaynak, "*.mp4"))):
    ad = os.path.basename(v)
    if not yol_dosyasi(ad):
        continue
    cap = cv2.VideoCapture(v)
    adim = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / a.fps))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % adim == 0:
            cv2.imwrite(os.path.join(HEDEF, f"{ad[:-4]}_k{i:04d}.jpg"), img)
            kare += 1
        i += 1
    cap.release()
    print(f"{ad}: {i} kare okundu")

print(f"\nFotograf: {foto}  Video karesi: {kare}  Toplam: {foto + kare}\nCikti: {HEDEF}")
