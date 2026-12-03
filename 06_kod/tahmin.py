"""
Engelsiz Yol Göstericisi - Eğitilmiş modeli fotoğraf, video veya kamerada çalıştırma

Ne yapar?
  - Sarı hissedilebilir yüzeyi YOLO ile bulur ve yeşil maskeyle gösterir
  - Yüzeyin kaç parçaya bölündüğünü sayar (1'den fazlaysa: "KESİNTİ OLABİLİR")
  - Yüzey hiç bulunamazsa "YÜZEY YOK" uyarısı verir
  - Görüntü başına süreyi (ms) ve FPS'i ekrana yazar
  - Sonucu ciktilar/tahmin/ klasörüne kaydeder

Kullanım (Anaconda Prompt, "conda activate yolo", proje ana dizini):
    python 06_kod/tahmin.py --kaynak foto.jpg
    python 06_kod/tahmin.py --kaynak fotolar_klasoru
    python 06_kod/tahmin.py --kaynak video.mp4
    python 06_kod/tahmin.py --kaynak 0              (bilgisayar kamerası, canlı demo; çıkmak için q)

Seçenekler:
    --ad tactile_y11n   hangi deneyin modeli kullanılsın (varsayılan)
    --guven 0.4         güven eşiği (düşürürseniz daha çok şey bulur, ama yanlış alarm artar)
    --goster            sonucu pencerede de göster
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degerlendir import agirlik_bul  # noqa: E402

RESIM = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".3gp"}


def ciz(kare, sonuc, ms):
    """Maskeleri ve uyarıyı kareye çizer, (çizilmiş kare, parça sayısı) döndürür."""
    h, w = kare.shape[:2]
    maske = np.zeros((h, w), np.uint8)
    if sonuc.masks is not None:
        for p in sonuc.masks.xy:
            if len(p) >= 3:
                cv2.fillPoly(maske, [p.astype(np.int32)], 255)

    # Bitişik parçaları say (süreklilik ipucu); çok küçük parçaları yok say
    sayi, etiket, istat, _ = cv2.connectedComponentsWithStats(maske)
    parca = sum(1 for i in range(1, sayi) if istat[i, cv2.CC_STAT_AREA] > 0.002 * h * w)

    cikti = kare.copy()
    cikti[maske > 0] = (0.5 * cikti[maske > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(cikti, konturlar, -1, (0, 0, 255), 2)

    if parca == 0:
        mesaj, renk = "YUZEY YOK", (0, 0, 255)
    elif parca > 1:
        mesaj, renk = f"KESINTI OLABILIR ({parca} parca)", (0, 165, 255)
    else:
        mesaj, renk = "YUZEY SUREKLI", (0, 200, 0)

    olcek = max(0.6, w / 1280)
    cv2.rectangle(cikti, (0, 0), (w, int(50 * olcek)), (0, 0, 0), -1)
    cv2.putText(cikti, mesaj, (10, int(35 * olcek)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * olcek, renk, 2, cv2.LINE_AA)
    bilgi = f"{ms:.0f} ms | {1000 / max(ms, 1e-3):.0f} FPS"
    (tw, _), _ = cv2.getTextSize(bilgi, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * olcek, 2)
    cv2.putText(cikti, bilgi, (w - tw - 10, int(35 * olcek)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * olcek, (255, 255, 255), 2, cv2.LINE_AA)
    return cikti, parca


def tahmin_et(model, kare, guven):
    t = time.perf_counter()
    r = model.predict(kare, imgsz=640, conf=guven, device=0, verbose=False)[0]
    return r, (time.perf_counter() - t) * 1000


def resim_isle(model, yol, cikti_klasoru, guven, goster):
    kare = cv2.imread(str(yol))
    if kare is None:
        print(f"  ! Okunamadı: {yol}")
        return
    r, ms = tahmin_et(model, kare, guven)
    sonuc, parca = ciz(kare, r, ms)
    hedef = cikti_klasoru / f"{yol.stem}_tahmin.jpg"
    cv2.imwrite(str(hedef), sonuc)
    print(f"  {yol.name}: {parca} parça, {ms:.0f} ms -> {hedef}")
    if goster:
        cv2.imshow("Engelsiz Yol Gostericisi", sonuc)
        cv2.waitKey(0)


def video_isle(model, kaynak, cikti_klasoru, guven, goster, kamera=False):
    cap = cv2.VideoCapture(int(kaynak) if kamera else str(kaynak))
    if not cap.isOpened():
        print(f"Açılamadı: {kaynak}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    yazici = None
    hedef = cikti_klasoru / ("kamera_tahmin.mp4" if kamera else f"{Path(kaynak).stem}_tahmin.mp4")
    sureler, kare_sayisi = [], 0

    while True:
        ok, kare = cap.read()
        if not ok:
            break
        r, ms = tahmin_et(model, kare, guven)
        sureler.append(ms)
        sonuc, _ = ciz(kare, r, ms)
        if yazici is None:
            h, w = sonuc.shape[:2]
            yazici = cv2.VideoWriter(str(hedef), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        yazici.write(sonuc)
        kare_sayisi += 1
        if goster or kamera:
            cv2.imshow("Engelsiz Yol Gostericisi (cikmak icin q)", sonuc)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if yazici:
        yazici.release()
    cv2.destroyAllWindows()
    if sureler:
        print(f"{kare_sayisi} kare işlendi | ortalama {np.mean(sureler):.0f} ms/kare "
              f"(~{1000 / np.mean(sureler):.0f} FPS) -> {hedef}")


def main():
    ap = argparse.ArgumentParser(description="Eğitilmiş modeli fotoğraf/video/kamerada çalıştır")
    ap.add_argument("--kaynak", required=True, help="Fotoğraf, klasör, video ya da kamera numarası (0)")
    ap.add_argument("--ad", default="tactile_y11n", help="Deney adı (model bu ada göre bulunur)")
    ap.add_argument("--model", help="best.pt yolu (verilirse --ad yerine kullanılır)")
    ap.add_argument("--guven", type=float, default=0.4)
    ap.add_argument("--goster", action="store_true", help="Sonucu pencerede göster")
    a = ap.parse_args()

    agirlik = Path(a.model) if a.model else agirlik_bul(a.ad)
    print(f"Model: {agirlik}")
    model = YOLO(str(agirlik))
    cikti = Path("ciktilar") / "tahmin"
    cikti.mkdir(parents=True, exist_ok=True)

    if a.kaynak.isdigit():
        video_isle(model, a.kaynak, cikti, a.guven, True, kamera=True)
        return
    yol = Path(a.kaynak)
    if yol.is_dir():
        for f in sorted(p for p in yol.iterdir() if p.suffix.lower() in RESIM):
            resim_isle(model, f, cikti, a.guven, a.goster)
    elif yol.suffix.lower() in RESIM:
        resim_isle(model, yol, cikti, a.guven, a.goster)
    elif yol.suffix.lower() in VIDEO:
        video_isle(model, yol, cikti, a.guven, a.goster)
    else:
        print(f"Desteklenmeyen kaynak: {a.kaynak}")


if __name__ == "__main__":
    main()
