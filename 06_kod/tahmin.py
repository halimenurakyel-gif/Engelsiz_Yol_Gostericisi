"""
Engelsiz Yol Göstericisi - Eğitilmiş modeli fotoğraf, video veya kamerada çalıştırma

Ne yapar?
  - Sarı hissedilebilir yüzeyi YOLO ile bulur ve yeşil maskeyle gösterir
  - Yüzeyin kaç parçaya bölündüğünü sayar (1'den fazlaysa: "KESİNTİ OLABİLİR")
  - Yüzey hiç bulunamazsa "YÜZEY YOK" uyarısı verir
  - Hazır COCO modeliyle (yolo11n.pt, eğitim gerekmez) yoldaki engelleri bulur:
    insan, bisiklet, araç, motosiklet, otobüs, kamyon, yangın musluğu, bank, köpek vb.
    Engelin alt kenarı yüzeye değiyorsa "ENGEL: YUZEY USTUNDE" uyarısı verir
  - Görüntü başına süreyi (ms) ve FPS'i ekrana yazar
  - Sonucu ciktilar/tahmin/ klasörüne kaydeder; engel sayımlarını engel_ozet.csv'ye yazar

Kullanım (Anaconda Prompt, "conda activate yolo", proje ana dizini):
    python 06_kod/tahmin.py --kaynak foto.jpg
    python 06_kod/tahmin.py --kaynak fotolar_klasoru
    python 06_kod/tahmin.py --kaynak video.mp4
    python 06_kod/tahmin.py --kaynak 0              (bilgisayar kamerası, canlı demo; çıkmak için q)

Seçenekler:
    --ad tactile_y11n   hangi deneyin modeli kullanılsın (varsayılan)
    --guven 0.4         güven eşiği (düşürürseniz daha çok şey bulur, ama yanlış alarm artar)
    --goster            sonucu pencerede de göster
    --engel-yok         engel tespitini kapat (sadece yüzey)
    --engel-model yolo11n.pt   engel modeli (ilk çalıştırmada internetten iner)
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
from degerlendir import agirlik_bul  # noqa: E402

RESIM = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".3gp"}

# Yürüyüş yolunda engel sayılabilecek COCO sınıfları (numara: Türkçe ad, ekranda ASCII)
ENGEL_SINIFLARI = {
    0: "kisi", 1: "bisiklet", 2: "araba", 3: "motosiklet", 5: "otobus", 7: "kamyon",
    10: "yangin muslugu", 11: "dur levhasi", 12: "parkmetre", 13: "bank", 15: "kedi",
    16: "kopek", 24: "sirt cantasi", 25: "semsiye", 28: "bavul", 56: "sandalye",
    58: "saksi",
}


def engelleri_bul(engel_model, kare, guven):
    """Engel kutularını döndürür: [(ad, x1, y1, x2, y2, guven), ...]"""
    if engel_model is None:
        return []
    r = engel_model.predict(kare, imgsz=640, conf=guven, device=0, verbose=False,
                            classes=list(ENGEL_SINIFLARI))[0]
    engeller = []
    for kutu, sinif, g in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = kutu.astype(int)
        engeller.append((ENGEL_SINIFLARI[int(sinif)], x1, y1, x2, y2, float(g)))
    return engeller


def yuzey_ustunde_mi(maske, x1, y1, x2, y2):
    """Engelin alt kısmı (ayak/tekerlek bölgesi) yüzey maskesine değiyor mu?"""
    h, w = maske.shape
    alt = max(y1, y2 - max(4, (y2 - y1) // 5))
    bolge = maske[max(0, alt):min(h, y2 + 10), max(0, x1):min(w, x2)]
    return bolge.size > 0 and np.count_nonzero(bolge) > 0.05 * bolge.size


def ciz(kare, sonuc, ms, engeller=()):
    """Maskeleri, engelleri ve uyarıyı kareye çizer.
    (çizilmiş kare, parça sayısı, yüzey üstündeki engel adları) döndürür."""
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

    olcek = max(0.6, w / 1280)
    ustteki = []
    for ad, x1, y1, x2, y2, g in engeller:
        ustunde = yuzey_ustunde_mi(maske, x1, y1, x2, y2)
        if ustunde:
            ustteki.append(ad)
        renk_k = (0, 0, 255) if ustunde else (255, 200, 0)
        cv2.rectangle(cikti, (x1, y1), (x2, y2), renk_k, 2)
        cv2.putText(cikti, f"{ad} {g:.2f}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * olcek, renk_k, 2, cv2.LINE_AA)

    if parca == 0:
        mesaj, renk = "YUZEY YOK", (0, 0, 255)
    elif parca > 1:
        mesaj, renk = f"KESINTI OLABILIR ({parca} parca)", (0, 165, 255)
    else:
        mesaj, renk = "YUZEY SUREKLI", (0, 200, 0)

    if ustteki:
        mesaj, renk = f"ENGEL: YUZEY USTUNDE ({', '.join(sorted(set(ustteki)))})", (0, 0, 255)
    elif engeller:
        mesaj = f"{mesaj} | {len(engeller)} engel yakinda"

    cv2.rectangle(cikti, (0, 0), (w, int(50 * olcek)), (0, 0, 0), -1)
    cv2.putText(cikti, mesaj, (10, int(35 * olcek)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * olcek, renk, 2, cv2.LINE_AA)
    bilgi = f"{ms:.0f} ms | {1000 / max(ms, 1e-3):.0f} FPS"
    (tw, _), _ = cv2.getTextSize(bilgi, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * olcek, 2)
    cv2.putText(cikti, bilgi, (w - tw - 10, int(35 * olcek)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * olcek, (255, 255, 255), 2, cv2.LINE_AA)
    return cikti, parca, ustteki


def tahmin_et(model, kare, guven):
    t = time.perf_counter()
    r = model.predict(kare, imgsz=640, conf=guven, device=0, verbose=False)[0]
    return r, (time.perf_counter() - t) * 1000


def resim_isle(model, engel_model, yol, cikti_klasoru, guven, goster, sayac):
    kare = cv2.imread(str(yol))
    if kare is None:
        print(f"  ! Okunamadı: {yol}")
        return
    r, ms = tahmin_et(model, kare, guven)
    t = time.perf_counter()
    engeller = engelleri_bul(engel_model, kare, guven)
    ms += (time.perf_counter() - t) * 1000
    sonuc, parca, ustteki = ciz(kare, r, ms, engeller)
    sayac_guncelle(sayac, yol.name, engeller, ustteki)
    hedef = cikti_klasoru / f"{yol.stem}_tahmin.jpg"
    cv2.imwrite(str(hedef), sonuc)
    print(f"  {yol.name}: {parca} parça, {len(engeller)} engel ({len(ustteki)} yüzey üstünde), {ms:.0f} ms -> {hedef}")
    if goster:
        cv2.imshow("Engelsiz Yol Gostericisi", sonuc)
        cv2.waitKey(0)


def video_isle(model, engel_model, kaynak, cikti_klasoru, guven, goster, sayac, kamera=False):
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
        t = time.perf_counter()
        engeller = engelleri_bul(engel_model, kare, guven)
        ms += (time.perf_counter() - t) * 1000
        sureler.append(ms)
        sonuc, _, ustteki = ciz(kare, r, ms, engeller)
        sayac_guncelle(sayac, "kamera" if kamera else Path(kaynak).name, engeller, ustteki)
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


def sayac_guncelle(sayac, kaynak, engeller, ustteki):
    """kaynak -> {kare, engelli_kare, ustte_engelli_kare, sinif sayıları}"""
    s = sayac.setdefault(kaynak, {"kare": 0, "engelli_kare": 0, "ustte_engelli_kare": 0, "siniflar": {}})
    s["kare"] += 1
    s["engelli_kare"] += bool(engeller)
    s["ustte_engelli_kare"] += bool(ustteki)
    for ad, *_ in engeller:
        s["siniflar"][ad] = s["siniflar"].get(ad, 0) + 1


def ozet_yaz(sayac, cikti_klasoru):
    if not sayac:
        return
    hedef = cikti_klasoru / "engel_ozet.csv"
    with open(hedef, "w", newline="", encoding="utf-8-sig") as f:
        y = csv.writer(f, delimiter=";")
        y.writerow(["kaynak", "kare", "engel_gorulen_kare", "yuzey_ustunde_engel_kare", "engel_sayilari"])
        for kaynak, s in sayac.items():
            siniflar = ", ".join(f"{ad}: {n}" for ad, n in sorted(s["siniflar"].items(), key=lambda t: -t[1]))
            y.writerow([kaynak, s["kare"], s["engelli_kare"], s["ustte_engelli_kare"], siniflar])
    toplam = {k: sum(s[k] for s in sayac.values()) for k in ("kare", "engelli_kare", "ustte_engelli_kare")}
    print(f"Engel özeti: {toplam['kare']} kare, {toplam['engelli_kare']} karede engel, "
          f"{toplam['ustte_engelli_kare']} karede yüzey üstünde engel -> {hedef}")


def main():
    ap = argparse.ArgumentParser(description="Eğitilmiş modeli fotoğraf/video/kamerada çalıştır")
    ap.add_argument("--kaynak", required=True, help="Fotoğraf, klasör, video ya da kamera numarası (0)")
    ap.add_argument("--ad", default="tactile_y11n", help="Deney adı (model bu ada göre bulunur)")
    ap.add_argument("--model", help="best.pt yolu (verilirse --ad yerine kullanılır)")
    ap.add_argument("--guven", type=float, default=0.4)
    ap.add_argument("--goster", action="store_true", help="Sonucu pencerede göster")
    ap.add_argument("--engel-yok", action="store_true", help="Engel tespitini kapat")
    ap.add_argument("--engel-model", default="yolo11n.pt", help="Engel modeli (COCO, hazır)")
    a = ap.parse_args()

    agirlik = Path(a.model) if a.model else agirlik_bul(a.ad)
    print(f"Model: {agirlik}")
    model = YOLO(str(agirlik))
    engel_model = None if a.engel_yok else YOLO(a.engel_model)
    if engel_model is not None:
        print(f"Engel modeli: {a.engel_model}")
    sayac = {}
    cikti = Path("ciktilar") / "tahmin"
    cikti.mkdir(parents=True, exist_ok=True)

    if a.kaynak.isdigit():
        video_isle(model, engel_model, a.kaynak, cikti, a.guven, True, sayac, kamera=True)
        ozet_yaz(sayac, cikti)
        return
    yol = Path(a.kaynak)
    if yol.is_dir():
        for f in sorted(p for p in yol.iterdir() if p.suffix.lower() in RESIM):
            resim_isle(model, engel_model, f, cikti, a.guven, a.goster, sayac)
    elif yol.suffix.lower() in RESIM:
        resim_isle(model, engel_model, yol, cikti, a.guven, a.goster, sayac)
    elif yol.suffix.lower() in VIDEO:
        video_isle(model, engel_model, yol, cikti, a.guven, a.goster, sayac)
    else:
        print(f"Desteklenmeyen kaynak: {a.kaynak}")
    ozet_yaz(sayac, cikti)


if __name__ == "__main__":
    main()
