"""
Eğitilmiş bir YOLO modelini (segmentasyon ya da kutu/engel) veri setinin TEST bölümünde değerlendirir
ve sonuçları 08_sonuclar/<ad>/ozet.csv dosyasına yazar.

Kullanım (Anaconda Prompt, "conda activate yolo", proje ana dizini):
    python 06_kod/degerlendir.py --ad tactile_y11n --veri 00_hazir_veri/tactile
    python 06_kod/degerlendir.py --model yol/best.pt --veri 00_hazir_veri/tactile --ad deneme
    # Açık veriyle eğitilen engel modelini SAHA test güzergâhında ölçmek (sonuç ayrı klasöre):
    python 06_kod/degerlendir.py --ad engel_y11n --veri 04_etiketli/saha_engel --sonuc-ad engel_y11n_saha
"""

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def agirlik_bul(ad: str) -> Path:
    """Deney adına göre best.pt dosyasını bulur (Ultralytics sürümüne göre klasör değişebiliyor)."""
    adaylar = [p for p in Path(".").rglob("best.pt")
               if p.parent.name == "weights" and p.parent.parent.name == ad]
    if not adaylar:
        raise FileNotFoundError(f"'{ad}' deneyine ait best.pt bulunamadı.")
    return max(adaylar, key=lambda p: p.stat().st_mtime)


def degerlendir(agirlik: Path, yaml_yolu: Path, ad: str, imgsz: int = 640, ek_bilgi: dict | None = None) -> dict:
    veri = yaml_yolu.parent
    bolum = "test" if (veri / "test" / "images").exists() else "val"
    m = YOLO(str(agirlik)).val(data=str(yaml_yolu), split=bolum, imgsz=imgsz, device=0,
                               project=str(agirlik.parent.parent.parent), name=f"{ad}_{bolum}", exist_ok=True)
    sonuc = {
        "deney": ad,
        **(ek_bilgi or {}),
        "agirlik_dosyasi": str(agirlik),
        "degerlendirme_bolumu": bolum,
        "kutu_mAP50": round(float(m.box.map50), 4),
        "kutu_mAP50_95": round(float(m.box.map), 4),
        "kutu_precision": round(float(m.box.mp), 4),
        "kutu_recall": round(float(m.box.mr), 4),
    }
    seg = getattr(m, "seg", None)          # yalnızca segmentasyon modellerinde var
    if seg is not None:
        sonuc.update({
            "maske_mAP50": round(float(seg.map50), 4),
            "maske_mAP50_95": round(float(seg.map), 4),
            "maske_precision": round(float(seg.mp), 4),
            "maske_recall": round(float(seg.mr), 4),
        })
    sonuc["cikarim_ms_goruntu"] = round(float(m.speed.get("inference", 0)), 2)
    cikti = Path("08_sonuclar") / ad
    cikti.mkdir(parents=True, exist_ok=True)
    with open(cikti / "ozet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sonuc))
        w.writeheader()
        w.writerow(sonuc)
    with open(cikti / "sinif_basari.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sinif", "kutu_AP50", "kutu_AP50_95"])
        for i, c in enumerate(m.box.ap_class_index):
            w.writerow([m.names[int(c)], round(float(m.box.ap50[i]), 4), round(float(m.box.ap[i]), 4)])

    print("\n===== SONUÇ =====")
    for k, v in sonuc.items():
        print(f"{k:22s}: {v}")
    print(f"\nÖzet: {cikti / 'ozet.csv'}")
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, help="Veri klasörü (data_duzeltilmis.yaml burada olmalı)")
    ap.add_argument("--ad", required=True, help="Deney adı")
    ap.add_argument("--model", help="best.pt yolu (verilmezse deney adına göre aranır)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--sonuc-ad", help="Sonuçların yazılacağı ad (verilmezse --ad; eğitim sonucunun üzerine yazmamak için)")
    a = ap.parse_args()

    agirlik = Path(a.model) if a.model else agirlik_bul(a.ad)
    print(f"Model: {agirlik}")
    yaml_yolu = Path(a.veri) / "data_duzeltilmis.yaml"
    if not yaml_yolu.exists():               # saha verisi gibi egit.py'den geçmemiş klasörler için
        from egit import yaml_duzelt
        yaml_yolu = yaml_duzelt(Path(a.veri))
    degerlendir(agirlik, yaml_yolu, a.sonuc_ad or a.ad, a.imgsz)


if __name__ == "__main__":
    main()
