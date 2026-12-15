"""
Engelsiz Yol Göstericisi - YOLO eğitimi (segmentasyon ya da engel tespiti)

- Roboflow'dan inen data.yaml'daki göreli yolları (../train/images) düzeltir
- YOLO segmentasyon modelini (varsayılan: yolo11n-seg) eğitir
- Eğitim bitince modeli hiç görmediği TEST bölümünde değerlendirir
- Sonuçları 08_sonuclar/<deney_adi>/ozet.csv dosyasına yazar (rapor için)

Kullanım (Anaconda Prompt'ta, "conda activate yolo" sonrası, proje ana dizinindeyken):
    python 06_kod/egit.py --veri 00_hazir_veri/tactile --ad tactile_y11n
    python 06_kod/egit.py --veri 00_hazir_veri/tactile --model yolo26n-seg.pt --ad tactile_y26n
    python 06_kod/egit.py --veri 00_hazir_veri/engel --model yolo11n.pt --ad engel_y11n   (kutu / engel)

Hızlı deneme için:  --epochs 5
"""

import argparse
import csv
import time
from pathlib import Path

import yaml
from ultralytics import YOLO


def yaml_duzelt(veri_klasoru: Path) -> Path:
    """data.yaml'ı mutlak yollarla yeniden yazar (Roboflow'un göreli yol sorununu giderir)."""
    kaynak = veri_klasoru / "data.yaml"
    with open(kaynak, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    yeni = {
        "path": str(veri_klasoru.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "nc": d["nc"],
        "names": d["names"],
    }
    if (veri_klasoru / "test" / "images").exists():
        yeni["test"] = "test/images"
    hedef = veri_klasoru / "data_duzeltilmis.yaml"
    with open(hedef, "w", encoding="utf-8") as f:
        yaml.safe_dump(yeni, f, allow_unicode=True, sort_keys=False)
    return hedef


def main():
    ap = argparse.ArgumentParser(description="YOLO segmentasyon eğitimi")
    ap.add_argument("--veri", required=True, help="Roboflow YOLO formatındaki veri klasörü")
    ap.add_argument("--model", default="yolo11n-seg.pt", help="Başlangıç modeli (ör. yolo11n-seg.pt, yolo26n-seg.pt)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="Bellek hatası alırsanız 8 yapın")
    ap.add_argument("--ad", default="deney", help="Deney adı (çıktı klasörü)")
    a = ap.parse_args()

    veri = Path(a.veri)
    yaml_yolu = yaml_duzelt(veri)
    print(f"Veri tanımı: {yaml_yolu}")

    model = YOLO(a.model)
    t0 = time.time()
    model.train(
        data=str(yaml_yolu),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=0,          # ekran kartı
        workers=2,         # Windows'ta daha kararlı
        patience=15,       # 15 tur iyileşme olmazsa erken durdur
        project="07_modeller",
        name=a.ad,
        exist_ok=True,
        seed=42,           # tekrarlanabilir sonuç
        plots=True,
    )
    sure_dk = (time.time() - t0) / 60

    # Ultralytics'in gerçekte kaydettiği klasör (sürüme göre runs/segment/... olabilir)
    kayit_klasoru = Path(model.trainer.save_dir)
    en_iyi = kayit_klasoru / "weights" / "best.pt"

    # En iyi ağırlıklarla TEST bölümünde değerlendirme
    test_model = YOLO(str(en_iyi))
    bolum = "test" if (veri / "test" / "images").exists() else "val"
    m = test_model.val(data=str(yaml_yolu), split=bolum, imgsz=a.imgsz, device=0,
                       project=str(kayit_klasoru.parent), name=f"{a.ad}_{bolum}", exist_ok=True)

    sonuc = {
        "deney": a.ad,
        "model": a.model,
        "agirlik_dosyasi": str(en_iyi),
        "epoch": a.epochs,
        "egitim_suresi_dk": round(sure_dk, 1),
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
    cikti = Path("08_sonuclar") / a.ad
    cikti.mkdir(parents=True, exist_ok=True)
    with open(cikti / "ozet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sonuc))
        w.writeheader()
        w.writerow(sonuc)

    # Sınıf bazında başarı (engel modelinde hangi sınıfın zayıf olduğunu raporlamak için)
    with open(cikti / "sinif_basari.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sinif", "kutu_AP50", "kutu_AP50_95"])
        for i, c in enumerate(m.box.ap_class_index):
            w.writerow([m.names[int(c)], round(float(m.box.ap50[i]), 4), round(float(m.box.ap[i]), 4)])

    print("\n===== SONUÇ =====")
    for k, v in sonuc.items():
        print(f"{k:22s}: {v}")
    print(f"\nModel: {en_iyi}\nÖzet : {cikti / 'ozet.csv'}")


if __name__ == "__main__":
    main()
