"""
Birden fazla Roboflow YOLO veri setini (zip ya da klasör) tek bir veri setinde birleştirir.

- Tüm sınıflar tek sınıfa ("yuzey") eşlenir: amaç rengi ne olursa olsun
  (sarı, gri, kahverengi) hissedilebilir yüzeyi bulmak.
- Dosya adlarının başına kaynak etiketi eklenir (çakışma olmasın, kaynak belli olsun).
- train / valid / test ayrımı her kaynaktaki haliyle korunur (sızıntı olmaz).
- Her bölümde kaynak başına görüntü sayısını kaynaklar.csv dosyasına yazar.

Kullanım (proje ana dizinindeyken):
    python 06_kod/veri_birlestir.py --cikti 00_hazir_veri/birlesik ^
        --kaynak sari="C:/Users/Admin/Downloads/tactile.v1i.yolov11.zip" ^
        --kaynak gri="C:/Users/Admin/Downloads/Tactile path detection.v4-final-versio.yolov11.zip"

(--kaynak ETIKET=YOL ; YOL bir .zip dosyası ya da açılmış veri klasörü olabilir)
"""

import argparse
import csv
import shutil
import zipfile
from pathlib import Path

BOLUMLER = ("train", "valid", "test")
RESIM = (".jpg", ".jpeg", ".png", ".bmp")
SINIF_ADI = "yuzey"


def etiketi_donustur(metin: str) -> str:
    """Her satırın sınıf numarasını 0 yapar (tek sınıf)."""
    satirlar = []
    for s in metin.splitlines():
        p = s.split()
        if len(p) >= 5:
            satirlar.append(" ".join(["0"] + p[1:]))
    return "\n".join(satirlar) + ("\n" if satirlar else "")


def zipten_kopyala(etiket, zip_yolu, cikti, sayac):
    with zipfile.ZipFile(zip_yolu) as z:
        for ad in z.namelist():
            parca = Path(ad).parts
            if len(parca) < 3 or parca[-3] not in BOLUMLER:
                continue
            bolum, tur, dosya = parca[-3], parca[-2], parca[-1]
            if tur == "images" and dosya.lower().endswith(RESIM):
                hedef = cikti / bolum / "images" / f"{etiket}__{dosya}"
                with z.open(ad) as kaynak, open(hedef, "wb") as h:
                    shutil.copyfileobj(kaynak, h)
                sayac[(etiket, bolum)] = sayac.get((etiket, bolum), 0) + 1
            elif tur == "labels" and dosya.endswith(".txt"):
                metin = z.read(ad).decode("utf-8", errors="ignore")
                (cikti / bolum / "labels" / f"{etiket}__{dosya}").write_text(etiketi_donustur(metin), encoding="utf-8")


def klasorden_kopyala(etiket, klasor, cikti, sayac):
    for bolum in BOLUMLER:
        for f in (klasor / bolum / "images").glob("*"):
            if f.suffix.lower() in RESIM:
                shutil.copy2(f, cikti / bolum / "images" / f"{etiket}__{f.name}")
                sayac[(etiket, bolum)] = sayac.get((etiket, bolum), 0) + 1
        for f in (klasor / bolum / "labels").glob("*.txt"):
            metin = f.read_text(encoding="utf-8", errors="ignore")
            (cikti / bolum / "labels" / f"{etiket}__{f.name}").write_text(etiketi_donustur(metin), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Roboflow YOLO veri setlerini birleştir")
    ap.add_argument("--kaynak", action="append", required=True, help="ETIKET=YOL (zip ya da klasör), birden çok verilebilir")
    ap.add_argument("--cikti", default="00_hazir_veri/birlesik")
    a = ap.parse_args()

    cikti = Path(a.cikti)
    if cikti.exists():
        shutil.rmtree(cikti)
    for b in BOLUMLER:
        (cikti / b / "images").mkdir(parents=True, exist_ok=True)
        (cikti / b / "labels").mkdir(parents=True, exist_ok=True)

    sayac = {}
    for k in a.kaynak:
        etiket, yol = k.split("=", 1)
        yol = Path(yol.strip('"'))
        print(f"Ekleniyor: {etiket} <- {yol}")
        if yol.suffix.lower() == ".zip":
            zipten_kopyala(etiket, yol, cikti, sayac)
        else:
            klasorden_kopyala(etiket, yol, cikti, sayac)

    # Ultralytics'in doğrudan okuyacağı tanım (egit.py bunu yine de düzeltir)
    (cikti / "data.yaml").write_text(
        f"train: train/images\nval: valid/images\ntest: test/images\n\nnc: 1\nnames: ['{SINIF_ADI}']\n",
        encoding="utf-8")

    with open(cikti / "kaynaklar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kaynak", "bolum", "goruntu"])
        for (etiket, bolum), n in sorted(sayac.items()):
            w.writerow([etiket, bolum, n])

    print("\nBirleşik veri seti:")
    for b in BOLUMLER:
        toplam = sum(n for (e, bb), n in sayac.items() if bb == b)
        detay = ", ".join(f"{e}={n}" for (e, bb), n in sorted(sayac.items()) if bb == b)
        print(f"  {b:6s}: {toplam:5d}  ({detay})")
    print(f"\n-> {cikti}  (data.yaml, kaynaklar.csv)")


if __name__ == "__main__":
    main()
