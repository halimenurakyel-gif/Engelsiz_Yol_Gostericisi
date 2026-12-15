"""
Engel tespiti için birden fazla açık veri setini (Roboflow / YOLO formatı, zip ya da klasör)
tek bir KUTU (bounding box) veri setinde birleştirir.

- Her kaynaktaki sınıf adları, kullanıcı için anlamlı 4 uyarı sınıfına eşlenir:
      0 arac          (araba, kamyon, otobüs, motosiklet, bisiklet ...)
      1 insan
      2 engel         (direk, çöp kutusu, koni, çit, bariyer, yangın musluğu, köpek ...)
      3 zemin_hasari  (çukur, tümsek)
  Eşlenemeyen sınıflar atlanır ve ekrana yazılır (ör. Blindspot'taki sayısal kimlikler).
  Gerekirse elle eşleme: --esle "kaldirim_direk=engel" --esle "tactile_paving=-" ("-" = at)
- Segmentasyon etiketleri (çokgen) otomatik olarak kutuya çevrilir.
- Kaynağın kendi train / valid / test ayrımı korunur. Kaynakta valid ya da test yoksa
  eksik bölüm train'in %10'u ayrılarak doldurulur (her kaynak her bölümde temsil edilsin);
  Roboflow'un çoğalttığı kopyalar (aynı ".rf." öneki) aynı bölüme düşer, sızıntı olmaz.
- kaynaklar.csv (kaynak/bölüm başına görüntü) ve sinif_sayilari.csv (bölüm başına nesne) yazılır.

Kullanım (proje ana dizinindeyken, Anaconda Prompt):
    python 06_kod/engel_veri_birlestir.py --cikti 00_hazir_veri/engel ^
        --kaynak blindspot="C:/Users/Admin/Downloads/Sidewalk obstacles.v1i.yolov11.zip" ^
        --kaynak mendeley="C:/Users/Admin/Downloads/obstacles_mendeley" ^
        --kaynak kilavuz_engel="C:/Users/Admin/Downloads/braille_block_intrusion_seg.v1i.yolov11.zip"

(--kaynak ETIKET=YOL ; YOL bir .zip dosyası ya da açılmış veri klasörü olabilir)
"""

import argparse
import csv
import hashlib
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import yaml

BOLUMLER = ("train", "valid", "test")
RESIM = (".jpg", ".jpeg", ".png", ".bmp")
SINIFLAR = ["arac", "insan", "engel", "zemin_hasari"]

# Kaynak sınıf adı (küçük harf, boşluk/tire -> alt çizgi) -> hedef sınıf
ESLEME = {
    # araçlar
    **{k: "arac" for k in ["car", "truck", "bus", "van", "motorbike", "motorcycle", "bicycle",
                           "bike", "tricycle", "scooter", "vehicle", "araba", "arac"]},
    # insan
    **{k: "insan" for k in ["person", "people", "pedestrian", "human", "insan"]},
    # sabit / hareketli engeller
    **{k: "engel" for k in ["obstacle", "pole", "ashcan", "trash_can", "trashcan", "garbage", "bin",
                            "fire_hydrant", "hydrant", "reflective_cone", "cone", "traffic_cone",
                            "spherical_roadblock", "roadblock", "warning_column", "bollard",
                            "barrier", "fence", "stop_sign", "sign", "bench", "tree", "dog",
                            "animal", "direk", "engel"]},
    # zemin hasarı
    **{k: "zemin_hasari" for k in ["hole", "pothole", "bump", "crack", "broken", "broken_sidewalk",
                                   "cukur", "tumsek"]},
}


def normal(ad: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(ad).strip().lower())


def esleme_tablosu(isimler, ek):
    """Kaynak sınıf indeksi -> hedef indeks (ya da None). Atlananları da döndürür."""
    tablo, atlanan = {}, []
    for i, ad in enumerate(isimler):
        n = normal(ad)
        hedef = ek.get(n, ESLEME.get(n))
        if hedef in (None, "-"):
            tablo[i] = None
            atlanan.append(str(ad))
        else:
            tablo[i] = SINIFLAR.index(hedef)
    return tablo, atlanan


def satir_donustur(satir, tablo):
    """YOLO satırı (kutu ya da çokgen) -> hedef sınıflı kutu satırı ya da None."""
    p = satir.split()
    if len(p) < 5:
        return None
    hedef = tablo.get(int(float(p[0])))
    if hedef is None:
        return None
    v = [float(x) for x in p[1:]]
    if len(v) == 4:                       # zaten kutu: xc yc w h
        xc, yc, w, h = v
    else:                                 # çokgen: x1 y1 x2 y2 ...
        xs, ys = v[0::2], v[1::2]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        xc, yc, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    if w <= 0.002 or h <= 0.002:          # bozuk / çok küçük kutu
        return None
    return f"{hedef} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def kova(dosya_adi: str) -> int:
    """0-9 arası sabit kova. Roboflow çoğaltmaları ('.rf.' öncesi aynı ad) aynı kovaya düşer."""
    kok = dosya_adi.split(".rf.")[0]
    return int(hashlib.md5(kok.encode("utf-8")).hexdigest(), 16) % 10


def bolum_belirle(dosya_adi: str, kaynak_bolumu: str, mevcut: set) -> str:
    """Kaynağın kendi ayrımını korur; kaynakta eksik olan bölümü TRAIN'den %10 ayırarak doldurur.
    (ör. valid'i olmayan kaynakta train'in %10'u valid olur; test'i olmayanda %10'u test olur)"""
    if kaynak_bolumu != "train":
        return kaynak_bolumu
    k = kova(dosya_adi)
    if "test" not in mevcut and k == 0:
        return "test"
    if "valid" not in mevcut and k == 1:
        return "valid"
    return "train"


class Kaynak:
    """Zip ya da klasörü aynı arayüzle okur."""

    def __init__(self, yol: Path):
        self.yol = yol
        self.zip = zipfile.ZipFile(yol) if yol.suffix.lower() == ".zip" else None
        if self.zip:
            self.dosyalar = [PurePosixPath(n) for n in self.zip.namelist() if not n.endswith("/")]
        else:
            self.dosyalar = [PurePosixPath(p.relative_to(yol).as_posix()) for p in yol.rglob("*") if p.is_file()]

    def oku(self, yol: PurePosixPath) -> bytes:
        return self.zip.read(str(yol)) if self.zip else (self.yol / Path(*yol.parts)).read_bytes()

    def isimler(self):
        yamllar = [d for d in self.dosyalar if d.name in ("data.yaml", "data.yml")]
        if not yamllar:
            raise SystemExit(f"{self.yol}: data.yaml bulunamadı")
        d = yaml.safe_load(self.oku(sorted(yamllar, key=lambda x: len(x.parts))[0]).decode("utf-8"))
        n = d["names"]
        return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)


def main():
    ap = argparse.ArgumentParser(description="Engel veri setlerini kutu formatında birleştir")
    ap.add_argument("--kaynak", action="append", required=True, help="ETIKET=YOL (zip ya da klasör)")
    ap.add_argument("--cikti", default="00_hazir_veri/engel")
    ap.add_argument("--esle", action="append", default=[], help='Ek eşleme: "kaynak_adi=hedef" (hedef "-" ise atılır)')
    ap.add_argument("--bos-oran", type=float, default=0.1,
                    help="Hiç engel kalmayan görüntülerden en fazla bu oranda tut (negatif örnek)")
    a = ap.parse_args()

    ek = {}
    for e in a.esle:
        k, v = e.split("=", 1)
        if v not in SINIFLAR + ["-"]:
            raise SystemExit(f"--esle hedefi {SINIFLAR} ya da '-' olmalı: {e}")
        ek[normal(k)] = v

    cikti = Path(a.cikti)
    if cikti.exists():
        shutil.rmtree(cikti)
    for b in BOLUMLER:
        (cikti / b / "images").mkdir(parents=True, exist_ok=True)
        (cikti / b / "labels").mkdir(parents=True, exist_ok=True)

    goruntu_say, nesne_say = {}, {}
    for k in a.kaynak:
        etiket, yol = k.split("=", 1)
        kaynak = Kaynak(Path(yol.strip('"')))
        isimler = kaynak.isimler()
        tablo, atlanan = esleme_tablosu(isimler, ek)
        print(f"\n[{etiket}] {kaynak.yol}")
        for i, ad in enumerate(isimler):
            if tablo[i] is not None:
                print(f"   {ad:28s} -> {SINIFLAR[tablo[i]]}")
        if atlanan:
            gos = ", ".join(atlanan[:12]) + (f" ... (+{len(atlanan) - 12})" if len(atlanan) > 12 else "")
            print(f"   ATLANAN sınıflar: {gos}")

        etiketler = {}
        for d in kaynak.dosyalar:
            if d.suffix == ".txt" and len(d.parts) >= 2 and d.parts[-2] == "labels":
                etiketler[d.stem] = d
        kaynak_bolumleri = {d.parts[-3] for d in kaynak.dosyalar
                            if len(d.parts) >= 3 and d.parts[-2] == "images" and d.parts[-3] in BOLUMLER}
        if not kaynak_bolumleri:
            kaynak_bolumleri = set()
        eksik = [b for b in ("valid", "test") if b not in kaynak_bolumleri]
        if eksik:
            print(f"   Kaynakta {'/'.join(eksik)} yok -> train'in %10'u (her biri için) ayrılıyor")

        bos_tutulan, toplam = 0, 0
        for d in kaynak.dosyalar:
            if d.suffix.lower() not in RESIM or len(d.parts) < 2 or d.parts[-2] != "images":
                continue
            kb = d.parts[-3] if len(d.parts) >= 3 and d.parts[-3] in BOLUMLER else "train"
            bolum = bolum_belirle(d.name, kb, kaynak_bolumleri)
            satirlar = []
            if d.stem in etiketler:
                for s in kaynak.oku(etiketler[d.stem]).decode("utf-8", errors="ignore").splitlines():
                    r = satir_donustur(s, tablo)
                    if r:
                        satirlar.append(r)
            toplam += 1
            if not satirlar:                     # engelsiz görüntü: sınırlı sayıda negatif örnek
                if bos_tutulan >= a.bos_oran * max(toplam, 1):
                    continue
                bos_tutulan += 1
            ad = f"{etiket}__{d.stem}"
            (cikti / bolum / "images" / f"{ad}{d.suffix.lower()}").write_bytes(kaynak.oku(d))
            (cikti / bolum / "labels" / f"{ad}.txt").write_text(
                "\n".join(satirlar) + ("\n" if satirlar else ""), encoding="utf-8")
            goruntu_say[(etiket, bolum)] = goruntu_say.get((etiket, bolum), 0) + 1
            for s in satirlar:
                c = int(s.split()[0])
                nesne_say[(bolum, c)] = nesne_say.get((bolum, c), 0) + 1

    (cikti / "data.yaml").write_text(
        f"train: train/images\nval: valid/images\ntest: test/images\n\nnc: {len(SINIFLAR)}\nnames: {SINIFLAR}\n",
        encoding="utf-8")
    with open(cikti / "kaynaklar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kaynak", "bolum", "goruntu"])
        for (e, b), n in sorted(goruntu_say.items()):
            w.writerow([e, b, n])
    with open(cikti / "sinif_sayilari.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sinif"] + list(BOLUMLER))
        for c, ad in enumerate(SINIFLAR):
            w.writerow([ad] + [nesne_say.get((b, c), 0) for b in BOLUMLER])

    print("\nBirleşik engel veri seti:")
    for b in BOLUMLER:
        toplam = sum(n for (e, bb), n in goruntu_say.items() if bb == b)
        nesne = ", ".join(f"{SINIFLAR[c]}={nesne_say.get((b, c), 0)}" for c in range(len(SINIFLAR)))
        print(f"  {b:6s}: {toplam:5d} görüntü  ({nesne})")
    print(f"\n-> {cikti}  (data.yaml, kaynaklar.csv, sinif_sayilari.csv)")


if __name__ == "__main__":
    main()
