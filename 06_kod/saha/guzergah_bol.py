"""
Etiketli saha verisini GÜZERGÂH BAZINDA eğitim / test olarak ayırır (aynı sahne iki tarafa düşmez).

1) Görüntüleri dosya adındaki çekim zamanına (YYYYMMDD_HHMMSS) göre sıralar.
   Ardışık iki çekim arasında --bosluk-dk dakikadan uzun ara varsa yeni güzergâh başlar.
   Sonuç: <cikti>/guzergah_listesi.csv  -> kontrol edin, yanlışsa "guzergah" sütununu
   elle düzeltip --liste ile tekrar çalıştırın.
2) --test ile verilen güzergâh(lar) test, --valid ile verilenler valid, kalanlar train olur.
3) --gorev ile hangi etiketlerin alınacağı seçilir (sınıflar Roboflow data.yaml'daki ADA göre eşlenir):
      yuzey : serit_* sınıfları -> tek sınıf "yuzey" (çokgen)   -> veri_birlestir.py ile birleştirilebilir
      engel : arac / insan / engel -> engel_veri_birlestir.py'deki sınıf sırası (kutu)

Kullanım:
    # önce sadece güzergâhları görmek için
    python 06_kod/saha/guzergah_bol.py --girdi C:/Users/Admin/Downloads/saha_roboflow_export --gorev yuzey

    # güzergâh 5'i test yap
    python 06_kod/saha/guzergah_bol.py --girdi C:/Users/Admin/Downloads/saha_roboflow_export ^
        --gorev yuzey --test 5 --cikti 04_etiketli/saha_yuzey
"""

import argparse
import csv
import re
import shutil
from datetime import datetime
from pathlib import Path

import yaml

RESIM = (".jpg", ".jpeg", ".png")
ENGEL_SINIFLAR = ["arac", "insan", "engel", "zemin_hasari"]   # engel_veri_birlestir.py ile aynı sıra
ZAMAN = re.compile(r"(20\d{6})_(\d{6})")


def isimleri_oku(girdi: Path):
    y = sorted(girdi.rglob("data.yaml"), key=lambda p: len(p.parts))
    if not y:
        raise SystemExit("data.yaml bulunamadı (Roboflow'dan YOLO formatında dışa aktarın)")
    n = yaml.safe_load(y[0].read_text(encoding="utf-8"))["names"]
    return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)


def sinif_tablosu(isimler, gorev):
    t = {}
    for i, ad in enumerate(isimler):
        ad = str(ad).lower()
        if gorev == "yuzey":
            t[i] = 0 if ad.startswith("serit") or ad in ("yuzey", "tactile_paving") else None
        else:
            t[i] = ENGEL_SINIFLAR.index(ad) if ad in ENGEL_SINIFLAR else None
    return t


def etiket_donustur(metin, tablo, gorev):
    out = []
    for s in metin.splitlines():
        p = s.split()
        if len(p) < 5:
            continue
        h = tablo.get(int(float(p[0])))
        if h is None:
            continue
        v = [float(x) for x in p[1:]]
        if gorev == "engel" and len(v) > 4:           # çokgen -> kutu
            xs, ys = v[0::2], v[1::2]
            v = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
        if gorev == "yuzey" and len(v) == 4:          # kutu segmentasyon için işe yaramaz
            continue
        out.append(" ".join([str(h)] + [f"{x:.6f}" for x in v]))
    return "\n".join(out) + ("\n" if out else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True, help="Roboflow YOLO dışa aktarım klasörü (images/labels içeren)")
    ap.add_argument("--gorev", choices=["yuzey", "engel"], required=True)
    ap.add_argument("--cikti", default=None, help="Varsayılan: 04_etiketli/saha_<gorev>")
    ap.add_argument("--bosluk-dk", type=float, default=20, help="Bu kadar dakikalık ara yeni güzergâh sayılır")
    ap.add_argument("--liste", default=None, help="Elle düzeltilmiş guzergah_listesi.csv")
    ap.add_argument("--test", type=int, nargs="*", default=[], help="Test güzergâh numaraları")
    ap.add_argument("--valid", type=int, nargs="*", default=[], help="Valid güzergâh numaraları")
    a = ap.parse_args()

    girdi = Path(a.girdi)
    cikti = Path(a.cikti or f"04_etiketli/saha_{a.gorev}")
    tablo = sinif_tablosu(isimleri_oku(girdi), a.gorev)

    resimler = [p for p in girdi.rglob("*") if p.suffix.lower() in RESIM and p.parent.name == "images"]
    if not resimler:
        raise SystemExit("images/ klasörlerinde görüntü bulunamadı")

    # --- güzergâh ataması ---
    if a.liste:
        with open(a.liste, encoding="utf-8") as f:
            atama = {r["dosya"]: int(r["guzergah"]) for r in csv.DictReader(f)}
    else:
        zamanli, zamansiz = [], []
        for p in resimler:
            m = ZAMAN.search(p.name)
            (zamanli if m else zamansiz).append((datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S") if m else None, p))
        zamanli.sort(key=lambda x: x[0])
        atama, g, onceki = {}, 0, None
        for z, p in zamanli:
            if onceki is None or (z - onceki).total_seconds() > a.bosluk_dk * 60:
                g += 1
            atama[p.name] = g
            onceki = z
        for _, p in zamansiz:
            atama[p.name] = 0                         # 0 = zamanı okunamadı, elle atayın
        if zamansiz:
            print(f"UYARI: {len(zamansiz)} dosyada çekim zamanı okunamadı (güzergâh 0). Listeden elle düzeltin.")

    cikti.mkdir(parents=True, exist_ok=True)
    with open(cikti / "guzergah_listesi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "guzergah"])
        for p in sorted(resimler, key=lambda p: (atama.get(p.name, 0), p.name)):
            w.writerow([p.name, atama.get(p.name, 0)])

    ozet = {}
    for p in resimler:
        ozet[atama.get(p.name, 0)] = ozet.get(atama.get(p.name, 0), 0) + 1
    print("Güzergâhlar (görüntü sayısı):")
    for g in sorted(ozet):
        ornek = next(p.name for p in resimler if atama.get(p.name, 0) == g)
        print(f"  {g:2d}: {ozet[g]:4d}   ör. {ornek}")

    if not a.test:
        print(f"\nListe yazıldı: {cikti / 'guzergah_listesi.csv'}\n"
              "Kontrol edip --test <no> ile tekrar çalıştırın.")
        return

    # --- kopyalama ---
    for b in ("train", "valid", "test"):
        for t in ("images", "labels"):
            d = cikti / b / t
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    say, nesne = {}, {}
    for p in resimler:
        g = atama.get(p.name, 0)
        b = "test" if g in a.test else "valid" if g in a.valid else "train"
        lbl = p.parent.parent / "labels" / (p.stem + ".txt")
        metin = etiket_donustur(lbl.read_text(encoding="utf-8", errors="ignore") if lbl.exists() else "", tablo, a.gorev)
        shutil.copy2(p, cikti / b / "images" / p.name)
        (cikti / b / "labels" / (p.stem + ".txt")).write_text(metin, encoding="utf-8")
        say[b] = say.get(b, 0) + 1
        nesne[b] = nesne.get(b, 0) + len(metin.splitlines())

    adlar = ["yuzey"] if a.gorev == "yuzey" else ENGEL_SINIFLAR
    (cikti / "data.yaml").write_text(
        f"train: train/images\nval: valid/images\ntest: test/images\n\nnc: {len(adlar)}\nnames: {adlar}\n",
        encoding="utf-8")
    print(f"\nTest güzergâhı: {a.test}  Valid: {a.valid or '-'}")
    for b in ("train", "valid", "test"):
        print(f"  {b:6s}: {say.get(b, 0):4d} görüntü, {nesne.get(b, 0):4d} nesne")
    print(f"-> {cikti}")


if __name__ == "__main__":
    main()
