"""Yarıda kalan YOLO eğitimini son kaydedilen turdan (last.pt) sürdürür.

Kullanım:  python 06_kod/egitime_devam.py --ad engel_y11n
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad", required=True, help="Deney adı (ör. engel_y11n)")
    a = ap.parse_args()

    adaylar = [p for p in Path("runs").rglob("last.pt") if p.parent.parent.name == a.ad]
    if not adaylar:
        raise SystemExit(f"'{a.ad}' için last.pt bulunamadı; eğitimi baştan başlatın.")
    son = max(adaylar, key=lambda p: p.stat().st_mtime)
    print(f"Devam ediliyor: {son}")
    YOLO(str(son)).train(resume=True)


if __name__ == "__main__":      # Windows'ta veri yükleyici süreçleri için gerekli
    main()
