"""
Telefon uygulaması (docs/) için modelleri ONNX'e çevirir ve docs/models/ klasörüne koyar.

  yüzey : runs/segment/07_modeller/birlesik_y11n/weights/best.pt  -> docs/models/yuzey_<S>.onnx
  engel : runs/detect/07_modeller/engel_y11n/weights/best.pt      -> docs/models/engel_<S>.onnx
  docs/models/info.json : giriş boyutu, sınıf adları, dosya adları (uygulama bunu okur)

Telefonda hız için varsayılan giriş 320 piksel (640'a göre ~4 kat az hesap).
Kullanım:  python 06_kod/telefon_modelleri.py [--imgsz 320]
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--imgsz", type=int, default=320)
ap.add_argument("--yuzey", default="runs/segment/07_modeller/birlesik_y11n/weights/best.pt")
ap.add_argument("--engel", default="runs/detect/07_modeller/engel_y11n/weights/best.pt")
a = ap.parse_args()

hedef = Path("docs/models")
hedef.mkdir(parents=True, exist_ok=True)
info = {"imgsz": a.imgsz}
for ad, yol in (("yuzey", a.yuzey), ("engel", a.engel)):
    m = YOLO(yol)
    onnx = Path(m.export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True, dynamic=False, verbose=False))
    dosya = f"{ad}_{a.imgsz}.onnx"
    shutil.copy(onnx, hedef / dosya)
    info[ad] = {"file": dosya, "names": {int(k): v for k, v in m.names.items()},
                "mb": round((hedef / dosya).stat().st_size / 1e6, 2)}
    print(f"{ad}: {dosya} ({info[ad]['mb']} MB) sınıflar={info[ad]['names']} ")
info["yuzey"]["proto"] = a.imgsz // 4
(hedef / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(info, ensure_ascii=False, indent=2))
print(f"\n-> {hedef}")
