"""Saha görüntülerini Roboflow'da düzeltilmek üzere otomatik ön-etiketler (YOLO segmentasyon formatı).

Yüzey (çokgen) için iki yöntem:
  --yontem hsv    : klasik hat (HSV sarı eşikleme + morfoloji + kontur) -> temel çizgi
  --yontem model  : kendi eğittiğimiz birlesik_y11n (sarı + gri) segmentasyon modeli
Engeller (kutu): önceden eğitilmiş YOLOv8n (COCO) -> insan / arac / engel

6 Aralık 2026 saha verisi (181 görüntü) sonucu:
  hsv   -> 68 görüntüde etiket (%38)   | model -> 148 görüntüde etiket (%82)
  (Doğruluk değildir; etiketler Roboflow'da düzeltildikten sonra ölçülecek.)

Kullanım:
    python 06_kod/saha/on_etiketle.py --girdi C:/Users/Admin/Desktop/Camera/veri_seti --yontem model
"""
import argparse, glob, os, shutil
import cv2
import numpy as np
from ultralytics import YOLO

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--girdi", required=True, help="Görüntü klasörü (veri_hazirla.py çıktısı)")
ap.add_argument("--yontem", choices=["hsv", "model"], default="model")
ap.add_argument("--model", default=os.path.join(KOK, "runs", "segment", "07_modeller", "birlesik_y11n", "weights", "best.pt"))
ap.add_argument("--cikti", default=None, help="Varsayılan: <girdi>_<yontem>")
a = ap.parse_args()

CIKTI = a.cikti or f"{a.girdi.rstrip('/\\')}_{a.yontem}"
ONIZ = os.path.join(CIKTI, "onizleme")
for d in [os.path.join(CIKTI, "images"), os.path.join(CIKTI, "labels"), ONIZ]:
    os.makedirs(d, exist_ok=True)

SINIFLAR = ["serit_kilavuz", "serit_uyari", "serit_hasarli", "arac", "insan", "engel"]
COCO_ESLE = {0: 4, 1: 3, 2: 3, 3: 3, 5: 3, 7: 3,      # person; bicycle, car, motorcycle, bus, truck
             10: 5, 11: 5, 12: 5, 13: 5, 58: 5}       # hydrant, stop sign, parking meter, bench, potted plant
RENK = {0: (0, 255, 255), 3: (255, 0, 0), 4: (0, 0, 255), 5: (255, 0, 255)}

det = YOLO("yolov8n.pt")
seg = YOLO(a.model) if a.yontem == "model" else None


def hsv_cokgenleri(img):
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2HSV)
    maske = cv2.inRange(hsv, (15, 70, 70), (40, 255, 255))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, k)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, k, iterations=2)
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in konturlar:
        if cv2.contourArea(c) >= 0.005 * h * w:
            c = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True)
            if len(c) >= 3:
                out.append(c.reshape(-1, 2))
    return out


def model_cokgenleri(img):
    h, w = img.shape[:2]
    r = seg(img, conf=0.25, imgsz=640, verbose=False)[0]
    out = []
    if r.masks is not None:
        for poly in r.masks.xy:
            if len(poly) < 3 or cv2.contourArea(poly.astype(np.float32)) < 0.003 * h * w:
                continue
            p = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 3, True).reshape(-1, 2)
            if len(p) >= 3:
                out.append(p)
    return out


say = {"serit": 0, "kutu": 0, "bos": 0}
dosyalar = sorted(glob.glob(os.path.join(a.girdi, "*.jpg")))
for i, f in enumerate(dosyalar, 1):
    ad = os.path.splitext(os.path.basename(f))[0]
    img = cv2.imread(f)
    h, w = img.shape[:2]
    satirlar, oniz = [], img.copy()

    for p in (model_cokgenleri(img) if seg else hsv_cokgenleri(img)):
        satirlar.append("0 " + " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in p))
        cv2.polylines(oniz, [p.astype(np.int32)], True, RENK[0], 8)
        say["serit"] += 1

    for b in det(img, conf=0.35, verbose=False)[0].boxes:
        c = int(b.cls)
        if c not in COCO_ESLE:
            continue
        s = COCO_ESLE[c]
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        n = [x1 / w, y1 / h, x2 / w, y1 / h, x2 / w, y2 / h, x1 / w, y2 / h]
        satirlar.append(f"{s} " + " ".join(f"{v:.5f}" for v in n))
        cv2.rectangle(oniz, (int(x1), int(y1)), (int(x2), int(y2)), RENK[s], 8)
        say["kutu"] += 1

    if not satirlar:
        say["bos"] += 1
    shutil.copy2(f, os.path.join(CIKTI, "images", ad + ".jpg"))
    with open(os.path.join(CIKTI, "labels", ad + ".txt"), "w") as t:
        t.write("\n".join(satirlar))
    k = 640 / max(h, w)
    cv2.imwrite(os.path.join(ONIZ, ad + ".jpg"), cv2.resize(oniz, (int(w * k), int(h * k))))
    print(f"[{i}/{len(dosyalar)}] {ad}: {len(satirlar)} etiket", flush=True)

with open(os.path.join(CIKTI, "data.yaml"), "w", encoding="utf-8") as t:
    t.write(f"path: .\ntrain: images\nval: images\nnc: {len(SINIFLAR)}\nnames: {SINIFLAR}\n")
print(f"\nGoruntu: {len(dosyalar)}  Serit cokgeni: {say['serit']}  Engel kutusu: {say['kutu']}  Etiketsiz goruntu: {say['bos']}")
