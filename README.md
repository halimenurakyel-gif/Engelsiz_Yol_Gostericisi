# Engelsiz Yol Göstericisi (Accessible Road Guide)

YZM209 Sayısal Görüntü İşleme dersi (Samsun Üniversitesi, 2026-2027 Güz) grup projesi.
**Grup:** Dört Bakış — Aleyna AKIN, Halimenur AKYEL

## Proje Hakkında

Görme engelli bireylerin kullandığı sarı hissedilebilir yüzeylerin (kılavuz iz) eksik,
aşınmış, kırık veya engellenmiş olup olmadığını ve güzergâhtaki engelleri telefon
kamerasıyla tespit edip kullanıcıya sesli uyarı veren bir sistem.

- **Model:** YOLO (nano) — engel tespiti (sınırlayıcı kutu) ve hissedilebilir yüzey segmentasyonu (çokgen)
- **Ön işleme:** Gaussian bulanıklaştırma, CLAHE, HSV eşikleme, morfolojik işlemler
- **Cihaz:** Model doğrudan telefonda çalışır (TFLite)

## Güncel Sonuçlar

Açık veri seti: sefa, "tactile" (Roboflow Universe, 523 görüntü, CC BY 4.0).
Aşağıdaki değerler modelin eğitimde hiç görmediği **test bölümünde (52 görüntü)** ölçülmüştür.

| Yöntem | Ort. piksel IoU | Medyan IoU | IoU < 0,5 olan görüntü | Süre (ms/görüntü)* |
|---|---|---|---|---|
| Klasik hat (Gaussian + CLAHE + HSV + morfoloji) | 0,665 | 0,733 | %17,3 | 15,6 |
| YOLO11n-seg (50 tur) | **0,940** | **0,974** | **%0** | 20,2 |

YOLO11n-seg test metrikleri (maske): mAP@0.5 = 0,835 · mAP@0.5:0.95 = 0,784 · Precision = 0,942 · Recall = 0,820

\* Dizüstü bilgisayar, NVIDIA RTX 4050. Telefon ölçümleri sonraki aşamada eklenecek.

Ayrıntılar: `08_sonuclar/tactile_y11n/` (`ozet.csv`, `karsilastirma.csv`), ön işleme adım görselleri: `ciktilar/onisleme/`

## Klasör Yapısı

| Klasör | İçerik | GitHub'da |
|---|---|---|
| `00_hazir_veri/` | Hazır açık veri setleri | Hayır (büyük) |
| `01_kilavuz/` | Etiketleme kılavuzu | Evet |
| `02_ham_video/` | Sahada çekilen videolar | Hayır (büyük) |
| `03_kareler/` | Videolardan çıkarılan kareler | Hayır (büyük) |
| `04_etiketli/` | Etiketlenmiş veri | Hayır (büyük) |
| `06_kod/` | Ön işleme, eğitim, değerlendirme ve karşılaştırma kodları | Evet |
| `08_sonuclar/` | Test metrikleri ve karşılaştırma tabloları | Evet |
| `ciktilar/` | Ön işleme adım görselleri | Evet |

Büyük veri dosyaları ve model ağırlıkları Google Drive'da tutulmaktadır.

## Kurulum

```bash
conda create -n yolo python=3.12
conda activate yolo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Kullanım

| Adım | Komut |
|---|---|
| Videolardan kare çıkarma | `python kareleri_cikar.py --aralik 1.0` |
| Ön işleme (adım panelleri) | `python 06_kod/onisleme.py --girdi <resim veya klasör>` |
| Ön işlemeyi etiketlerle ölçme (IoU) | `python 06_kod/onisleme_degerlendir.py --veri 00_hazir_veri/tactile --bolum test` |
| YOLO eğitimi + test değerlendirmesi | `python 06_kod/egit.py --veri 00_hazir_veri/tactile --ad tactile_y11n --epochs 50` |
| Yalnızca test değerlendirmesi | `python 06_kod/degerlendir.py --ad tactile_y11n --veri 00_hazir_veri/tactile` |
| Klasik hat ile YOLO karşılaştırması | `python 06_kod/karsilastir.py --ad tactile_y11n --veri 00_hazir_veri/tactile` |

Saha verisinde eğitim ve test kümeleri `kare_listesi.csv` kullanılarak **video/güzergâh bazında**
ayrılır; böylece aynı sahne hem eğitimde hem testte yer almaz.

## İlerleme

- [x] Yöntem seçimi (SAM 3 → YOLO) ve tek telefon mimarisi
- [x] Etiketleme kılavuzu
- [x] Kare çıkarma betiği
- [x] Ön işleme hattı ve etiketli veriyle ölçülmesi
- [x] YOLO segmentasyon eğitimi (açık veri) ve klasik hatla karşılaştırma
- [ ] Saha veri toplama
- [ ] Etiketleme (yüzey: çokgen, engel: kutu)
- [ ] Saha verisiyle eğitim ve engel/hasar sınıfları
- [ ] Telefon uygulaması (TFLite) ve sesli uyarı
- [ ] Gerçek dünya testi
