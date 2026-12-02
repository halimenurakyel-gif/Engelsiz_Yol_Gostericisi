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

## Klasör Yapısı

| Klasör | İçerik | GitHub'da |
|---|---|---|
| `00_hazir_veri/` | Hazır açık veri setleri | Hayır (büyük) |
| `01_kilavuz/` | Etiketleme kılavuzu | Evet |
| `02_ham_video/` | Sahada çekilen videolar | Hayır (büyük) |
| `03_kareler/` | Videolardan çıkarılan kareler | Hayır (büyük) |
| `04_etiketli/` | Etiketlenmiş veri | Hayır (büyük) |
| `06_kod/` | Ön işleme, eğitim ve test kodları | Evet |

Büyük veri dosyaları Google Drive'da tutulmaktadır.

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

Videolardan kare çıkarma (bulanık ve tekrar eden kareler otomatik elenir):

```bash
python kareleri_cikar.py --aralik 1.0
```

Çıktı: `03_kareler/<video_adı>/` klasörleri ve kare kaynaklarını listeleyen `kare_listesi.csv`.
Eğitim ve test kümeleri bu liste kullanılarak **video bazında** ayrılır; böylece aynı sahne
hem eğitimde hem testte yer almaz.

## İlerleme

- [x] Yöntem seçimi (SAM 3 → YOLO) ve tek telefon mimarisi
- [x] Etiketleme kılavuzu
- [x] Kare çıkarma betiği
- [ ] Saha veri toplama
- [ ] Etiketleme
- [ ] Ön işleme hattı
- [ ] YOLO eğitimi
- [ ] Telefon uygulaması ve sesli uyarı
- [ ] Gerçek dünya testi
