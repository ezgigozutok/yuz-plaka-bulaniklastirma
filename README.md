# Görüntülerde Yüz ve Plaka Bilgilerini Otomatik Bulanıklaştırma Sistemi

Fırat Üniversitesi Bilgisayar Mühendisliği Tasarım dersi (2026–2027) kapsamında geliştirdiğimiz takım projesi. **Ekip 44**

## Proje hakkında

Sistem, verilen bir görüntüdeki insan yüzlerini ve araç plakalarını önceden eğitilmiş bir YOLO26 modeliyle tespit ediyor ve bu bölgeleri OpenCV ile bulanıklaştırıyor. Görüntünün geri kalanı değiştirilmiyor.

![İşlem akışı](docs/sekiller/islem_akisi.png)

## Ekip

- Ceren KILIÇ
- Sena KILIÇOĞLU
- Ezgi GÖZÜTOK

## Haftalık durum

| Hafta | Proje lideri | Yapılanlar |
|---|---|---|
| 1 | Ceren KILIÇ | Problem tanımı, yöntem seçimi, iş paketleri |
| 2 | Ezgi GÖZÜTOK | Gereksinim analizi, işlem akışı, test senaryoları |
| 3 | Sena KILIÇOĞLU | Test görüntüleri, ön işleme, model kurulumu |
| 4 | Ceren KILIÇ | Veri setleri (PP4AV, WIDER FACE), 320 görüntülük test seti, model kurulumu |
| 5 | Ezgi GÖZÜTOK | Toplu tespit, parçalı tespit, precision/recall ve eşik seçimi, hata analizi, bulanıklaştırma, uçtan uca prototip |
| 6 | Sena KILIÇOĞLU | Küçük yüz, S7 ve doğrulama çalışmalarının planlanması |
| 7 | Ceren KILIÇ | S9 yanlış tespit incelemesi, küçük yüz denemesi (varsayılan ayar: tam görüntü, 1280 px), bulanıklaştırma karşılaştırması ve hata düzeltmesi, S7 Türk plakası testi |
| 8 | Ezgi GÖZÜTOK | Yeni ayarla yeniden değerlendirme ve eşik seçimi, OCR okunabilirlik testi, açık gereksinimlerin kapatılması (FG-5, FG-10, FG-13, Windows), final rapor ve demo |

Haftalık raporlar `docs/raporlar/` klasöründe.

## Klasör yapısı

```
├── docs/
│   ├── raporlar/     haftalık raporlar ve gereksinim analizi
│   ├── sonuclar/     değerlendirme tabloları ve grafikleri (degerlendir.py üretir)
│   ├── video_anonimlestirme.md  video kullanımı, takip ve gizlilik rehberi
│   └── sekiller/     şekiller ve diyagramlar
├── src/              kaynak kodlar (ayrıntı: src/README.md)
├── tests/            birim testleri
├── data/             test görüntüleri (depoya yüklenmiyor)
└── requirements.txt  kullanılan kütüphaneler
```

## Kurulum

Komutlar Windows (Komut İstemi / PowerShell), macOS ve Linux'ta aynıdır; proje ana klasöründe çalıştırın.

```bash
pip install -r requirements.txt

# Model (YOLO26m Face & License-Plate v3.0.0, ~130 MB, depoya yüklenmiyor)
python src/model_indir.py
```

## Çalıştırma

```bash
# 1) Test verisi (bir kez)
python src/veri_indir.py
python src/veri_hazirla.py

# 2) Modeli test setinde çalıştır: prototipin ayarı (tam_1280) + 5. haftanın ayarı (parcali_640).
#    Apple M serisinde --cihaz mps daha hızlı; GPU'suz süre ölçümü (FOG-6) için --cihaz cpu
python src/toplu_tespit.py

# 3) Precision / recall, eşik seçimi, hata analizi, gereksinim kontrolü -> docs/sonuclar/ozet.md
#    Seçilen ayar ve eşikler docs/sonuclar/esikler.json'a yazılır; prototip bunları kullanır
python src/degerlendir.py

# 4) Kendi fotoğrafını anonimleştir -> outputs/anonim/ (+ tespitler.csv)
python src/anonimlestir.py foto.jpg --kutular --yan-yana
python src/anonimlestir.py klasor/ --esik-yuz 0.3 --esik-plaka 0.3   # eşikleri elle değiştir

# 5) Yerel web arayüzünü aç (varsayılan: http://127.0.0.1:7860)
python src/arayuz_demo.py

# 6) Videodaki yüz ve plakaları tespit + takip ederek anonimleştir
python src/video_anonimlestir.py video.mp4
python src/video_anonimlestir.py videolar/ --ozyinelemeli --devam-et

# 7) Okunabilirlik (OCR) testi -> docs/sonuclar/ocr_testi.md
#    Ayrıca kurulur: pip install easyocr. EasyOCR, opencv-python-headless'i de kurar; bundan sonra
#    etiketle.py / fp_incele.py pencere açamazsa: pip uninstall -y opencv-python-headless
#    ve ardından pip install --force-reinstall opencv-python
python src/ocr_testi.py            # yapay plakalar, veri gerektirmez
python src/ocr_testi.py --gercek   # + test setindeki gerçek plakalar

# Testler (model ve veri gerektirmez)
python -m pytest -q tests
```

Web arayüzünde yüz/plaka eşikleri, tam veya parçalı tespit, Gaussian/piksel yöntemi ve
çalıştırma cihazı seçilebilir. Model ilk işlemde yüklenir; yüklenen görüntü varsayılan olarak
yalnızca yerel bilgisayarda işlenir. Aynı ağdaki cihazlardan erişim veya geçici Gradio paylaşım
bağlantısı için sırasıyla `--server-name 0.0.0.0` ve `--share` seçenekleri kullanılabilir.

Video aracı modeli belirli aralıklarla çalıştırır ve ara karelerde yüz/plaka kutularını hareket
tahminiyle takip eder. MP4 çıktısının yanında JSON işlem özeti ve kare bazlı CSV raporu üretir;
tek dosya, klasör, zaman aralığı, CPU/MPS/GPU ve Gaussian/piksel seçeneklerini destekler.
Ayrıntılı kullanım ve gizlilik notları: [`docs/video_anonimlestirme.md`](docs/video_anonimlestirme.md).
OpenCV ses kanalı yazmadığından video çıktısı sessizdir.

S7 (Türk plakası) için fotoğrafları `data/turk_plaka/` içine koyup `python src/etiketle.py`, ardından
`python src/etiketle.py --test-setine-ekle` çalıştırın; sonraki toplu tespit S7'yi de içerir.

## Veri ve gizlilik

Test görüntüleri yüz ve plaka gibi kişisel veriler içerdiği için bu depoya yüklenmiyor (6698 sayılı KVKK). `data/` klasörü yalnızca yerel çalışma için kullanılıyor.
