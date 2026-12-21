# Video anonimleştirme

`src/video_anonimlestir.py`, videolardaki yüz ve plakaları tespit eder, kareler arasında
takip eder ve seçilen yöntemle anonimleştirir. Görüntü prototipiyle aynı model, sınıf
eşikleri ve bulanıklaştırma kodu kullanıldığı için fotoğraf ve video çıktıları aynı gizlilik
politikasına uyar.

## Neden takip kullanılıyor?

YOLO modelini videonun her karesinde çalıştırmak doğru fakat pahalıdır. Örneğin 30 FPS'lik
bir dakikalık video 1.800 model çağrısı gerektirir. Varsayılan `--algilama-araligi 3`
ayarında model üç karede bir çalışır; iki ara karede son yüz ve plaka kutuları hareket
tahminiyle ilerletilir. Böylece aynı video yaklaşık 600 model çağrısıyla işlenir.

Takipçi bir yüz tanıma veya kişi teşhis sistemi değildir. Yalnızca şu bilgileri geçici olarak
bellekte tutar:

- Nesne sınıfı (`yuz` veya `plaka`)
- Son kutu koordinatları
- Son iki ölçümden hesaplanan kutu hızı
- Güven ve kaçırılan model turu sayısı

Video bittiğinde bu durum bellekten atılır. Raporlarda biyometrik özellik veya görüntü
parçası saklanmaz.

## Hızlı başlangıç

Proje ana klasöründeyken bağımlılıkları ve modeli hazırlayın:

```bash
pip install -r requirements.txt
python src/model_indir.py
```

Tek video:

```bash
python src/video_anonimlestir.py video.mp4
```

Bir klasördeki bütün videolar:

```bash
python src/video_anonimlestir.py videolar/
```

Alt klasörleri de tara ve bir dosya hata verirse diğerlerine devam et:

```bash
python src/video_anonimlestir.py videolar/ --ozyinelemeli --devam-et
```

Çıktılar varsayılan olarak `outputs/video/` altında oluşur:

```text
outputs/video/
├── video_anonim.mp4
├── video_anonim.json
└── video_anonim.csv
```

## Tespit ayarları

Fotoğraf prototipinde kullanılan üç hazır ayar video için de geçerlidir:

| Ayar | Mod | Model girişi | Kullanım |
|---|---|---:|---|
| `tam_640` | Tam görüntü | 640 px | Hızın öncelikli olduğu büyük/yakın nesneler |
| `tam_1280` | Tam görüntü | 1280 px | Varsayılan, küçük nesnelerde daha güçlü |
| `parcali_640` | Örtüşen parçalar + tam görüntü | 640 px | Büyük çözünürlük ve uzaktaki nesneler |

Örnek:

```bash
python src/video_anonimlestir.py video.mp4 --ayar parcali_640
```

Yüz ve plaka güven eşikleri ayrı ayrı değiştirilebilir:

```bash
python src/video_anonimlestir.py video.mp4 --esik-yuz 0.15 --esik-plaka 0.20
```

Düşük eşik daha fazla nesneyi yakalar fakat yanlış pozitifleri artırabilir. Gizlilik odaklı
bir uygulamada kaçırılan gerçek nesne, gereksiz bulanıklaştırmadan daha yüksek risk taşıdığı
için eşikleri yükseltmeden önce örnek video elle kontrol edilmelidir.

## Takip ayarları

### Algılama aralığı

```bash
python src/video_anonimlestir.py video.mp4 --algilama-araligi 5
```

Değer büyüdükçe model daha seyrek çalışır ve hız artar. Hızlı kamera hareketi, sahne kesmesi
veya çok küçük nesneler varsa `1`–`3`; sabit kamerada yavaş hareket varsa `3`–`5` önerilir.

### Eşleştirme

Takipçi aynı sınıftaki kutuları iki ölçütle eşleştirir:

1. Kesişim/birleşim oranı (IoU)
2. Kutu boyutuyla normalize edilmiş merkez uzaklığı

```bash
python src/video_anonimlestir.py video.mp4 \
  --takip-iou 0.20 \
  --takip-merkez 1.25 \
  --maks-kayip 3
```

`--maks-kayip`, model nesneyi tekrar bulamazsa kutunun kaç model turu tutulacağını belirler.
Yüksek değer kısa kapanmalarda gizliliği korur; nesne sahneden çıktığında birkaç kare fazla
bulanıklık bırakabilir.

Takibi tamamen kapatmak için model her karede çalışmalıdır:

```bash
python src/video_anonimlestir.py video.mp4 --takipsiz --algilama-araligi 1
```

Program takip kapalıyken daha büyük algılama aralığını kabul etmez; aksi hâlde modelin
çalışmadığı kareler anonimleştirilmeden çıkardı.

## Bulanıklaştırma

Gaussian yöntem varsayılandır:

```bash
python src/video_anonimlestir.py video.mp4 --yontem gauss
```

Mozaik/pikselleştirme:

```bash
python src/video_anonimlestir.py video.mp4 --yontem piksel
```

Model kutusunun kenarında açık piksel kalmaması için kutu varsayılan olarak her yönde %15
büyütülür. Bu değer değiştirilebilir:

```bash
python src/video_anonimlestir.py video.mp4 --genisletme 0.20
```

`--guc`, Gaussian için çekirdek oranını; piksel yöntemi için uzun kenardaki blok sayısını
belirler. Varsayılanlar `bulaniklastir.py` içindeki test edilmiş değerlerdir.

## Zaman aralığı ve önizleme

Uzun videonun yalnızca 10–30. saniyelerini işlemek:

```bash
python src/video_anonimlestir.py video.mp4 --baslangic 10 --bitis 30
```

Anonim görüntü üzerine sınıf, güven ve kutu çizmek:

```bash
python src/video_anonimlestir.py video.mp4 --etiketler
```

`--etiketler` geliştirme ve görsel kontrol içindir. Teslim edilecek gizlilik çıktısında kutu
etiketleri istenmiyorsa bu seçenek kullanılmamalıdır.

## Donanım seçimi

CPU:

```bash
python src/video_anonimlestir.py video.mp4 --cihaz cpu
```

Apple Silicon:

```bash
python src/video_anonimlestir.py video.mp4 --cihaz mps
```

İlk NVIDIA GPU:

```bash
python src/video_anonimlestir.py video.mp4 --cihaz 0
```

Seçenek verilmezse Ultralytics kullanılabilir cihazı otomatik belirler.

## Güvenli dosya yazımı

Video doğrudan hedef dosyaya yazılmaz. Aynı klasörde gizli bir geçici dosya oluşturulur ve
bütün kareler başarıyla tamamlandıktan sonra hedef ada atomik olarak taşınır. İşlem yarıda
kesilirse geçici dosya silinir; önceki geçerli çıktı korunur.

Var olan çıktının yanlışlıkla değiştirilmesini önlemek için program varsayılan olarak üzerine
yazmaz. Bilinçli olarak değiştirmek için:

```bash
python src/video_anonimlestir.py video.mp4 --uzerine-yaz
```

MP4/MOV için önce H.264 (`avc1`), bulunamazsa MPEG-4 (`mp4v`) denenir. AVI ve WebM için
uzantıya uygun alternatif kodek sırası vardır. Kullanılabilir kodekler OpenCV kurulumuna ve
işletim sistemine bağlıdır.

## Raporlar

JSON raporu çalışma ayarlarını, genel özeti ve her karenin zaman çizelgesini içerir. Önemli
alanlar:

| Alan | Açıklama |
|---|---|
| `durum` | `çalışıyor`, `tamamlandı` veya `hata` |
| `model_cagrisi` | YOLO'nun kaç karede çalıştığı |
| `benzersiz_yuz` | Takip kimliklerine göre yaklaşık yüz sayısı |
| `benzersiz_plaka` | Takip kimliklerine göre yaklaşık plaka sayısı |
| `modelden_kutu_toplami` | Model ölçümünden gelen kutular |
| `takipten_kutu_toplami` | Ara karelerde tahmin edilen kutular |
| `ortalama_islem_ms` | Kare başına ortalama işlem süresi |
| `isleme_fps` | Donanıma bağlı işleme hızı |

CSV raporunda her kare için zaman, yüz/plaka sayısı, modelin çalışıp çalışmadığı ve işlem
süresi bulunur. `utf-8-sig` kodlaması sayesinde Windows Excel'de Türkçe karakterler doğru
açılır.

Raporları kapatmak için:

```bash
python src/video_anonimlestir.py video.mp4 --json-yok --csv-yok
```

Hata oluşursa mümkün olduğu sürece `durum: hata`, hata türü ve o ana kadar işlenen kareler
JSON/CSV raporuna yazılır.

## Ses kanalı

OpenCV `VideoWriter` yalnızca görüntü karelerini yazar. Bu nedenle anonim video ses içermez.
Kaynak ses kişisel veri barındırabilir; otomatik olarak kopyalanmaması güvenli varsayılandır.
Sesin korunması gerekiyorsa konuşma ve kişisel bilgi riski ayrıca değerlendirildikten sonra
FFmpeg veya bir video düzenleyiciyle bilinçli olarak birleştirilmelidir.

## Gizlilik kontrol listesi

1. Çıktıyı normal hızda ve mümkünse kare kare kontrol edin.
2. Ayna, ekran ve yansımalardaki yüz/plakaları inceleyin.
3. Sahne kesmelerinde takip kutularının doğru nesnede kaldığını doğrulayın.
4. Çok küçük, eğik veya kısmen kapalı nesnelerde `parcali_640` deneyin.
5. Kaçırma varsa eşikleri düşürün veya algılama aralığını azaltın.
6. Gerekmiyorsa kaynak sesi çıktıya geri eklemeyin.
7. Kaynak ve çıktıları erişim kontrollü klasörde saklayın.

Hiçbir otomatik tespit sistemi bütün yüz ve plakaları garanti edemez. Üretim veya kamusal
paylaşım öncesi insan kontrolü gereklidir.

## Testler

Video özelliğinin testleri gerçek model veya kişisel veri gerektirmez. Sahte model, okuyucu
ve yazıcılarla tespit sıklığı, takip, eşikler, atomik çıktı, raporlama ve hata yolları sınanır:

```bash
python -m pytest -q tests/test_takip.py
python -m pytest -q tests/test_video_io.py tests/test_video_rapor.py
python -m pytest -q tests/test_video_anonimlestir.py
python -m pytest -q tests
```

Gerçek video denemesinde model dosyası ve sistemde çalışan bir video kodeki gerekir.
