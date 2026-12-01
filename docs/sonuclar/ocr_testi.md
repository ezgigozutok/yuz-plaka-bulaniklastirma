# Okunabilirlik testi (OCR)

OCR: EasyOCR, metin bulma adımı olmadan doğrudan tanıma; kesit plaka kutusunun %20 fazlası, 3 kat büyütülmüş. Bulanıklaştırmada kutular prototipteki gibi %15 genişletilmiştir.

## 1. Yapay Türk plakaları

6 genişlikte 30'ar plaka, toplam 180 plaka (rastgelelik tohumu 42, yazı tipi: LiberationSans-Bold.ttf).

| Yöntem | Açıklama | Tam okunma % | Karakter doğruluğu % |
|---|---|---|---|
| orijinal | Bulanıklaştırma yok | 27,2 | 72,6 |
| eski_gauss_0.5 | Düzeltme öncesi Gaussian (5. hafta): çekirdek = kısa kenar × 0,5 | 0,0 | 4,3 |
| gauss_0.5 | Gaussian, çekirdek = kenar × 0,5 | 0,0 | 5,8 |
| gauss_1.0 | Gaussian, çekirdek = kenar × 1,0 (varsayılan) | 0,0 | 5,9 |
| piksel_8 | Pikselleştirme, uzun kenarda 8 blok | 0,0 | 3,4 |
| piksel_4 | Pikselleştirme, uzun kenarda 4 blok | 0,0 | 1,1 |

Plaka genişliğine göre karakter doğruluğu % (parantez içinde tam okunma %):

| Yöntem | 30 px | 50 px | 80 px | 120 px | 200 px | 320 px |
|---|---|---|---|---|---|---|
| orijinal | 4,0 (0,0) | 81,0 (23,3) | 88,7 (43,3) | 85,8 (33,3) | 88,8 (33,3) | 87,4 (30,0) |
| eski_gauss_0.5 | 2,7 (0,0) | 1,8 (0,0) | 8,2 (0,0) | 2,3 (0,0) | 4,9 (0,0) | 5,6 (0,0) |
| gauss_0.5 | 6,2 (0,0) | 5,5 (0,0) | 8,8 (0,0) | 4,1 (0,0) | 2,8 (0,0) | 7,6 (0,0) |
| gauss_1.0 | 3,9 (0,0) | 5,1 (0,0) | 7,0 (0,0) | 4,5 (0,0) | 6,5 (0,0) | 8,7 (0,0) |
| piksel_8 | 4,0 (0,0) | 1,9 (0,0) | 2,7 (0,0) | 2,7 (0,0) | 4,5 (0,0) | 4,8 (0,0) |
| piksel_4 | 1,8 (0,0) | 0,5 (0,0) | 1,8 (0,0) | 1,8 (0,0) | 0,4 (0,0) | 0,4 (0,0) |

![OCR karakter doğruluğu](ocr_testi.png)

![Örnek kesitler](ocr_ornek.png)

Notlar:

- Karakter doğruluğu, OCR rastgele karakterler ürettiğinde de sıfırın biraz üstünde çıkabilir; bulanık plakalardaki %10'un altındaki değerler okunabilirlik anlamına gelmez.
- Orijinal plakalarda tam okunma oranının düşük olması OCR'ın O/0, I/1 gibi benzer karakterleri karıştırmasından kaynaklanır; bu yüzden karakter doğruluğu daha bilgilendiricidir.
- OCR bulanık yazıyı okumada insandan zayıftır. Düzeltme öncesi ayar (eski_gauss_0.5), 7. haftada büyük plakalarda gözle okunabildiği görüldüğü için karşılaştırmaya eklenmiştir; sonuçları ocr_ornek.png ile birlikte yorumlanmalıdır. OCR'ın okuyamaması tek başına yeterli kanıt değildir, görsel kontrolü tamamlar.
