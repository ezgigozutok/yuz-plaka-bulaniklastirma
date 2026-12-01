"""8. hafta eklemeleri: Windows'ta Türkçe karakterli yollar, FG-10 (CSV), FG-13 (çıktı biçimi),
prototipin ayarı esikler.json'dan okuması, gereksinim tablosu ve OCR testinin metin karşılaştırması."""
import json
import numpy as np
import ortak
import anonimlestir as A
import degerlendir as D
import ocr_testi as O


def test_turkce_karakterli_yol(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    dosya = str(tmp_path / "Masaüstü_fotoğraf_şçğ.png")
    assert ortak.goruntu_yaz(dosya, img)
    assert np.array_equal(ortak.goruntu_oku(dosya), img)              # PNG kayıpsız


def test_okunamayan_dosya_none_doner(tmp_path):
    bozuk = tmp_path / "bozuk.jpg"
    bozuk.write_bytes(b"bu bir goruntu degil")
    assert ortak.goruntu_oku(str(bozuk)) is None
    assert ortak.goruntu_oku(str(tmp_path / "olmayan.jpg")) is None
    (tmp_path / "bos.jpg").write_bytes(b"")
    assert ortak.goruntu_oku(str(tmp_path / "bos.jpg")) is None


def test_cikti_girdiyle_ayni_bicimde():
    assert A.cikti_adi("klasor/foto.png", "anonim") == "foto_anonim.png"
    assert A.cikti_adi("FOTO.JPEG", "anonim") == "FOTO_anonim.jpeg"
    assert A.cikti_adi("a.webp", "kutular") == "a_kutular.webp"
    assert A.cikti_adi("a.tiff", "anonim") == "a_anonim.jpg"            # desteklenmeyen -> JPG


def test_csv_satirlari():
    t = [{"sinif": "yuz", "kutu": [1, 2, 3, 4], "guven": 0.9},
         {"sinif": "plaka", "kutu": [5, 6, 7, 8], "guven": 0.4}]
    satirlar = A.csv_satirlari("x/foto.jpg", t)
    assert len(satirlar) == 2 and satirlar[1]["sinif"] == "plaka" and satirlar[1]["x2"] == 7
    assert A.csv_satirlari("x/bos.jpg", []) == [{"dosya": "bos.jpg", "sinif": "(tespit yok)"}]
    assert set(satirlar[0]) == set(A.CSV_ALANLARI)


def test_yan_yana_boyutu():
    a = np.zeros((10, 20, 3), np.uint8)
    assert A.yan_yana(a, a).shape == (10, 20 + 8 + 20, 3)


def test_ayar_esikler_dosyasindan_okunur(tmp_path, monkeypatch):
    dosya = tmp_path / "esikler.json"
    monkeypatch.setattr(ortak, "ESIK_DOSYASI", str(dosya))
    assert ortak.ayar_yukle() == ("tam_1280", ("tam", 1280))            # dosya yok -> varsayılan
    dosya.write_text(json.dumps({"mod": "parcali", "secilen": {"yuz": 0.1, "plaka": 0.1}}), encoding="utf-8")
    assert ortak.ayar_yukle()[0] == "tam_1280"                          # 5. hafta biçimi -> varsayılan
    dosya.write_text(json.dumps({"ayar": "parcali_640", "secilen": {"yuz": 0.1, "plaka": 0.1}}), encoding="utf-8")
    assert ortak.ayar_yukle() == ("parcali_640", ("parcali", 640))


def test_eski_tespit_dosya_adlari_okunur(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "OUTPUTS", str(tmp_path))
    (tmp_path / "tespitler_parcali.json").write_text(json.dumps({"kayitlar": []}), encoding="utf-8")
    (tmp_path / "tespitler_tam_1280.json").write_text(json.dumps({"kayitlar": [], "ayar": "tam_1280"}),
                                                      encoding="utf-8")
    assert sorted(D.tespit_dosyalari_yukle()) == ["parcali_640", "tam_1280"]


def test_gereksinim_satirlari():
    S = {"sinif_sonuc": {"yuz": D.metrik(77, 23, 23), "plaka": D.metrik(95, 10, 5)}, "sure_ms": 900,
         "gt": [{"sinif": "yuz", "senaryo": "S2", "bulundu": False},
                {"sinif": "yuz", "senaryo": "S1", "bulundu": True}]}
    satirlar = {s[0]: s for s in D.gereksinim_satirlari(S, "cpu")}
    assert satirlar["FOG-1"][3].startswith("✗") and "S2 hariç 1,000" in satirlar["FOG-1"][2]
    assert satirlar["FOG-2"][3].startswith("✓")
    assert satirlar["FOG-3"][3].startswith("◐")                          # yüz P 0,77 < 0,80, plaka P 0,90
    assert satirlar["FOG-6"][3].startswith("✓")
    assert D.gereksinim_satirlari(S, "cuda:0")[3][3].startswith("○")     # GPU'da ölçülen süre FOG-6'yı kanıtlamaz


def test_ocr_metin_karsilastirma():
    assert O.duzenleme_uzakligi("49DP066", "LE49DP06618") == 0          # kenardaki fazladan karakterler ceza almaz
    assert O.duzenleme_uzakligi("ABC", "XBC") == 1
    assert O.karakter_dogrulugu("", "34ABC12") == 0.0
    assert O.temizle("tr 34 abc-12") == "34ABC12"


def test_yapay_plaka_kutusu_dogru_yerde():
    import random
    sahne, kutu = O.sahneye_yerlestir(O.plaka_ciz("34 ABC 123"), 120, random.Random(0))
    x1, y1, x2, y2 = kutu
    assert x2 - x1 == 120 and 0 <= x1 < x2 <= sahne.shape[1] and 0 <= y1 < y2 <= sahne.shape[0]
    plaka = sahne[y1:y2, x1:x2]
    assert plaka.mean() > sahne.mean()                                  # beyaz plaka gri zeminden açık


def test_bulanik_plaka_degisir_disari_dokunmaz():
    import random
    sahne, kutu = O.sahneye_yerlestir(O.plaka_ciz("34 ABC 123"), 120, random.Random(0))
    for yontem in O.YONTEMLER:
        sonuc = O.uygula(sahne, kutu, yontem)
        assert sonuc[:5].tolist() == sahne[:5].tolist()                 # kutudan uzak pikseller aynı
        if yontem != "orijinal":
            x1, y1, x2, y2 = kutu
            assert not np.array_equal(sonuc[y1:y2, x1:x2], sahne[y1:y2, x1:x2])
