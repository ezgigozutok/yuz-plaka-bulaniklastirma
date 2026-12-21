"""Video işlem raporunun sayaç, özet ve dosya çıktıları."""

import csv
import json

import pytest

import video_rapor as R


def rapor():
    return R.VideoRaporu(
        girdi="girdi.mp4", cikti="cikti.mp4", ayar="parcali_640", yontem="gauss",
        cihaz="cpu", fps=25.0, genislik=1920, yukseklik=1080, toplam_kare=100,
        algilama_araligi=3, esikler={"yuz": 0.1, "plaka": 0.2}, takip_acik=True,
    )


def test_sure_bicimlendir():
    assert R.sure_bicimlendir(0) == "00:00:00"
    assert R.sure_bicimlendir(3661) == "01:01:01"
    assert R.sure_bicimlendir(-5) == "00:00:00"


def test_kare_sayaclari_ve_benzersiz_izler():
    r = rapor()
    r.kare_ekle(0, 0.0, [
        {"sinif": "yuz", "iz_id": 1, "kaynak": "tespit"},
        {"sinif": "plaka", "iz_id": 2, "kaynak": "tespit"},
    ], True, 20)
    r.kare_ekle(1, 0.04, [
        {"sinif": "yuz", "iz_id": 1, "kaynak": "takip"},
        {"sinif": "yuz", "iz_id": 3, "kaynak": "takip"},
    ], False, 5)
    assert r.islenen_kare == 2
    assert r.model_cagrisi == 1
    assert r.benzersiz_yuz == 2 and r.benzersiz_plaka == 1
    assert r.yuz_kare_toplami == 3 and r.plaka_kare_toplami == 1
    assert r.modelden_kutu_toplami == 2 and r.takipten_kutu_toplami == 2
    assert r.ortalama_islem_ms == pytest.approx(12.5)
    assert r.isleme_fps == pytest.approx(80)
    assert r.ilerleme == 0.02


def test_tamamla_ve_insan_ozeti(monkeypatch):
    r = rapor()
    r.kare_ekle(0, 0, [], True, 10)
    monkeypatch.setattr(R.time, "perf_counter", lambda: r._baslama_monotonik + 2)
    r.tamamla()
    assert r.durum == "tamamlandı" and r.bitis_utc
    assert r.toplam_islem_saniye == 2
    assert "1/100 kare" in r.insan_ozeti()


def test_basarisiz_rapor_hata_turunu_saklar():
    r = rapor()
    r.basarisiz(ValueError("bozuk"))
    assert r.durum == "hata"
    assert r.hata == "ValueError: bozuk"


def test_sozluk_json_serilestirilebilir():
    r = rapor()
    r.kare_ekle(5, 0.2, [], False, 1.23456)
    veri = r.sozluk()
    assert veri["kareler"][0]["islem_ms"] == 1.235
    json.dumps(veri, ensure_ascii=False)
    assert "kareler" not in r.sozluk(kareleri_ekle=False)


def test_json_yaz_atomik(tmp_path):
    r = rapor()
    r.kare_ekle(0, 0, [], True, 1)
    hedef = tmp_path / "alt" / "rapor.json"
    assert R.json_yaz(r, str(hedef)) == str(hedef)
    veri = json.loads(hedef.read_text(encoding="utf-8"))
    assert veri["girdi"] == "girdi.mp4"
    assert len(veri["kareler"]) == 1
    assert not (hedef.parent / ".rapor.json.gecici").exists()


def test_csv_yaz_excel_uyumlu(tmp_path):
    r = rapor()
    r.kare_ekle(3, 0.12, [{"sinif": "yuz", "kaynak": "tespit"}], True, 5)
    hedef = tmp_path / "rapor.csv"
    R.csv_yaz(r, str(hedef))
    with hedef.open(encoding="utf-8-sig", newline="") as f:
        satirlar = list(csv.DictReader(f))
    assert satirlar[0]["kare_no"] == "3"
    assert satirlar[0]["yuz"] == "1"
    assert satirlar[0]["model_calisti"] == "True"


def test_iz_id_yoksa_benzersiz_sayilmaz():
    r = rapor()
    r.kare_ekle(0, 0, [{"sinif": "yuz"}, {"sinif": "plaka", "iz_id": "x"}], True, 1)
    assert r.benzersiz_yuz == 0 and r.benzersiz_plaka == 0


def test_bos_rapor_oranlari_sifir():
    r = rapor()
    assert r.ortalama_islem_ms == 0
    assert r.isleme_fps == 0
    assert r.sozluk()["ilerleme"] == 0
