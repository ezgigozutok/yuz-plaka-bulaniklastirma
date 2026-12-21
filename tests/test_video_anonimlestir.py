"""Video anonimleştirme işlem hattı ve CLI çekirdeği."""

from pathlib import Path

import numpy as np
import pytest

import video_anonimlestir as V
from video_io import VideoBilgisi, VideoHatasi


def desenli_kare(no=0, boyut=(80, 60)):
    w, h = boyut
    rng = np.random.default_rng(no)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def ayarlar(**kwargs):
    temel = dict(
        ayar_adi="tam_640", esik_yuz=0.2, esik_plaka=0.3,
        algilama_araligi=3, takip_acik=True,
    )
    temel.update(kwargs)
    return V.VideoAyarlari(**temel)


def test_video_ayarlari_ortak_ayari_cozer():
    a = ayarlar()
    assert a.mod_ve_imgsz == ("tam", 640)
    assert a.esikler == {"yuz": 0.2, "plaka": 0.3}
    assert a.cihaz_adi == "otomatik"


@pytest.mark.parametrize(
    "degisiklik",
    [
        {"ayar_adi": "yok"}, {"esik_yuz": -1}, {"esik_plaka": 2},
        {"yontem": "yok"}, {"algilama_araligi": 0},
        {"takip_acik": False, "algilama_araligi": 2},
        {"takip_iou": 2}, {"takip_merkez": -1}, {"maks_kayip": -1},
        {"genisletme": 2}, {"bulaniklik_gucu": 0}, {"baslangic": -1},
        {"baslangic": 2, "bitis": 1},
    ],
)
def test_gecersiz_ayarlar_reddedilir(degisiklik):
    with pytest.raises(ValueError):
        ayarlar(**degisiklik)


def test_model_belirlenen_aralikta_calisir(monkeypatch):
    cagrilar = []

    def sahte_tespit(model, kare, mod, esik, cihaz, imgsz):
        cagrilar.append((model, mod, esik, cihaz, imgsz, int(kare[0, 0, 0])))
        x = 10 + len(cagrilar)
        return [{"sinif": "yuz", "kutu": [x, 10, x + 20, 30], "guven": 0.9}]

    monkeypatch.setattr(V.T, "tespit", sahte_tespit)
    islemci = V.VideoAnonimlestirici("model", ayarlar(cihaz="cpu"))
    sonuclar = [islemci.kare_isle(np.full((60, 80, 3), i, np.uint8), i) for i in range(7)]
    assert [s.model_calisti for s in sonuclar] == [True, False, False, True, False, False, True]
    assert len(cagrilar) == 3
    assert all(c[1:5] == ("tam", 0.05, "cpu", 640) for c in cagrilar)
    assert all(s.tespitler for s in sonuclar)  # ara karelerde takip sürüyor


def test_sinif_esigi_uygulanir(monkeypatch):
    monkeypatch.setattr(V.T, "tespit", lambda *_args, **_kwargs: [
        {"sinif": "yuz", "kutu": [10, 10, 30, 30], "guven": 0.1},
        {"sinif": "yuz", "kutu": [35, 10, 55, 30], "guven": 0.8},
        {"sinif": "plaka", "kutu": [10, 35, 40, 50], "guven": 0.25},
    ])
    sonuc = V.VideoAnonimlestirici(object(), ayarlar()).kare_isle(desenli_kare(), 0)
    assert len(sonuc.tespitler) == 1
    assert sonuc.tespitler[0]["sinif"] == "yuz"


def test_anonimlestirme_orijinali_degistirmez(monkeypatch):
    monkeypatch.setattr(V.T, "tespit", lambda *_args, **_kwargs: [
        {"sinif": "yuz", "kutu": [20, 15, 50, 45], "guven": 0.9},
    ])
    kare = desenli_kare()
    kopya = kare.copy()
    sonuc = V.VideoAnonimlestirici(object(), ayarlar()).kare_isle(kare, 0)
    assert np.array_equal(kare, kopya)
    assert not np.array_equal(sonuc.anonim_kare[15:45, 20:50], kare[15:45, 20:50])


def test_takipsiz_her_karede_model(monkeypatch):
    sayac = []
    monkeypatch.setattr(V.T, "tespit", lambda *_args, **_kwargs: sayac.append(1) or [])
    islemci = V.VideoAnonimlestirici(object(), ayarlar(takip_acik=False, algilama_araligi=1))
    for no in range(4):
        islemci.kare_isle(desenli_kare(no), no)
    assert len(sayac) == 4


def test_etiketler_anonim_kareye_cizilir(monkeypatch):
    monkeypatch.setattr(V.T, "tespit", lambda *_args, **_kwargs: [
        {"sinif": "yuz", "kutu": [20, 15, 50, 45], "guven": 0.9},
    ])
    monkeypatch.setattr(V.T, "kutulari_ciz", lambda goruntu, _tespitler: np.zeros_like(goruntu))
    sonuc = V.VideoAnonimlestirici(object(), ayarlar(etiketler=True)).kare_isle(desenli_kare(), 0)
    assert not sonuc.anonim_kare.any()


def test_sifirla_yeni_videoda_ilk_karede_modeli_calistirir(monkeypatch):
    sayac = []
    monkeypatch.setattr(V.T, "tespit", lambda *_args, **_kwargs: sayac.append(1) or [])
    islemci = V.VideoAnonimlestirici(object(), ayarlar())
    islemci.kare_isle(desenli_kare(), 100)
    islemci.kare_isle(desenli_kare(), 101)
    islemci.sifirla()
    islemci.kare_isle(desenli_kare(), 50)
    assert len(sayac) == 2


@pytest.mark.parametrize("kare", [None, np.zeros((10, 10)), np.zeros((1, 10, 3)), np.zeros((10, 10, 4))])
def test_gecersiz_kare_reddedilir(kare):
    with pytest.raises(VideoHatasi):
        V.VideoAnonimlestirici(object(), ayarlar()).kare_isle(kare, 0)


class SahteOkuyucu:
    son = None

    def __init__(self, yol, baslangic=0, bitis=None):
        self.yol, self.baslangic, self.bitis = yol, baslangic, bitis
        self.kareler = [desenli_kare(i) for i in range(5)]
        self.bilgi = VideoBilgisi(yol, 80, 60, 10.0, 5, 0.5)
        self.beklenen_kare_sayisi = 5
        self.kapandi = False
        SahteOkuyucu.son = self

    def __iter__(self):
        return iter(enumerate(self.kareler))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.kapandi = True


class SahteYazici:
    son = None

    def __init__(self, yol, fps, boyut):
        self.yol, self.fps, self.boyut = yol, fps, boyut
        self.kareler = []
        self.kapandi = False
        SahteYazici.son = self

    def yaz(self, kare):
        self.kareler.append(kare.copy())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.kapandi = True


def test_video_isle_uçtan_uca_sahte_io(monkeypatch, tmp_path):
    monkeypatch.setattr(V.T, "tespit", lambda *_args, **_kwargs: [
        {"sinif": "yuz", "kutu": [20, 15, 50, 45], "guven": 0.9},
    ])
    ilerlemeler = []
    cikti = str(tmp_path / "sonuc.mp4")
    rapor = V.video_isle(
        "girdi.mp4", cikti, object(), ayarlar(),
        ilerleme=lambda r: ilerlemeler.append(r.islenen_kare),
        okuyucu_factory=SahteOkuyucu,
        yazici_factory=SahteYazici,
    )
    assert rapor.durum == "tamamlandı"
    assert rapor.islenen_kare == 5 and rapor.model_cagrisi == 2
    assert ilerlemeler == [1, 2, 3, 4, 5]
    assert len(SahteYazici.son.kareler) == 5
    assert SahteOkuyucu.son.kapandi and SahteYazici.son.kapandi
    assert (tmp_path / "sonuc.json").exists()
    assert (tmp_path / "sonuc.csv").exists()


def test_varolan_cikti_korunur(tmp_path):
    cikti = tmp_path / "var.mp4"
    cikti.write_bytes(b"eski")
    with pytest.raises(VideoHatasi, match="zaten var"):
        V.video_isle("girdi.mp4", str(cikti), object(), ayarlar(),
                     okuyucu_factory=SahteOkuyucu, yazici_factory=SahteYazici)
    assert cikti.read_bytes() == b"eski"


def test_uzerine_yaz_izni(monkeypatch, tmp_path):
    monkeypatch.setattr(V.T, "tespit", lambda *_args, **_kwargs: [])
    cikti = tmp_path / "var.mp4"
    cikti.write_bytes(b"eski")
    rapor = V.video_isle("girdi.mp4", str(cikti), object(), ayarlar(uzerine_yaz=True),
                         okuyucu_factory=SahteOkuyucu, yazici_factory=SahteYazici)
    assert rapor.islenen_kare == 5


def test_rapor_yollari():
    assert V.rapor_yollari("/x/a.video.mp4") == ("/x/a.video.json", "/x/a.video.csv")


def test_raporlar_kapatilabilir(monkeypatch, tmp_path):
    monkeypatch.setattr(V.T, "tespit", lambda *_args, **_kwargs: [])
    cikti = str(tmp_path / "sonuc.mp4")
    V.video_isle("girdi.mp4", cikti, object(), ayarlar(json_raporu=False, csv_raporu=False),
                 okuyucu_factory=SahteOkuyucu, yazici_factory=SahteYazici)
    assert not (tmp_path / "sonuc.json").exists()
    assert not (tmp_path / "sonuc.csv").exists()


def test_islem_hatasi_rapora_yazilir(monkeypatch, tmp_path):
    def patla(*_args, **_kwargs):
        raise RuntimeError("model bozuk")

    monkeypatch.setattr(V.T, "tespit", patla)
    cikti = str(tmp_path / "sonuc.mp4")
    with pytest.raises(RuntimeError, match="model bozuk"):
        V.video_isle("girdi.mp4", cikti, object(), ayarlar(),
                     okuyucu_factory=SahteOkuyucu, yazici_factory=SahteYazici)
    import json
    veri = json.loads((tmp_path / "sonuc.json").read_text(encoding="utf-8"))
    assert veri["durum"] == "hata"
    assert "model bozuk" in veri["hata"]


def test_konsol_ilerleme_periyodu(capsys):
    bilgi = VideoBilgisi("x", 80, 60, 10, 10, 1)
    r = V.rapor_olustur("x", "y", bilgi, 10, ayarlar())
    yaz = V.KonsolIlerleme(her_kare=3)
    for no in range(5):
        r.kare_ekle(no, no / 10, [], no % 3 == 0, 1)
        yaz(r)
    cikti = capsys.readouterr().out
    assert "1/10" in cikti and "4/10" in cikti


def test_video_grubu_devam_etmezse_ilk_hatada_durur(monkeypatch, tmp_path):
    cagrilar = []

    def sahte_isle(girdi, *_args, **_kwargs):
        cagrilar.append(girdi)
        raise VideoHatasi("bozuk")

    monkeypatch.setattr(V, "video_isle", sahte_isle)
    raporlar, hatalar = V.video_grubunu_isle(
        ["a.mp4", "b.mp4"], str(tmp_path), object(), ayarlar(), devam_et=False
    )
    assert raporlar == [] and len(hatalar) == 1
    assert cagrilar == ["a.mp4"]


def test_video_grubu_devam_secenegi(monkeypatch, tmp_path):
    cagrilar = []

    def sahte_isle(girdi, *_args, **_kwargs):
        cagrilar.append(girdi)
        raise VideoHatasi("bozuk")

    monkeypatch.setattr(V, "video_isle", sahte_isle)
    _, hatalar = V.video_grubunu_isle(
        ["a.mp4", "b.mp4"], str(tmp_path), object(), ayarlar(), devam_et=True
    )
    assert len(hatalar) == 2 and cagrilar == ["a.mp4", "b.mp4"]
