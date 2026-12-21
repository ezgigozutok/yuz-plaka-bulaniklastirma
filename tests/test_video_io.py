"""Video giriş/çıkış yardımcıları."""

from pathlib import Path
import os

import numpy as np
import pytest

import video_io as V


class SahteCapture:
    def __init__(self, _yol, kareler=None, acik=True, fps=25.0, boyut=(64, 48), sayi=None):
        self.kareler = list(kareler or [])
        self.acik = acik
        self.fps = fps
        self.boyut = boyut
        self.sayi = len(self.kareler) if sayi is None else sayi
        self.konum = 0
        self.kapandi = False

    def isOpened(self):
        return self.acik

    def get(self, ozellik):
        import cv2
        return {
            cv2.CAP_PROP_FRAME_WIDTH: self.boyut[0],
            cv2.CAP_PROP_FRAME_HEIGHT: self.boyut[1],
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_COUNT: self.sayi,
        }.get(ozellik, 0)

    def set(self, _ozellik, deger):
        self.konum = int(deger)
        return True

    def read(self):
        if self.konum >= len(self.kareler):
            return False, None
        kare = self.kareler[self.konum]
        self.konum += 1
        return True, kare.copy()

    def release(self):
        self.kapandi = True


class SahteWriter:
    def __init__(self, yol, _fourcc, _fps, _boyut, acik=True):
        self.yol = yol
        self.acik = acik
        self.kareler = []
        self.kapandi = False

    def isOpened(self):
        return self.acik

    def write(self, kare):
        self.kareler.append(kare.copy())
        # VideoYazici tamamla geçici dosyanın varlığını doğrular.
        Path(self.yol).touch()

    def release(self):
        self.kapandi = True


def kareler(n=5, boyut=(64, 48)):
    w, h = boyut
    return [np.full((h, w, 3), i, np.uint8) for i in range(n)]


def test_video_dosyalari_bul(tmp_path):
    (tmp_path / "b.MP4").touch()
    (tmp_path / "a.mov").touch()
    (tmp_path / "not.txt").touch()
    alt = tmp_path / "alt"
    alt.mkdir()
    (alt / "c.avi").touch()
    assert [Path(p).name for p in V.video_dosyalari_bul(str(tmp_path))] == ["a.mov", "b.MP4"]
    assert len(V.video_dosyalari_bul(str(tmp_path), True)) == 3
    assert V.video_dosyalari_bul(str(tmp_path / "a.mov")) == [str(tmp_path / "a.mov")]


def test_video_dosyalari_hatalari(tmp_path):
    with pytest.raises(V.VideoHatasi, match="bulunamadı"):
        V.video_dosyalari_bul(str(tmp_path / "yok"))
    metin = tmp_path / "a.txt"
    metin.touch()
    with pytest.raises(V.VideoHatasi, match="Desteklenmeyen"):
        V.video_dosyalari_bul(str(metin))


def test_cikti_adi_guvenli():
    yol = V.cikti_yolu_olustur("klasör/benim video (1).MOV", "out")
    assert yol == os.path.join("out", "benim_video__1_anonim.mp4")
    assert V.cikti_yolu_olustur("x.mp4", "out", "sonuc", "avi").endswith("x_sonuc.avi")


def test_kodek_adaylari():
    assert "mp4v" in V.kodek_adaylari(".mp4")
    assert V.kodek_adaylari(".bilinmeyen") == ("mp4v",)


def test_kare_araligi():
    bilgi = V.VideoBilgisi("x", 100, 50, 25.0, 250, 10.0)
    assert V.kare_araligi(bilgi) == (0, 250)
    assert V.kare_araligi(bilgi, 2.0, 4.0) == (50, 100)
    assert V.kare_araligi(bilgi, 20.0) == (250, 250)
    with pytest.raises(V.VideoHatasi):
        V.kare_araligi(bilgi, -1)
    with pytest.raises(V.VideoHatasi):
        V.kare_araligi(bilgi, 4, 3)


def test_video_bilgisi():
    cap = SahteCapture("x", kareler(10), fps=20, boyut=(64, 48))
    b = V.video_bilgisi_oku(cap, "x")
    assert b.boyut == (64, 48)
    assert b.kare_sayisi == 10
    assert b.sure_saniye == 0.5
    assert b.saniyeden_kareye(0.25) == 5
    assert b.kareden_saniyeye(5) == 0.25


@pytest.mark.parametrize("fps,boyut", [(0, (64, 48)), (float("nan"), (64, 48)), (25, (0, 48))])
def test_gecersiz_video_bilgisi(fps, boyut):
    cap = SahteCapture("x", [], fps=fps, boyut=boyut)
    with pytest.raises(V.VideoHatasi):
        V.video_bilgisi_oku(cap, "x")


def test_okuyucu_aralik_ve_kapanma():
    cap = SahteCapture("x", kareler(10), fps=2)
    with V.VideoOkuyucu("x", baslangic=1.0, bitis=3.0, capture_factory=lambda _: cap) as okuyucu:
        sonuc = list(okuyucu)
        assert okuyucu.beklenen_kare_sayisi == 4
    assert [no for no, _ in sonuc] == [2, 3, 4, 5]
    assert cap.kapandi


def test_okuyucu_acilmazsa_hata():
    cap = SahteCapture("x", acik=False)
    with pytest.raises(V.VideoHatasi, match="açılamadı"):
        V.VideoOkuyucu("x", capture_factory=lambda _: cap)
    assert cap.kapandi


def test_kareyi_bgr_yap():
    gri = np.zeros((10, 20), np.float32)
    sonuc = V.kareyi_bgr_yap(gri, (20, 10))
    assert sonuc.shape == (10, 20, 3) and sonuc.dtype == np.uint8
    bgra = np.zeros((10, 20, 4), np.uint8)
    assert V.kareyi_bgr_yap(bgra, (20, 10)).shape[2] == 3
    with pytest.raises(V.VideoHatasi, match="boyutu değişti"):
        V.kareyi_bgr_yap(np.zeros((5, 20, 3), np.uint8), (20, 10))


def test_yazici_tamamlaninca_atomik_tasir(tmp_path):
    olusan = []

    def fabrika(*args):
        writer = SahteWriter(*args)
        olusan.append(writer)
        return writer

    hedef = tmp_path / "sonuc.mp4"
    with V.VideoYazici(str(hedef), 25, (20, 10), writer_factory=fabrika, kodekler=("mp4v",)) as yazici:
        yazici.yaz(np.zeros((10, 20, 3), np.uint8))
    assert hedef.exists()
    assert yazici.kare_sayisi == 1 and yazici.kodek == "mp4v"
    assert olusan[0].kapandi
    assert not yazici.gecici.exists()


def test_yazici_hata_halinde_geciciyi_siler(tmp_path):
    hedef = tmp_path / "sonuc.mp4"
    with pytest.raises(RuntimeError):
        with V.VideoYazici(str(hedef), 25, (20, 10), writer_factory=SahteWriter, kodekler=("mp4v",)) as yazici:
            yazici.yaz(np.zeros((10, 20, 3), np.uint8))
            raise RuntimeError("dur")
    assert not hedef.exists() and not yazici.gecici.exists()


def test_yazici_kodek_fallback(tmp_path):
    durumlar = iter([False, True])
    olusan = []

    def fabrika(*args):
        writer = SahteWriter(*args, acik=next(durumlar))
        olusan.append(writer)
        return writer

    yazici = V.VideoYazici(str(tmp_path / "x.mp4"), 25, (20, 10), writer_factory=fabrika,
                           kodekler=("avc1", "mp4v"))
    assert yazici.kodek == "mp4v"
    assert olusan[0].kapandi
    yazici.iptal()


def test_yazici_hic_kodek_acilmazsa_hata(tmp_path):
    def kapali(*args):
        return SahteWriter(*args, acik=False)

    with pytest.raises(V.VideoHatasi, match="kodekler"):
        V.VideoYazici(str(tmp_path / "x.mp4"), 25, (20, 10), writer_factory=kapali,
                      kodekler=("aaaa", "bbbb"))


def test_yazici_bos_tamamlanamaz(tmp_path):
    yazici = V.VideoYazici(str(tmp_path / "x.mp4"), 25, (20, 10), writer_factory=SahteWriter,
                           kodekler=("mp4v",))
    with pytest.raises(V.VideoHatasi, match="Hiç kare"):
        yazici.tamamla()
