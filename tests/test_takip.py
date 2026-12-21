"""Video kutu takipçisinin eşleştirme, hareket ve hata davranışları."""

import numpy as np
import pytest

import takip as T


def tespit(sinif="yuz", kutu=(10, 10, 30, 30), guven=0.9):
    return {"sinif": sinif, "kutu": list(kutu), "guven": guven}


def test_kutu_geometrisi():
    assert T.kutu_alani([0, 0, 10, 5]) == 50
    assert T.kutu_alani([10, 10, 0, 0]) == 0
    assert T.kutu_iou([0, 0, 10, 10], [5, 5, 15, 15]) == pytest.approx(25 / 175)
    assert T.kutu_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0
    assert T.kutu_merkezi([0, 0, 10, 20]) == (5, 10)
    assert T.normalize_merkez_uzakligi([0, 0, 10, 10], [0, 0, 10, 10]) == 0


def test_kutu_sinirla_ve_gecerlilik():
    assert T.kutu_sinirla([-5, 30, 20, 10], 100, 80) == [0, 10, 20, 30]
    assert T.gecerli_kutu([1, 2, 10, 20])
    assert not T.gecerli_kutu([1, 2, 1, 20])
    assert not T.gecerli_kutu([1, 2, float("nan"), 20])
    assert not T.gecerli_kutu(None)
    assert not T.gecerli_kutu([1, 2, 3])


def test_ilk_tespit_iz_olusturur():
    takipci = T.KutuTakipci()
    sonuc = takipci.guncelle([tespit()], 0, (100, 80))
    assert len(sonuc) == 1
    assert sonuc[0]["iz_id"] == 1
    assert sonuc[0]["kaynak"] == "tespit"
    assert takipci.olusturulan_iz_sayisi == 1


def test_ayni_nesne_yeni_iz_acmaz():
    takipci = T.KutuTakipci()
    takipci.guncelle([tespit(kutu=(10, 10, 30, 30))], 0, (100, 80))
    sonuc = takipci.guncelle([tespit(kutu=(12, 10, 32, 30))], 1, (100, 80))
    assert [s["iz_id"] for s in sonuc] == [1]
    assert sonuc[0]["kutu"] == [12, 10, 32, 30]
    assert takipci.izler[0].eslesme_sayisi == 2


def test_siniflar_birbiriyle_eslesmez():
    takipci = T.KutuTakipci()
    takipci.guncelle([tespit("yuz")], 0, (100, 80))
    sonuc = takipci.guncelle([tespit("plaka")], 1, (100, 80))
    assert len(sonuc) == 2
    assert {s["sinif"] for s in sonuc} == {"yuz", "plaka"}
    assert takipci.olusturulan_iz_sayisi == 2


def test_hiz_ara_kareye_tasinir():
    ayar = T.TakipAyarlari(hiz_yumusatma=0.0, hiz_sonumleme=1.0, guven_sonumleme=1.0)
    takipci = T.KutuTakipci(ayar)
    takipci.guncelle([tespit(kutu=(10, 10, 30, 30))], 0, (200, 100))
    takipci.guncelle([tespit(kutu=(15, 10, 35, 30))], 1, (200, 100))
    sonuc = takipci.tahmin_et(2, (200, 100))
    assert sonuc[0]["kutu"] == [20, 10, 40, 30]
    assert sonuc[0]["kaynak"] == "takip"


def test_tahmin_goruntu_sinirinda_kalir():
    ayar = T.TakipAyarlari(hiz_yumusatma=0.0, hiz_sonumleme=1.0)
    takipci = T.KutuTakipci(ayar)
    takipci.guncelle([tespit(kutu=(70, 10, 90, 30))], 0, (100, 80))
    takipci.guncelle([tespit(kutu=(80, 10, 100, 30))], 1, (100, 80))
    sonuc = takipci.tahmin_et(2, (100, 80))
    assert sonuc[0]["kutu"][2] == 100


def test_kayip_iz_belirlenen_sure_sonra_silinir():
    takipci = T.KutuTakipci(T.TakipAyarlari(maks_kayip=1))
    takipci.guncelle([tespit()], 0, (100, 80))
    assert len(takipci.guncelle([], 3, (100, 80))) == 1
    assert takipci.guncelle([], 6, (100, 80)) == []


def test_gecersiz_tespitler_yoksayilir():
    takipci = T.KutuTakipci()
    bozuk = [
        None,
        {},
        {"sinif": "yuz", "kutu": [1, 2, 1, 3], "guven": 1},
        {"sinif": "yuz", "kutu": [1, 2, 3, 4], "guven": "x"},
        {"sinif": "yuz", "kutu": [1, 2, 3, 4], "guven": np.nan},
    ]
    assert takipci.guncelle(bozuk, 0, (100, 80)) == []


def test_guven_kirpilir():
    takipci = T.KutuTakipci()
    sonuc = takipci.guncelle([tespit(guven=4.2)], 0, (100, 80))
    assert sonuc[0]["guven"] == 1.0


def test_merkez_eslesmesi_hizli_harekette_iou_yokken_calısir():
    takipci = T.KutuTakipci(T.TakipAyarlari(iou_esigi=0.5, merkez_esigi=2.0))
    takipci.guncelle([tespit(kutu=(10, 10, 30, 30))], 0, (200, 100))
    sonuc = takipci.guncelle([tespit(kutu=(35, 10, 55, 30))], 1, (200, 100))
    assert len(sonuc) == 1 and sonuc[0]["iz_id"] == 1


def test_iki_nesne_bire_bir_eslesir():
    takipci = T.KutuTakipci()
    takipci.guncelle([
        tespit(kutu=(10, 10, 30, 30)),
        tespit(kutu=(60, 10, 80, 30)),
    ], 0, (100, 80))
    sonuc = takipci.guncelle([
        tespit(kutu=(12, 10, 32, 30)),
        tespit(kutu=(58, 10, 78, 30)),
    ], 1, (100, 80))
    assert {s["iz_id"] for s in sonuc} == {1, 2}
    assert takipci.olusturulan_iz_sayisi == 2


def test_sifirla_kimlikleri_bastan_baslatir():
    takipci = T.KutuTakipci()
    takipci.guncelle([tespit()], 0, (100, 80))
    takipci.sifirla()
    sonuc = takipci.guncelle([tespit()], 0, (100, 80))
    assert sonuc[0]["iz_id"] == 1
    assert takipci.olusturulan_iz_sayisi == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"iou_esigi": -0.1}, {"iou_esigi": 1.1}, {"merkez_esigi": -1},
        {"maks_kayip": -1}, {"hiz_yumusatma": 1.1}, {"guven_sonumleme": -0.1},
    ],
)
def test_gecersiz_ayar_reddedilir(kwargs):
    with pytest.raises(ValueError):
        T.TakipAyarlari(**kwargs)


def test_kareler_sirali_olmali():
    takipci = T.KutuTakipci()
    takipci.guncelle([tespit()], 5, (100, 80))
    with pytest.raises(ValueError, match="artan"):
        takipci.tahmin_et(4, (100, 80))


def test_video_boyutu_degismez():
    takipci = T.KutuTakipci()
    takipci.guncelle([tespit()], 0, (100, 80))
    with pytest.raises(ValueError, match="boyutu değişemez"):
        takipci.tahmin_et(1, (120, 80))
