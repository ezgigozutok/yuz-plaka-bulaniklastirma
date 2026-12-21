"""Gradio arayüzünün üretim tespit ve anonimleştirme hattıyla entegrasyonu."""

import numpy as np
import pytest

import arayuz_demo as A


def _ornek_rgb():
    # RGB kanalları farklı: arayüzün RGB <-> BGR dönüşümü de doğrulanır.
    img = np.zeros((80, 120, 3), dtype=np.uint8)
    img[..., 0] = 20
    img[..., 1] = 80
    img[..., 2] = 160
    rng = np.random.default_rng(42)
    img[20:60, 30:90] = rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)
    return img


def test_arayuz_uretim_hattini_kullanir(monkeypatch):
    gelen = {}
    sahte_model = object()
    monkeypatch.setattr(A, "modeli_al", lambda: sahte_model)

    def sahte_tespit(model, goruntu, mod, esik, cihaz, imgsz):
        gelen.update(model=model, goruntu=goruntu.copy(), mod=mod, esik=esik,
                     cihaz=cihaz, imgsz=imgsz)
        return [
            {"sinif": "yuz", "kutu": [30, 20, 60, 60], "guven": 0.9},
            {"sinif": "plaka", "kutu": [65, 30, 90, 50], "guven": 0.4},
            {"sinif": "plaka", "kutu": [5, 5, 20, 15], "guven": 0.1},
        ]

    monkeypatch.setattr(A.T, "tespit", sahte_tespit)
    rgb = _ornek_rgb()
    anonim, kutulu, ozet = A.arayuz_isle(
        rgb, 0.25, 0.30, "parcali_640", "Pikselleştirme (mozaik)", True, "CPU"
    )

    assert gelen["model"] is sahte_model
    assert (gelen["mod"], gelen["imgsz"], gelen["cihaz"]) == ("parcali", 640, "cpu")
    assert gelen["esik"] == 0.05
    assert np.array_equal(gelen["goruntu"][0, 0], rgb[0, 0][::-1])       # RGB -> BGR
    assert anonim.shape == rgb.shape and kutulu.shape == rgb.shape
    assert not np.array_equal(anonim[20:60, 30:90], rgb[20:60, 30:90])
    assert "1 yüz" in ozet and "1 plaka" in ozet and "parcali_640" in ozet


def test_kutu_onizlemesi_kapatilabilir(monkeypatch):
    monkeypatch.setattr(A, "modeli_al", lambda: object())
    monkeypatch.setattr(A.T, "tespit", lambda *_args, **_kwargs: [])
    rgb = _ornek_rgb()
    anonim, kutulu, ozet = A.arayuz_isle(
        rgb, 0.2, 0.3, "tam_1280", "Gaussian bulanıklık", False
    )
    assert kutulu is None
    assert np.array_equal(anonim, rgb)
    assert "0 yüz" in ozet and "0 plaka" in ozet


@pytest.mark.parametrize(
    "degistirilecek,deger,mesaj",
    [
        ("goruntu", None, "görüntü"),
        ("yuz", -0.1, "Yüz eşiği"),
        ("plaka", 1.1, "Plaka eşiği"),
        ("ayar", "bilinmeyen", "tespit ayarı"),
        ("yontem", "bilinmeyen", "bulanıklaştırma"),
    ],
)
def test_gecersiz_girdi_acik_hata_verir(degistirilecek, deger, mesaj):
    args = {
        "goruntu": _ornek_rgb(), "yuz": 0.2, "plaka": 0.3,
        "ayar": "tam_640", "yontem": "Gaussian bulanıklık",
    }
    args[degistirilecek] = deger
    with pytest.raises(A.ArayuzHatasi, match=mesaj):
        A.arayuz_isle(args["goruntu"], args["yuz"], args["plaka"],
                      args["ayar"], args["yontem"])


def test_dusuk_kullanici_esigi_modele_iletilir(monkeypatch):
    monkeypatch.setattr(A, "modeli_al", lambda: object())
    esikler = []

    def sahte_tespit(_model, _goruntu, _mod, esik, _cihaz, imgsz):
        esikler.append((esik, imgsz))
        return []

    monkeypatch.setattr(A.T, "tespit", sahte_tespit)
    A.arayuz_isle(_ornek_rgb(), 0.02, 0.3, "tam_640", "Gaussian bulanıklık")
    assert esikler == [(0.02, 640)]
