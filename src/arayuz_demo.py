"""Gradio tabanlı yüz ve plaka anonimleştirme arayüzü.

Arayüz, komut satırı prototipiyle aynı tespit ve bulanıklaştırma hattını kullanır:
    görüntü -> tespit.py -> sınıf bazlı eşik -> bulaniklastir.py -> anonim görüntü

Çalıştırma (proje ana klasöründeyken):
    python src/arayuz_demo.py
    python src/arayuz_demo.py --no-browser
    python src/arayuz_demo.py --server-name 0.0.0.0 --server-port 7860

Model yalnızca ilk görüntü işlendiğinde yüklenir ve sonraki isteklerde bellekte tutulur.
"""

import argparse
import time
from functools import lru_cache

import cv2
import numpy as np

import tespit as T
from bulaniklastir import anonimlestir
from ortak import AYARLAR, ayar_yukle, esikleri_yukle


YONTEMLER = {"Gaussian bulanıklık": "gauss", "Pikselleştirme (mozaik)": "piksel"}
CIHAZLAR = {"Otomatik": None, "CPU": "cpu", "Apple MPS": "mps", "NVIDIA GPU 0": "0"}


class ArayuzHatasi(ValueError):
    """Kullanıcıya gösterilebilecek girdi veya çalışma zamanı hatası."""


@lru_cache(maxsize=1)
def modeli_al():
    """Ağır YOLO modelini ilk istekte bir kez yükle."""
    try:
        return T.model_yukle()
    except SystemExit as hata:
        # model_yukle komut satırı için SystemExit kullanıyor; web sunucusunu kapatma.
        raise ArayuzHatasi(str(hata)) from hata


def _oran(deger, ad):
    """Gradio'dan gelen eşik değerini doğrulanmış float'a çevir."""
    try:
        deger = float(deger)
    except (TypeError, ValueError) as hata:
        raise ArayuzHatasi(f"{ad} sayısal olmalı.") from hata
    if not 0 <= deger <= 1:
        raise ArayuzHatasi(f"{ad} 0 ile 1 arasında olmalı.")
    return deger


def arayuz_isle(goruntu_rgb, esik_yuz, esik_plaka, ayar_adi, yontem_adi,
                 kutulari_goster=True, cihaz_adi="Otomatik"):
    """Bir RGB görüntüyü anonimleştir; anonim görüntü, kutulu önizleme ve özet döndür.

    Bu fonksiyon Gradio bileşenlerinden bağımsızdır. Böylece model gerektirmeyen birim
    testlerinde sahte tespit fonksiyonlarıyla doğrulanabilir.
    """
    if goruntu_rgb is None:
        raise ArayuzHatasi("Önce bir görüntü yükleyin.")
    if not isinstance(goruntu_rgb, np.ndarray) or goruntu_rgb.ndim not in (2, 3):
        raise ArayuzHatasi("Görüntü biçimi desteklenmiyor.")
    if ayar_adi not in AYARLAR:
        raise ArayuzHatasi(f"Bilinmeyen tespit ayarı: {ayar_adi}")
    if yontem_adi not in YONTEMLER:
        raise ArayuzHatasi(f"Bilinmeyen bulanıklaştırma yöntemi: {yontem_adi}")
    if cihaz_adi not in CIHAZLAR:
        raise ArayuzHatasi(f"Bilinmeyen cihaz: {cihaz_adi}")

    esikler = {
        "yuz": _oran(esik_yuz, "Yüz eşiği"),
        "plaka": _oran(esik_plaka, "Plaka eşiği"),
    }
    mod, imgsz = AYARLAR[ayar_adi]

    # Gradio RGB, OpenCV ve projenin geri kalanı BGR kullanır.
    if goruntu_rgb.ndim == 2:
        goruntu_bgr = cv2.cvtColor(goruntu_rgb, cv2.COLOR_GRAY2BGR)
    elif goruntu_rgb.shape[2] == 4:
        goruntu_bgr = cv2.cvtColor(goruntu_rgb, cv2.COLOR_RGBA2BGR)
    elif goruntu_rgb.shape[2] == 3:
        goruntu_bgr = cv2.cvtColor(goruntu_rgb, cv2.COLOR_RGB2BGR)
    else:
        raise ArayuzHatasi("Görüntü 1, 3 veya 4 renk kanalına sahip olmalı.")

    baslangic = time.perf_counter()
    model = modeli_al()
    # Kullanıcı 0.05'in altında bir eşik seçerse modelden o tespitleri de iste.
    ham_esik = min(0.05, esikler["yuz"], esikler["plaka"])
    ham = T.tespit(model, goruntu_bgr, mod, ham_esik, CIHAZLAR[cihaz_adi], imgsz=imgsz)
    tespitler = T.esik_uygula(ham, esikler)
    sonuc_bgr = anonimlestir(goruntu_bgr, tespitler, YONTEMLER[yontem_adi])
    gecen_ms = (time.perf_counter() - baslangic) * 1000

    anonim_rgb = cv2.cvtColor(sonuc_bgr, cv2.COLOR_BGR2RGB)
    kutulu_rgb = None
    if kutulari_goster:
        kutulu_rgb = cv2.cvtColor(T.kutulari_ciz(goruntu_bgr, tespitler), cv2.COLOR_BGR2RGB)

    yuz_sayisi = sum(t["sinif"] == "yuz" for t in tespitler)
    plaka_sayisi = sum(t["sinif"] == "plaka" for t in tespitler)
    ozet = (
        f"**{yuz_sayisi} yüz**, **{plaka_sayisi} plaka** anonimleştirildi  \n"
        f"Ayar: `{ayar_adi}` · yöntem: `{YONTEMLER[yontem_adi]}` · "
        f"işlem süresi: **{gecen_ms:.0f} ms**"
    )
    return anonim_rgb, kutulu_rgb, ozet


def arayuz_olustur():
    """Gradio bileşenlerini oluştur. Import, test ve CLI kullanımlarında yan etki üretmez."""
    try:
        import gradio as gr
    except ImportError as hata:
        raise SystemExit("Gradio kurulu değil. Kurun: pip install -r requirements.txt") from hata

    varsayilan_ayar, _ = ayar_yukle()
    varsayilan_esikler = esikleri_yukle()

    with gr.Blocks(title="Yüz ve Plaka Anonimleştirme") as demo:
        gr.Markdown(
            "# Yüz ve Plaka Anonimleştirme\n"
            "Görüntüde bulunan yüz ve plakaları projenin doğrulanmış YOLO + OpenCV hattıyla gizler. "
            "İşlem bu bilgisayarda yapılır; arayüz paylaşım modu açılmadıkça görüntü başka bir sunucuya gönderilmez."
        )
        with gr.Row():
            girdi = gr.Image(type="numpy", image_mode="RGB", label="Orijinal görüntü")
            cikti = gr.Image(type="numpy", image_mode="RGB", label="Anonimleştirilmiş görüntü", interactive=False)

        with gr.Accordion("Tespit ve bulanıklaştırma ayarları", open=True):
            with gr.Row():
                esik_yuz = gr.Slider(0, 1, value=varsayilan_esikler["yuz"], step=0.01,
                                      label="Yüz güven eşiği")
                esik_plaka = gr.Slider(0, 1, value=varsayilan_esikler["plaka"], step=0.01,
                                        label="Plaka güven eşiği")
            with gr.Row():
                ayar = gr.Dropdown(list(AYARLAR), value=varsayilan_ayar, label="Tespit ayarı")
                yontem = gr.Radio(list(YONTEMLER), value="Gaussian bulanıklık", label="Gizleme yöntemi")
                cihaz = gr.Dropdown(list(CIHAZLAR), value="Otomatik", label="Çalıştırma cihazı")
            kutular = gr.Checkbox(value=True, label="Tespit kutularını önizlemede göster")

        calistir = gr.Button("Yüzleri ve plakaları anonimleştir", variant="primary")
        durum = gr.Markdown()
        kutulu = gr.Image(type="numpy", image_mode="RGB", label="Tespit önizlemesi", interactive=False)

        girdiler = [girdi, esik_yuz, esik_plaka, ayar, yontem, kutular, cihaz]
        calistir.click(arayuz_isle, inputs=girdiler, outputs=[cikti, kutulu, durum])

    return demo


def main():
    ap = argparse.ArgumentParser(description="Yüz ve plaka anonimleştirme web arayüzü")
    ap.add_argument("--server-name", default="127.0.0.1", help="varsayılan: yalnızca bu bilgisayar")
    ap.add_argument("--server-port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="geçici herkese açık Gradio bağlantısı oluştur")
    ap.add_argument("--no-browser", action="store_true", help="tarayıcıyı otomatik açma")
    args = ap.parse_args()

    arayuz_olustur().queue().launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        inbrowser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
