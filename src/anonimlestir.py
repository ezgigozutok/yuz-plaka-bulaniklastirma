"""
Uçtan uca anonimleştirme (prototip) - İP16

Görüntü oku -> yüz ve plakaları tespit et -> sınıf bazlı eşik uygula -> bulanıklaştır -> kaydet

Çalıştırma (proje ana klasöründeyken):
    python src/anonimlestir.py foto.jpg
    python src/anonimlestir.py klasor/ --yontem piksel
    python src/anonimlestir.py foto.jpg --kutular            # yanına tespit kutulu hâlini de kaydeder
    python src/anonimlestir.py foto.jpg --yan-yana           # orijinal | anonim karşılaştırması (demo için)
    python src/anonimlestir.py foto.jpg --esik-yuz 0.3       # eşiği elle değiştir (FG-5)

Tespit ayarı ve eşikler: degerlendir.py çalıştırıldıysa docs/sonuclar/esikler.json'daki seçilen ayar
ve eşikler kullanılır. Böylece prototip, değerlendirmede ölçülen ayarla birebir aynı çalışır. Dosyada
ayar yoksa tam görüntü + 1280 px giriş (6-7. hafta küçük yüz denemesinde seçilen ayar), eşik yoksa
model kartındaki eşikler (yüz 0.222, plaka 0.263) kullanılır. --mod, --imgsz, --esik-yuz ve
--esik-plaka ile hepsi elle değiştirilebilir.

8. hafta eklemeleri (Ezgi GÖZÜTOK), Gereksinim ve Paydaş Analizi'nde açık kalanlar:
    FG-5  : Eşikler komut satırından ayarlanabiliyor (--esik-yuz, --esik-plaka).
    FG-10 : Her görüntünün tespitleri (sınıf, kutu, güven) çıktı klasöründeki tespitler.csv'ye yazılıyor.
            Okunamayan ve hiç tespit içermeyen dosyalar da kayda geçiyor (P4, P6: işlemlerin kaydı).
    FG-13 : Çıktı, girdiyle aynı biçimde kaydediliyor (foto.png -> foto_anonim.png).
    FOG-10: Windows'ta Türkçe karakterli yollar (ör. Masaüstü/fotoğraf.jpg) artık okunabiliyor.
    FOG-6 : Sonunda görüntü başına ortalama süre ve cihaz yazdırılıyor.

Çıktı: outputs/anonim/<dosya_adı>_anonim.<girdinin uzantısı> ve outputs/anonim/tespitler.csv
"""

import os
import sys
import csv
import time
import argparse
import numpy as np

import tespit as T
from bulaniklastir import anonimlestir
from ortak import OUTPUTS, esikleri_yukle, ayar_yukle, goruntu_oku, goruntu_yaz

UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CSV_ALANLARI = ["dosya", "sinif", "x1", "y1", "x2", "y2", "guven"]


def dosyalari_bul(girdi):
    if os.path.isdir(girdi):
        return [os.path.join(girdi, f) for f in sorted(os.listdir(girdi)) if f.lower().endswith(UZANTILAR)]
    return [girdi]


def cikti_adi(dosya, ek):
    """FG-13: çıktı girdiyle aynı biçimde. Desteklenmeyen bir uzantı gelirse JPG'ye düşer."""
    ad, uzanti = os.path.splitext(os.path.basename(dosya))
    uzanti = uzanti.lower() if uzanti.lower() in UZANTILAR else ".jpg"
    return f"{ad}_{ek}{uzanti}"


def csv_satirlari(dosya, tespitler):
    """FG-10: her tespit bir satır. Tespit yoksa da tek satır yazılır; böylece hangi dosyanın
    işlendiği ve sonucun 'hiçbir şey bulunmadı' olduğu kayıtta görünür."""
    ad = os.path.basename(dosya)
    if not tespitler:
        return [{"dosya": ad, "sinif": "(tespit yok)"}]
    return [{"dosya": ad, "sinif": t["sinif"], "x1": t["kutu"][0], "y1": t["kutu"][1],
             "x2": t["kutu"][2], "y2": t["kutu"][3], "guven": t["guven"]} for t in tespitler]


def yan_yana(orijinal, anonim, ayrac=8):
    """Demo için: orijinal | anonim, aralarında beyaz bir şerit."""
    serit = np.full((orijinal.shape[0], ayrac, 3), 255, np.uint8)
    return np.hstack([orijinal, serit, anonim])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi", help="görüntü dosyası veya klasör")
    ap.add_argument("--mod", choices=["tam", "parcali"], default=None, help="varsayılan: esikler.json'daki ayar")
    ap.add_argument("--imgsz", type=int, default=None, help="modelin giriş boyutu (varsayılan: esikler.json)")
    ap.add_argument("--esik-yuz", type=float, default=None, help="yüz için güven eşiği (0-1)")
    ap.add_argument("--esik-plaka", type=float, default=None, help="plaka için güven eşiği (0-1)")
    ap.add_argument("--yontem", choices=["gauss", "piksel"], default="gauss")
    ap.add_argument("--kutular", action="store_true", help="tespit kutularının çizildiği hâlini de kaydet")
    ap.add_argument("--yan-yana", action="store_true", help="orijinal | anonim karşılaştırmasını da kaydet")
    ap.add_argument("--cikti", default=os.path.join(OUTPUTS, "anonim"))
    ap.add_argument("--cihaz", default=None, help="cpu, mps (Apple) veya 0 (NVIDIA)")
    args = ap.parse_args()

    for ad, deger in (("--esik-yuz", args.esik_yuz), ("--esik-plaka", args.esik_plaka)):
        if deger is not None and not 0 <= deger <= 1:
            sys.exit(f"{ad} 0 ile 1 arasında olmalı (verilen: {deger}).")

    dosyalar = dosyalari_bul(args.girdi)
    if not dosyalar:
        sys.exit("Görüntü bulunamadı.")

    _, (mod, imgsz) = ayar_yukle()
    mod, imgsz = args.mod or mod, args.imgsz or imgsz
    esikler = esikleri_yukle()
    if args.esik_yuz is not None:
        esikler["yuz"] = args.esik_yuz
    if args.esik_plaka is not None:
        esikler["plaka"] = args.esik_plaka
    print(f"Eşikler: {esikler}  |  mod: {mod}, giriş {imgsz} px  |  yöntem: {args.yontem}")

    model = T.model_yukle()
    T.ham_tahmin(model, [np.zeros((64, 64, 3), np.uint8)], 0.5, args.cihaz, imgsz=imgsz)  # ısınma turu
    os.makedirs(args.cikti, exist_ok=True)
    kayit, sureler = [], []
    for dosya in dosyalar:
        img = goruntu_oku(dosya)
        if img is None:
            print(f"  ! Okunamadı: {dosya} (iPhone HEIC ise JPG olarak dışa aktarın)")
            kayit.append({"dosya": os.path.basename(dosya), "sinif": "(okunamadı)"})
            continue
        bas = time.time()
        tespitler = T.esik_uygula(T.tespit(model, img, mod, 0.05, args.cihaz, imgsz=imgsz), esikler)
        sonuc = anonimlestir(img, tespitler, args.yontem)
        sure = (time.time() - bas) * 1000
        sureler.append(sure)

        goruntu_yaz(os.path.join(args.cikti, cikti_adi(dosya, "anonim")), sonuc)
        if args.kutular:
            goruntu_yaz(os.path.join(args.cikti, cikti_adi(dosya, "kutular")), T.kutulari_ciz(img, tespitler))
        if args.yan_yana:
            goruntu_yaz(os.path.join(args.cikti, cikti_adi(dosya, "yan_yana")), yan_yana(img, sonuc))
        kayit += csv_satirlari(dosya, tespitler)
        yuz = sum(t["sinif"] == "yuz" for t in tespitler)
        print(f"  {os.path.basename(dosya)}: {yuz} yüz, {len(tespitler) - yuz} plaka, {sure:.0f} ms")

    # utf-8-sig: Excel (Windows) Türkçe karakterleri doğru göstersin
    with open(os.path.join(args.cikti, "tespitler.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_ALANLARI)
        w.writeheader()
        w.writerows(kayit)

    if sureler:
        print(f"Ortalama süre: {sum(sureler) / len(sureler):.0f} ms / görüntü "
              f"({len(sureler)} görüntü, cihaz: {model.device}; tespit + bulanıklaştırma)")
    print(f"Kaydedildi: {os.path.relpath(args.cikti)}/  (görüntüler + tespitler.csv)")
