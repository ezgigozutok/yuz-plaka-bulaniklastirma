"""
Toplu tespit - Ezgi GÖZÜTOK (İP7, İP8)

Modeli test setinin tamamında (S1-S9, varsa S7 dahil) çalıştırır ve tespitleri ortak
formatta kaydeder. Tespitler bilerek DÜŞÜK bir eşikle (0.05) alınır; böylece eşik
taraması (İP12) için modeli tekrar tekrar çalıştırmaya gerek kalmaz, degerlendir.py
istediği eşiği sonradan uygular.

8. hafta: Ayarlar artık ad ile seçiliyor (ortak.AYARLAR). Varsayılan olarak prototipin
ayarı (tam_1280) ve 5. haftanın ayarı (parcali_640) AYNI bilgisayarda çalıştırılır; böylece
iki ayar arasındaki fark donanım farkına karışmaz (7. hafta raporu, Bölüm 2). Görüntü başına
süre ve donanım bilgisi de kaydedilir (FOG-6 için).

Çalıştırma (proje ana klasöründeyken):
    python src/toplu_tespit.py                           # tam_1280 + parcali_640
    python src/toplu_tespit.py --ayar tam_1280           # yalnızca prototipin ayarı
    python src/toplu_tespit.py --ayar hepsi              # tam_640 dahil üçü
    python src/toplu_tespit.py --cihaz cpu               # GPU olsa bile CPU'da ölç (FOG-6)

Çıktı (outputs/ GitHub'a gitmez):
    outputs/tespitler_<ayar>.json
"""

import os
import json
import time
import platform
import argparse
import cv2

import tespit as T
from ortak import OUTPUTS, AYARLAR, test_seti_yukle, yol

HAM_ESIK = 0.05


def donanim_bilgisi(model):
    """Sonuçların hangi bilgisayarda ve hangi cihazda (cpu / cuda / mps) alındığı; süreler buna bağlı."""
    islemci = platform.processor() or platform.machine()
    return {"isletim_sistemi": platform.platform(), "islemci": islemci, "cihaz": str(model.device)}


def calistir(model, goruntuler, ad, cihaz):
    mod, imgsz = AYARLAR[ad]
    kayitlar, toplam = [], time.time()
    for i, g in enumerate(goruntuler, 1):
        img = cv2.imread(yol(g["goruntu"]))
        if img is None:
            print(f"  ! Okunamadı, atlanıyor: {g['goruntu']}")
            continue
        bas = time.time()
        tespitler = T.tespit(model, img, mod, HAM_ESIK, cihaz, imgsz=imgsz)
        sure = (time.time() - bas) * 1000
        kayitlar.append({
            "goruntu": g["goruntu"], "senaryo": g["senaryo"],
            "boyut": [img.shape[1], img.shape[0]],
            "sure_ms": round(sure, 1), "tespitler": tespitler,
        })
        if i % 20 == 0 or i == len(goruntuler):
            print(f"  [{ad}] {i}/{len(goruntuler)}  (son görüntü {sure:.0f} ms)")
    print(f"  [{ad}] bitti: {time.time() - toplam:.0f} sn")
    return kayitlar


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ayar", nargs="+", default=["tam_1280", "parcali_640"],
                    choices=list(AYARLAR) + ["hepsi"])
    ap.add_argument("--cihaz", default=None, help="cpu, mps (Apple) veya 0 (NVIDIA)")
    args = ap.parse_args()
    ayarlar = list(AYARLAR) if "hepsi" in args.ayar else args.ayar

    goruntuler = test_seti_yukle()
    senaryolar = sorted({g["senaryo"] for g in goruntuler})
    print(f"Test seti: {len(goruntuler)} görüntü, senaryolar: {', '.join(senaryolar)}")

    model = T.model_yukle()
    ilk = cv2.imread(yol(goruntuler[0]["goruntu"]))
    for ad in ayarlar:                                   # ısınma turu: ilk çağrının ek süresi ölçüme girmesin
        T.ham_tahmin(model, [ilk], HAM_ESIK, args.cihaz, imgsz=AYARLAR[ad][1])

    os.makedirs(OUTPUTS, exist_ok=True)
    for ad in ayarlar:
        kayitlar = calistir(model, goruntuler, ad, args.cihaz)
        mod, imgsz = AYARLAR[ad]
        hedef = os.path.join(OUTPUTS, f"tespitler_{ad}.json")
        with open(hedef, "w", encoding="utf-8") as f:
            json.dump({"ayar": ad, "mod": mod, "imgsz": imgsz, "ham_esik": HAM_ESIK,
                       "donanim": donanim_bilgisi(model), "kayitlar": kayitlar}, f, ensure_ascii=False)
        print(f"Kaydedildi: {os.path.relpath(hedef)}")

    print("\nSıradaki adım: python src/degerlendir.py")
