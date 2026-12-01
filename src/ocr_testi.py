"""
Okunabilirlik testi (OCR) - 8. hafta, Ezgi GÖZÜTOK (İP10, FOG-5)

7. hafta raporunda plakalar için 'yeniden tespit oranı' ölçütünün uygun olmadığı görülmüştü:
model plakayı yazısından değil biçiminden tanıdığı için bulanık plakaları da buluyor. Plakada
asıl soru, bulanıklaştırmadan sonra YAZININ okunup okunamadığıdır. Bu betik bunu bir karakter
tanıma (OCR) aracıyla sayısal olarak ölçer.

OCR yalnızca test aracı olarak kullanılır; sistemin bir parçası değildir (plaka okuma kapsam dışı).

Saldırgan için en elverişli durum varsayılır:
  - Plaka bölgesi kırpılır ve 3 kat büyütülür,
  - Metin bulma adımı atlanır; kesit doğrudan tek satırlık metin olarak OCR'a okutulur,
  - OCR'a yalnızca plakada geçebilecek karakterler (büyük harf + rakam) verilir.

İki bölüm:
  1) Yapay Türk plakaları (varsayılan, veri gerektirmez, kişisel veri yok): Doğru metin bilindiği
     için OCR çıktısı doğrudan doğru metinle karşılaştırılır. Plaka genişliği 30-200 px arasında
     değiştirilerek uzaklık etkisi taklit edilir.
  2) Test setindeki gerçek plakalar (--gercek, PP4AV gerekir): Plakaların doğru metni etiketlerde
     olmadığı için orijinal kesitte OCR'ın okuduğu metin referans alınır ve yalnızca orijinalde en
     az 4 karakter okunabilen plakalar değerlendirilir.

Karşılaştırılan yöntemler: orijinal, düzeltme öncesi Gaussian (5. hafta: çekirdek = kısa kenar x 0,5),
Gaussian 0,5 ve 1,0 (varsayılan), pikselleştirme 8 ve 4 blok. Kutular 15% genişletilerek
bulanıklaştırılır (prototiple aynı).

Ölçütler (OCR kesitin kenarındaki çerçeve ve 'TR' şeridinden fazladan karakter okuyabildiği için
doğru metin, OCR çıktısının içinde en iyi eşleşen yerde aranır):
  Tam okunma %        : Doğru metnin OCR çıktısında hatasız geçtiği plakaların oranı
  Karakter doğruluğu %: 1 - (düzenleme uzaklığı / doğru metnin uzunluğu), 0'ın altı 0 sayılır

Kurulum (bir kez):  pip install easyocr      (ilk çalıştırmada ~100 MB OCR modeli iner)
Çalıştırma (proje ana klasöründeyken):
    python src/ocr_testi.py               # yalnızca yapay plakalar
    python src/ocr_testi.py --gercek      # + test setindeki gerçek plakalar

Çıktılar:
    docs/sonuclar/ocr_testi.md, .csv, .png   -> tablolar ve grafik (kişisel veri yok, GitHub'a gider)
    docs/sonuclar/ocr_ornek.png              -> yapay plaka örnekleri (kişisel veri yok)
    outputs/ocr_gercek_ornek.jpg             -> gerçek plaka örnekleri (GitHub'a gitmez)
"""

import os
import sys
import csv
import random
import argparse
import numpy as np
import cv2

import bulaniklastir as B
from ortak import SONUC_KLASORU, OUTPUTS, test_seti_yukle, goruntu_oku, yol

TOHUM = 42
GENISLIKLER = [30, 50, 80, 120, 200, 320]   # yapay plaka genişlikleri (piksel)
PLAKA_SAYISI = 30                           # her genişlikte kaç plaka
BUYUTME = 3                                 # OCR'a verilmeden önce kesit kaç kat büyütülür
KESIT_PAYI = 0.2                            # kesit plakanın her yönünden bu oranda fazla alınır
GERCEK_MIN_GENISLIK = 32                    # daha küçük gerçek plakalar orijinalde de okunamıyor
TR_HARFLER = "ABCDEFGHIJKLMNOPRSTUVYZ"      # Türk plakalarında kullanılan harfler (Ç, Ğ, İ, Ö, Ş, Ü, Q, W, X yok)
IZINLI = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

YONTEMLER = {   # ad: (açıklama, uygulama fonksiyonu)
    "orijinal": "Bulanıklaştırma yok",
    "eski_gauss_0.5": "Düzeltme öncesi Gaussian (5. hafta): çekirdek = kısa kenar × 0,5",
    "gauss_0.5": "Gaussian, çekirdek = kenar × 0,5",
    "gauss_1.0": "Gaussian, çekirdek = kenar × 1,0 (varsayılan)",
    "piksel_8": "Pikselleştirme, uzun kenarda 8 blok",
    "piksel_4": "Pikselleştirme, uzun kenarda 4 blok",
}


# ---------------- Bulanıklaştırma yöntemleri ----------------

def eski_bulaniklastir(goruntu, kutu):
    """7. hafta düzeltmesinden önceki kod (git: 370fa4b): çekirdek bölgenin KISA kenarına göre."""
    cikti = goruntu.copy()
    Y, G = goruntu.shape[:2]
    x1, y1, x2, y2 = B.kutu_genislet(kutu, (G, Y))
    bolge = cikti[y1:y2, x1:x2]
    k = B.tek_sayi(min(bolge.shape[:2]) * 0.5)
    cikti[y1:y2, x1:x2] = cv2.GaussianBlur(bolge, (k, k), 0)
    return cikti


def uygula(goruntu, kutu, yontem):
    if yontem == "orijinal":
        return goruntu
    if yontem == "eski_gauss_0.5":
        return eski_bulaniklastir(goruntu, kutu)
    ad, guc = yontem.split("_")
    t = [{"sinif": "plaka", "kutu": kutu, "guven": 1.0}]
    return B.anonimlestir(goruntu, t, "gauss" if ad == "gauss" else "piksel",
                          guc=float(guc) if ad == "gauss" else int(guc))


# ---------------- Metin karşılaştırma ----------------

def duzenleme_uzakligi(dogru, okunan):
    """Doğru metnin, OCR çıktısının herhangi bir parçasına en az kaç ekleme/silme/değiştirmeyle
    çevrilebildiği (Levenshtein uzaklığının 'alt dizgi içinde arama' biçimi). Çıktının başındaki
    ve sonundaki fazladan karakterler (çerçeve, 'TR' şeridi) ceza almaz."""
    onceki = [0] * (len(okunan) + 1)                     # okunan metnin her yerinden başlanabilir
    for i, cd in enumerate(dogru, 1):
        simdiki = [i]
        for j, co in enumerate(okunan, 1):
            simdiki.append(min(onceki[j] + 1, simdiki[j - 1] + 1, onceki[j - 1] + (cd != co)))
        onceki = simdiki
    return min(onceki)                                   # okunan metnin her yerinde bitebilir


def karakter_dogrulugu(okunan, dogru):
    if not dogru:
        return 0.0
    return max(0.0, 1 - duzenleme_uzakligi(dogru, okunan) / len(dogru))


def temizle(metin):
    """Yalnızca harf ve rakamlar; plakanın solundaki mavi şeritteki 'TR' çıkarılır."""
    metin = "".join(c for c in metin.upper() if c.isalnum())
    return metin[2:] if metin.startswith("TR") else metin


# ---------------- OCR ----------------

def ocr_hazirla():
    try:
        import easyocr
    except ImportError:
        raise SystemExit("EasyOCR yok. Kurulum: pip install easyocr")
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def kesit_al(goruntu, kutu):
    """Plaka bölgesini pay bırakarak kırpar ve büyütür (saldırganın yapacağı gibi)."""
    Y, G = goruntu.shape[:2]
    x1, y1, x2, y2 = B.kutu_genislet(kutu, (G, Y), KESIT_PAYI)
    kesit = goruntu[y1:y2, x1:x2]
    return cv2.resize(kesit, None, fx=BUYUTME, fy=BUYUTME, interpolation=cv2.INTER_CUBIC)


def oku(okuyucu, kesit):
    gri = cv2.cvtColor(kesit, cv2.COLOR_BGR2GRAY)
    sonuc = okuyucu.recognize(gri, allowlist=IZINLI, detail=0)   # metin bulma yok, tek satır
    return temizle("".join(sonuc))


# ---------------- 1) Yapay plakalar ----------------

def yazi_tipi(boyut):
    from PIL import ImageFont
    for ad in ("arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(ad, boyut), ad
        except OSError:
            continue
    return ImageFont.load_default(boyut), "Pillow varsayılan"


def plaka_metni(rng):
    il = f"{rng.randint(1, 81):02d}"
    bicim = rng.choice([(1, 4), (2, 3), (2, 4), (3, 2), (3, 3)])     # (harf sayısı, rakam sayısı)
    harf = "".join(rng.choice(TR_HARFLER) for _ in range(bicim[0]))
    rakam = "".join(rng.choice("0123456789") for _ in range(bicim[1]))
    return f"{il} {harf} {rakam}"


def plaka_ciz(metin):
    """520 x 112 px yüksek çözünürlüklü plaka (TR şeridi, siyah çerçeve, siyah yazı). BGR döner."""
    from PIL import Image, ImageDraw
    G, Y, serit = 520, 112, 46
    img = Image.new("RGB", (G, Y), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, serit, Y - 1], fill=(30, 60, 170))
    font_tr, _ = yazi_tipi(22)
    d.text((serit / 2, Y - 22), "TR", fill=(255, 255, 255), font=font_tr, anchor="mm")
    font, _ = yazi_tipi(78)
    d.text((serit + (G - serit) / 2, Y / 2), metin, fill=(15, 15, 15), font=font, anchor="mm")
    d.rectangle([0, 0, G - 1, Y - 1], outline=(15, 15, 15), width=4)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def sahneye_yerlestir(plaka, genislik, rng):
    """Plakayı hedef genişliğe küçültür (uzaklık etkisi) ve gürültülü gri bir zemine koyar.
    Döndürür: sahne, plakanın kutusu [x1, y1, x2, y2]."""
    yukseklik = max(2, round(genislik * plaka.shape[0] / plaka.shape[1]))
    kucuk = cv2.resize(plaka, (genislik, yukseklik), interpolation=cv2.INTER_AREA)
    SG, SY = genislik * 3, yukseklik * 5
    np_rng = np.random.default_rng(rng.randint(0, 10 ** 6))
    sahne = np.clip(np_rng.normal(95, 18, (SY, SG, 3)), 0, 255).astype(np.uint8)
    x, y = genislik, yukseklik * 2
    sahne[y:y + yukseklik, x:x + genislik] = kucuk
    return sahne, [x, y, x + genislik, y + yukseklik]


def yapay_test(okuyucu):
    rng = random.Random(TOHUM)
    sonuclar, ornekler = [], {}
    for genislik in GENISLIKLER:
        for n in range(PLAKA_SAYISI):
            metin = plaka_metni(rng)
            dogru = temizle(metin)
            sahne, kutu = sahneye_yerlestir(plaka_ciz(metin), genislik, rng)
            for yontem in YONTEMLER:
                islenmis = uygula(sahne, kutu, yontem)
                okunan = oku(okuyucu, kesit_al(islenmis, kutu))
                sonuclar.append({"bolum": "yapay", "genislik": genislik, "yontem": yontem, "dogru": dogru,
                                 "okunan": okunan, "tam": duzenleme_uzakligi(dogru, okunan) == 0,
                                 "karakter": karakter_dogrulugu(okunan, dogru)})
                if n == 0:
                    ornekler[(genislik, yontem)] = kesit_al(islenmis, kutu)
        print(f"  yapay plakalar: {genislik} px tamam")
    return sonuclar, ornekler


# ---------------- 2) Test setindeki gerçek plakalar ----------------

def gercek_test(okuyucu):
    sonuclar, ornek_satirlari = [], []
    for g in test_seti_yukle():
        if g.get("kaynak") == "wider_face":
            continue
        plakalar = [n["kutu"] for n in g["nesneler"]
                    if n["sinif"] == "plaka" and n["kutu"][2] - n["kutu"][0] >= GERCEK_MIN_GENISLIK]
        if not plakalar:
            continue
        img = goruntu_oku(yol(g["goruntu"]))
        if img is None:
            continue
        for kutu in plakalar:
            referans = oku(okuyucu, kesit_al(img, kutu))
            if len(referans) < 4:                    # orijinalde de okunamıyor -> değerlendirme dışı
                continue
            satir = []
            for yontem in YONTEMLER:
                kesit = kesit_al(uygula(img, kutu, yontem), kutu)
                okunan = referans if yontem == "orijinal" else oku(okuyucu, kesit)
                sonuclar.append({"bolum": "gercek", "genislik": kutu[2] - kutu[0], "yontem": yontem,
                                 "dogru": referans, "okunan": okunan, "tam": duzenleme_uzakligi(referans, okunan) == 0,
                                 "karakter": karakter_dogrulugu(okunan, referans)})
                satir.append(cv2.resize(kesit, (240, 80)))
            if len(ornek_satirlari) < 6:
                ornek_satirlari.append(np.hstack(satir))
    if ornek_satirlari:
        os.makedirs(OUTPUTS, exist_ok=True)
        cv2.imwrite(os.path.join(OUTPUTS, "ocr_gercek_ornek.jpg"), np.vstack(ornek_satirlari))
    print(f"  gerçek plakalar: {sum(s['yontem'] == 'orijinal' for s in sonuclar)} plaka değerlendirildi")
    return sonuclar


# ---------------- Raporlama ----------------

def ozet(sonuclar, anahtar):
    gruplar = {}
    for s in sonuclar:
        gruplar.setdefault(anahtar(s), []).append(s)
    return {k: {"adet": len(v), "tam": sum(s["tam"] for s in v) / len(v),
                "karakter": sum(s["karakter"] for s in v) / len(v)} for k, v in gruplar.items()}


def yuzde(x):
    return f"{100 * x:.1f}".replace(".", ",")


def ornek_gorsel(ornekler):
    """Satırlar: genişlik, sütunlar: yöntem. Kişisel veri yok (yapay plaka)."""
    satirlar = []
    for genislik in GENISLIKLER:
        hucreler = []
        for yontem in YONTEMLER:
            k = ornekler[(genislik, yontem)]
            k = cv2.resize(k, (300, round(300 * k.shape[0] / k.shape[1])), interpolation=cv2.INTER_NEAREST)
            k = cv2.copyMakeBorder(k, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            hucreler.append(k)
        yuk = max(h.shape[0] for h in hucreler)
        hucreler = [cv2.copyMakeBorder(h, 0, yuk - h.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    for h in hucreler]
        etiket = np.full((yuk, 90, 3), 255, np.uint8)
        cv2.putText(etiket, f"{genislik} px", (8, yuk // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1)
        satirlar.append(np.hstack([etiket] + hucreler))
    baslik = np.full((34, satirlar[0].shape[1], 3), 255, np.uint8)
    for i, yontem in enumerate(YONTEMLER):
        cv2.putText(baslik, yontem, (90 + i * 308 + 6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)
    cv2.imwrite(os.path.join(SONUC_KLASORU, "ocr_ornek.png"), np.vstack([baslik] + satirlar))


def grafik(yapay_genislik):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    renkler = {"orijinal": "#52514e", "eski_gauss_0.5": "#eb6834", "gauss_0.5": "#e0a526",
               "gauss_1.0": "#2a78d6", "piksel_8": "#3aa37a", "piksel_4": "#8a5cc7"}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for yontem in YONTEMLER:
        ys = [yapay_genislik[(g, yontem)]["karakter"] * 100 for g in GENISLIKLER]
        ax.plot(GENISLIKLER, ys, marker="o", ms=4, lw=2, color=renkler[yontem], label=yontem,
                ls="--" if yontem == "orijinal" else "-")
    ax.set_xlabel("Plaka genişliği (piksel)", fontsize=9, color="#52514e")
    ax.set_ylabel("Karakter doğruluğu (%)", fontsize=9, color="#52514e")
    ax.set_ylim(0, 102)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title("Yapay plakalarda OCR karakter doğruluğu", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(SONUC_KLASORU, "ocr_testi.png"), dpi=200)
    plt.close(fig)


def raporla(yapay, gercek):
    os.makedirs(SONUC_KLASORU, exist_ok=True)
    _, font = yazi_tipi(20)
    md = ["# Okunabilirlik testi (OCR)\n\n",
          f"OCR: EasyOCR, metin bulma adımı olmadan doğrudan tanıma; kesit plaka kutusunun %{KESIT_PAYI * 100:.0f} "
          f"fazlası, {BUYUTME} kat büyütülmüş. Bulanıklaştırmada kutular prototipteki gibi %15 genişletilmiştir.\n\n"]

    y_yontem = ozet(yapay, lambda s: s["yontem"])
    y_genislik = ozet(yapay, lambda s: (s["genislik"], s["yontem"]))
    md.append(f"## 1. Yapay Türk plakaları\n\n{len(GENISLIKLER)} genişlikte {PLAKA_SAYISI}'ar plaka, "
              f"toplam {len(GENISLIKLER) * PLAKA_SAYISI} plaka (rastgelelik tohumu {TOHUM}, yazı tipi: {font}).\n\n")
    md.append("| Yöntem | Açıklama | Tam okunma % | Karakter doğruluğu % |\n|---|---|---|---|\n")
    for yontem, aciklama in YONTEMLER.items():
        r = y_yontem[yontem]
        md.append(f"| {yontem} | {aciklama} | {yuzde(r['tam'])} | {yuzde(r['karakter'])} |\n")
    md.append("\nPlaka genişliğine göre karakter doğruluğu % (parantez içinde tam okunma %):\n\n")
    md.append("| Yöntem | " + " | ".join(f"{g} px" for g in GENISLIKLER) + " |\n|---|" + "---|" * len(GENISLIKLER) + "\n")
    for yontem in YONTEMLER:
        md.append(f"| {yontem} | " + " | ".join(
            f"{yuzde(y_genislik[(g, yontem)]['karakter'])} ({yuzde(y_genislik[(g, yontem)]['tam'])})"
            for g in GENISLIKLER) + " |\n")
    md.append("\n![OCR karakter doğruluğu](ocr_testi.png)\n\n![Örnek kesitler](ocr_ornek.png)\n")
    grafik(y_genislik)

    if gercek:
        g_yontem = ozet(gercek, lambda s: s["yontem"])
        plaka_sayisi = g_yontem["orijinal"]["adet"]
        md.append(f"\n## 2. Test setindeki gerçek plakalar (PP4AV)\n\nGenişliği en az {GERCEK_MIN_GENISLIK} px olan "
                  f"ve orijinalde en az 4 karakteri okunabilen {plaka_sayisi} plaka. Referans metin, OCR'ın orijinal "
                  f"kesitte okuduğu metindir.\n\n")
        md.append("| Yöntem | Referansla aynı okunan % | Karakter doğruluğu % |\n|---|---|---|\n")
        for yontem in YONTEMLER:
            r = g_yontem[yontem]
            md.append(f"| {yontem} | {yuzde(r['tam'])} | {yuzde(r['karakter'])} |\n")

    md.append("\nNotlar:\n\n"
              "- Karakter doğruluğu, OCR rastgele karakterler ürettiğinde de sıfırın biraz üstünde çıkabilir; "
              "bulanık plakalardaki %10'un altındaki değerler okunabilirlik anlamına gelmez.\n"
              "- Orijinal plakalarda tam okunma oranının düşük olması OCR'ın O/0, I/1 gibi benzer karakterleri "
              "karıştırmasından kaynaklanır; bu yüzden karakter doğruluğu daha bilgilendiricidir.\n"
              "- OCR bulanık yazıyı okumada insandan zayıftır. Düzeltme öncesi ayar (eski_gauss_0.5), 7. haftada "
              "büyük plakalarda gözle okunabildiği görüldüğü için karşılaştırmaya eklenmiştir; sonuçları "
              "ocr_ornek.png ile birlikte yorumlanmalıdır. OCR'ın okuyamaması tek başına yeterli kanıt değildir, "
              "görsel kontrolü tamamlar.\n")
    with open(os.path.join(SONUC_KLASORU, "ocr_testi.md"), "w", encoding="utf-8") as f:
        f.write("".join(md))
    with open(os.path.join(SONUC_KLASORU, "ocr_testi.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["bolum", "yontem", "genislik", "adet", "tam_okunma", "karakter_dogrulugu"])
        w.writeheader()
        for (genislik, yontem), r in sorted(y_genislik.items()):
            w.writerow({"bolum": "yapay", "yontem": yontem, "genislik": genislik, "adet": r["adet"],
                        "tam_okunma": round(r["tam"], 4), "karakter_dogrulugu": round(r["karakter"], 4)})
        if gercek:
            for yontem, r in ozet(gercek, lambda s: s["yontem"]).items():
                w.writerow({"bolum": "gercek", "yontem": yontem, "genislik": f">={GERCEK_MIN_GENISLIK}",
                            "adet": r["adet"], "tam_okunma": round(r["tam"], 4),
                            "karakter_dogrulugu": round(r["karakter"], 4)})
    print("".join(md))
    print(f"Kaydedildi: {os.path.relpath(SONUC_KLASORU)}/ocr_testi.md, .csv, .png, ocr_ornek.png")


if __name__ == "__main__":
    # Windows: çıktı dosyaya yönlendirilirse ≥, ✓, × gibi karakterler hata vermesin
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gercek", action="store_true", help="test setindeki gerçek plakaları da dene (PP4AV gerekir)")
    args = ap.parse_args()

    okuyucu = ocr_hazirla()
    yapay, ornekler = yapay_test(okuyucu)
    ornek_gorsel(ornekler)
    gercek = gercek_test(okuyucu) if args.gercek else []
    raporla(yapay, gercek)
