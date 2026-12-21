"""Videolardaki yüz ve plakaları otomatik anonimleştirme.

Görüntü prototipiyle aynı YOLO tespiti, sınıf eşikleri ve bulanıklaştırma yöntemlerini
kullanır. Performans için model belirli aralıklarla çalıştırılabilir; ara karelerde kutular
``takip.py`` ile hareket yönünde ilerletilir.

Örnekler (proje ana klasöründeyken):
    python src/video_anonimlestir.py video.mp4
    python src/video_anonimlestir.py videolar/ --ozyinelemeli --algilama-araligi 3
    python src/video_anonimlestir.py video.mp4 --ayar parcali_640 --yontem piksel
    python src/video_anonimlestir.py video.mp4 --baslangic 10 --bitis 30 --etiketler

Çıktılar varsayılan olarak ``outputs/video`` içine yazılır:
    video_anonim.mp4         anonimleştirilmiş video
    video_anonim.json        işlem özeti + kare zaman çizelgesi
    video_anonim.csv         kare bazında yüz/plaka ve süre tablosu

Not: OpenCV video yazıcısı ses kanalını taşımaz. Üretilen video sessizdir; ses gerekiyorsa
anonim video daha sonra güvenilir bir video düzenleme aracıyla kaynak sesle birleştirilmelidir.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence
import argparse
import math
import os
import sys
import time

import numpy as np

import bulaniklastir as B
import tespit as T
from ortak import AYARLAR, OUTPUTS, ayar_yukle, esikleri_yukle
from takip import KutuTakipci, TakipAyarlari
from video_io import (
    VideoBilgisi,
    VideoHatasi,
    VideoOkuyucu,
    VideoYazici,
    cikti_yolu_olustur,
    video_dosyalari_bul,
)
from video_rapor import VideoRaporu, csv_yaz, json_yaz


YONTEMLER = ("gauss", "piksel")


@dataclass(frozen=True)
class VideoAyarlari:
    """Tek veya toplu video çalışmasının değişmez ayarları."""

    ayar_adi: str = "tam_1280"
    esik_yuz: float = 0.222
    esik_plaka: float = 0.263
    yontem: str = "gauss"
    cihaz: Optional[str] = None
    algilama_araligi: int = 3
    takip_acik: bool = True
    takip_iou: float = 0.20
    takip_merkez: float = 1.25
    maks_kayip: int = 3
    genisletme: float = B.GENISLETME
    bulaniklik_gucu: Optional[float] = None
    etiketler: bool = False
    baslangic: float = 0.0
    bitis: Optional[float] = None
    json_raporu: bool = True
    csv_raporu: bool = True
    uzerine_yaz: bool = False

    def __post_init__(self):
        if self.ayar_adi not in AYARLAR:
            raise ValueError(f"Bilinmeyen tespit ayarı: {self.ayar_adi}")
        for ad in ("esik_yuz", "esik_plaka"):
            if not 0 <= getattr(self, ad) <= 1:
                raise ValueError(f"{ad} 0 ile 1 arasında olmalı")
        if self.yontem not in YONTEMLER:
            raise ValueError(f"Bilinmeyen bulanıklaştırma yöntemi: {self.yontem}")
        if self.algilama_araligi < 1:
            raise ValueError("algilama_araligi en az 1 olmalı")
        if not self.takip_acik and self.algilama_araligi != 1:
            raise ValueError("Takip kapalıyken gizlilik için algilama_araligi 1 olmalı")
        if not 0 <= self.takip_iou <= 1:
            raise ValueError("takip_iou 0 ile 1 arasında olmalı")
        if self.takip_merkez < 0:
            raise ValueError("takip_merkez negatif olamaz")
        if self.maks_kayip < 0:
            raise ValueError("maks_kayip negatif olamaz")
        if not 0 <= self.genisletme <= 1:
            raise ValueError("genisletme 0 ile 1 arasında olmalı")
        if self.bulaniklik_gucu is not None and self.bulaniklik_gucu <= 0:
            raise ValueError("bulaniklik_gucu pozitif olmalı")
        if not math.isfinite(self.baslangic) or self.baslangic < 0:
            raise ValueError("baslangic negatif veya geçersiz olamaz")
        if self.bitis is not None and (
            not math.isfinite(self.bitis) or self.bitis <= self.baslangic
        ):
            raise ValueError("bitis başlangıçtan büyük olmalı")

    @property
    def esikler(self) -> Dict[str, float]:
        return {"yuz": self.esik_yuz, "plaka": self.esik_plaka}

    @property
    def mod_ve_imgsz(self):
        return AYARLAR[self.ayar_adi]

    @property
    def cihaz_adi(self) -> str:
        return "otomatik" if self.cihaz is None else str(self.cihaz)

    def takip_ayarlari(self) -> TakipAyarlari:
        return TakipAyarlari(
            iou_esigi=self.takip_iou,
            merkez_esigi=self.takip_merkez,
            maks_kayip=self.maks_kayip,
        )


@dataclass
class KareSonucu:
    kare_no: int
    anonim_kare: np.ndarray
    tespitler: List[dict]
    model_calisti: bool
    islem_ms: float


class VideoAnonimlestirici:
    """Model ve takipçi durumunu bir video boyunca koruyan kare işlemcisi."""

    def __init__(self, model, ayarlar: VideoAyarlari):
        self.model = model
        self.ayarlar = ayarlar
        self.takipci = KutuTakipci(ayarlar.takip_ayarlari()) if ayarlar.takip_acik else None
        self._ilk_kare: Optional[int] = None
        self.model_cagrisi = 0

    def sifirla(self):
        """Aynı modelle yeni video işlerken iz ve sayaç durumunu temizle."""
        if self.takipci is not None:
            self.takipci.sifirla()
        self._ilk_kare = None
        self.model_cagrisi = 0

    def _model_calismali(self, kare_no: int) -> bool:
        if self._ilk_kare is None:
            return True
        return (kare_no - self._ilk_kare) % self.ayarlar.algilama_araligi == 0

    def _model_tespitleri(self, kare: np.ndarray) -> List[dict]:
        mod, imgsz = self.ayarlar.mod_ve_imgsz
        ham_esik = min(0.05, self.ayarlar.esik_yuz, self.ayarlar.esik_plaka)
        ham = T.tespit(
            self.model,
            kare,
            mod,
            ham_esik,
            self.ayarlar.cihaz,
            imgsz=imgsz,
        )
        self.model_cagrisi += 1
        return T.esik_uygula(ham, self.ayarlar.esikler)

    @staticmethod
    def _kareyi_dogrula(kare: np.ndarray):
        if not isinstance(kare, np.ndarray) or kare.ndim != 3 or kare.shape[2] != 3:
            raise VideoHatasi("Video karesi uint8 BGR, HxWx3 NumPy dizisi olmalı")
        if kare.size == 0 or kare.shape[0] < 2 or kare.shape[1] < 2:
            raise VideoHatasi("Video karesi boş veya çok küçük")

    def kare_isle(self, kare: np.ndarray, kare_no: int) -> KareSonucu:
        self._kareyi_dogrula(kare)
        if kare_no < 0:
            raise VideoHatasi("kare_no negatif olamaz")
        if self._ilk_kare is None:
            self._ilk_kare = kare_no

        baslangic = time.perf_counter()
        boyut = kare.shape[1], kare.shape[0]
        model_calisti = self._model_calismali(kare_no)

        if model_calisti:
            model_tespitleri = self._model_tespitleri(kare)
            if self.takipci is not None:
                tespitler = self.takipci.guncelle(model_tespitleri, kare_no, boyut)
            else:
                tespitler = [dict(t, kaynak="tespit") for t in model_tespitleri]
        elif self.takipci is not None:
            tespitler = self.takipci.tahmin_et(kare_no, boyut)
        else:  # VideoAyarlari bunu engeller; savunmacı kontrol.
            raise VideoHatasi("Model çalışmayan karede takipçi kapalı")

        anonim = B.anonimlestir(
            kare,
            tespitler,
            self.ayarlar.yontem,
            genisletme=self.ayarlar.genisletme,
            guc=self.ayarlar.bulaniklik_gucu,
        )
        if self.ayarlar.etiketler:
            anonim = T.kutulari_ciz(anonim, tespitler)

        return KareSonucu(
            kare_no=kare_no,
            anonim_kare=anonim,
            tespitler=tespitler,
            model_calisti=model_calisti,
            islem_ms=(time.perf_counter() - baslangic) * 1000.0,
        )


def rapor_yollari(cikti: str):
    yol = Path(cikti)
    govde = yol.with_suffix("")
    return str(govde) + ".json", str(govde) + ".csv"


def raporu_kaydet(rapor: VideoRaporu, ayarlar: VideoAyarlari):
    json_yolu, csv_yolu = rapor_yollari(rapor.cikti)
    if ayarlar.json_raporu:
        json_yaz(rapor, json_yolu)
    if ayarlar.csv_raporu:
        csv_yaz(rapor, csv_yolu)


def rapor_olustur(girdi: str, cikti: str, bilgi: VideoBilgisi,
                  toplam_kare: int, ayarlar: VideoAyarlari) -> VideoRaporu:
    return VideoRaporu(
        girdi=os.path.abspath(girdi),
        cikti=os.path.abspath(cikti),
        ayar=ayarlar.ayar_adi,
        yontem=ayarlar.yontem,
        cihaz=ayarlar.cihaz_adi,
        fps=bilgi.fps,
        genislik=bilgi.genislik,
        yukseklik=bilgi.yukseklik,
        toplam_kare=toplam_kare,
        algilama_araligi=ayarlar.algilama_araligi,
        esikler=ayarlar.esikler,
        takip_acik=ayarlar.takip_acik,
    )


IlerlemeFonksiyonu = Callable[[VideoRaporu], None]


def video_isle(girdi: str, cikti: str, model, ayarlar: VideoAyarlari,
               ilerleme: Optional[IlerlemeFonksiyonu] = None,
               okuyucu_factory=VideoOkuyucu,
               yazici_factory=VideoYazici) -> VideoRaporu:
    """Tek videoyu işle ve raporunu döndür.

    Factory parametreleri gerçek kodek gerektirmeden entegrasyon testi yapılmasını sağlar.
    """
    if os.path.exists(cikti) and not ayarlar.uzerine_yaz:
        raise VideoHatasi(f"Çıktı zaten var (üzerine yazmak için --uzerine-yaz): {cikti}")

    rapor = None
    try:
        with okuyucu_factory(girdi, baslangic=ayarlar.baslangic, bitis=ayarlar.bitis) as okuyucu:
            rapor = rapor_olustur(
                girdi, cikti, okuyucu.bilgi, okuyucu.beklenen_kare_sayisi, ayarlar
            )
            if okuyucu.beklenen_kare_sayisi <= 0:
                raise VideoHatasi("Seçilen zaman aralığında işlenecek kare yok")

            islemci = VideoAnonimlestirici(model, ayarlar)
            with yazici_factory(cikti, okuyucu.bilgi.fps, okuyucu.bilgi.boyut) as yazici:
                for kare_no, kare in okuyucu:
                    sonuc = islemci.kare_isle(kare, kare_no)
                    yazici.yaz(sonuc.anonim_kare)
                    rapor.kare_ekle(
                        kare_no=sonuc.kare_no,
                        zaman_saniye=kare_no / okuyucu.bilgi.fps,
                        tespitler=sonuc.tespitler,
                        model_calisti=sonuc.model_calisti,
                        islem_ms=sonuc.islem_ms,
                    )
                    if ilerleme is not None:
                        ilerleme(rapor)

            if rapor.islenen_kare <= 0:
                raise VideoHatasi("Video okunabildi ancak hiçbir kare işlenemedi")
            rapor.tamamla()
            raporu_kaydet(rapor, ayarlar)
            return rapor
    except Exception as hata:
        if rapor is not None:
            rapor.basarisiz(hata)
            try:
                raporu_kaydet(rapor, ayarlar)
            except Exception as rapor_hatasi:
                print(f"  ! Hata raporu yazılamadı: {rapor_hatasi}", file=sys.stderr)
        raise


class KonsolIlerleme:
    """Uzun videolarda terminali boğmadan periyodik ilerleme yazdırır."""

    def __init__(self, her_kare: int = 30):
        self.her_kare = max(1, int(her_kare))
        self._son_yazilan = -1

    def __call__(self, rapor: VideoRaporu):
        son = rapor.islenen_kare == rapor.toplam_kare
        ilk = self._son_yazilan < 0
        if not ilk and not son and rapor.islenen_kare - self._son_yazilan < self.her_kare:
            return
        self._son_yazilan = rapor.islenen_kare
        yuzde = 100 * rapor.ilerleme
        print(
            f"\r  {rapor.islenen_kare:6d}/{rapor.toplam_kare:<6d} "
            f"%{yuzde:5.1f} · {rapor.ortalama_islem_ms:6.1f} ms/kare",
            end="" if not son else "\n",
            flush=True,
        )


def video_grubunu_isle(videolar: Sequence[str], cikti_klasoru: str, model,
                       ayarlar: VideoAyarlari, devam_et: bool = False,
                       ilerleme_factory=KonsolIlerleme):
    """Birden çok videoyu sırayla işle; isteğe bağlı olarak hatadan sonra devam et."""
    raporlar, hatalar = [], []
    for sira, girdi in enumerate(videolar, 1):
        cikti = cikti_yolu_olustur(girdi, cikti_klasoru)
        print(f"[{sira}/{len(videolar)}] {os.path.basename(girdi)} -> {os.path.basename(cikti)}")
        try:
            rapor = video_isle(
                girdi, cikti, model, ayarlar,
                ilerleme=ilerleme_factory(),
            )
            raporlar.append(rapor)
            print(f"  ✓ {rapor.insan_ozeti()}")
        except Exception as hata:
            hatalar.append((girdi, hata))
            print(f"  ✗ {type(hata).__name__}: {hata}", file=sys.stderr)
            if not devam_et:
                break
    return raporlar, hatalar


def _argumanlar():
    varsayilan_ayar, _ = ayar_yukle()
    esikler = esikleri_yukle()
    ap = argparse.ArgumentParser(
        description="Videolardaki yüz ve plakaları tespit, takip ve anonimleştir",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("girdi", help="video dosyası veya video klasörü")
    ap.add_argument("--cikti", default=os.path.join(OUTPUTS, "video"), help="çıktı klasörü")
    ap.add_argument("--ozyinelemeli", action="store_true", help="alt klasörlerdeki videoları da bul")
    ap.add_argument("--devam-et", action="store_true", help="bir video hata verirse diğerlerine devam et")
    ap.add_argument("--uzerine-yaz", action="store_true")
    ap.add_argument("--ayar", choices=sorted(AYARLAR), default=varsayilan_ayar)
    ap.add_argument("--esik-yuz", type=float, default=esikler["yuz"])
    ap.add_argument("--esik-plaka", type=float, default=esikler["plaka"])
    ap.add_argument("--yontem", choices=YONTEMLER, default="gauss")
    ap.add_argument("--cihaz", default=None, help="cpu, mps veya 0 (NVIDIA)")
    ap.add_argument("--algilama-araligi", type=int, default=3,
                    help="YOLO'nun kaç karede bir çalışacağı")
    ap.add_argument("--takipsiz", action="store_true",
                    help="kare takibini kapat (algılama aralığı 1 olmalı)")
    ap.add_argument("--takip-iou", type=float, default=0.20)
    ap.add_argument("--takip-merkez", type=float, default=1.25)
    ap.add_argument("--maks-kayip", type=int, default=3,
                    help="iz silinmeden önce kaç model turu bekleneceği")
    ap.add_argument("--genisletme", type=float, default=B.GENISLETME,
                    help="anonim kutuyu her yönde büyütme oranı")
    ap.add_argument("--guc", type=float, default=None,
                    help="Gaussian çekirdek oranı veya piksel blok sayısı")
    ap.add_argument("--etiketler", action="store_true", help="anonim videoya tespit kutularını çiz")
    ap.add_argument("--baslangic", type=float, default=0.0, help="başlangıç saniyesi")
    ap.add_argument("--bitis", type=float, default=None, help="bitiş saniyesi")
    ap.add_argument("--json-yok", action="store_true")
    ap.add_argument("--csv-yok", action="store_true")
    ap.add_argument("--model", default=T.MODEL_YOLU, help="YOLO model dosyası")
    return ap.parse_args()


def main():
    args = _argumanlar()
    try:
        ayarlar = VideoAyarlari(
            ayar_adi=args.ayar,
            esik_yuz=args.esik_yuz,
            esik_plaka=args.esik_plaka,
            yontem=args.yontem,
            cihaz=args.cihaz,
            algilama_araligi=args.algilama_araligi,
            takip_acik=not args.takipsiz,
            takip_iou=args.takip_iou,
            takip_merkez=args.takip_merkez,
            maks_kayip=args.maks_kayip,
            genisletme=args.genisletme,
            bulaniklik_gucu=args.guc,
            etiketler=args.etiketler,
            baslangic=args.baslangic,
            bitis=args.bitis,
            json_raporu=not args.json_yok,
            csv_raporu=not args.csv_yok,
            uzerine_yaz=args.uzerine_yaz,
        )
        videolar = video_dosyalari_bul(args.girdi, args.ozyinelemeli)
        if not videolar:
            raise VideoHatasi("Desteklenen video bulunamadı")
    except (ValueError, VideoHatasi) as hata:
        sys.exit(str(hata))

    print(
        f"{len(videolar)} video · ayar={ayarlar.ayar_adi} · yöntem={ayarlar.yontem} · "
        f"algılama aralığı={ayarlar.algilama_araligi} · takip={'açık' if ayarlar.takip_acik else 'kapalı'}"
    )
    model = T.model_yukle(args.model)
    raporlar, hatalar = video_grubunu_isle(
        videolar, args.cikti, model, ayarlar, devam_et=args.devam_et
    )

    print(f"\nTamamlanan: {len(raporlar)} · Hatalı: {len(hatalar)}")
    if raporlar:
        toplam_kare = sum(r.islenen_kare for r in raporlar)
        print(f"İşlenen toplam kare: {toplam_kare}")
        print(f"Çıktı klasörü: {os.path.abspath(args.cikti)}")
    if hatalar:
        sys.exit(1)


if __name__ == "__main__":
    main()
