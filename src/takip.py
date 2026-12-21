"""Video kareleri arasında yüz ve plaka kutularını takip etme.

YOLO'yu her karede çalıştırmak pahalıdır. Bu modül, belirli aralıklarla alınan model
tespitlerini sınıf bazlı IoU ve merkez uzaklığıyla önceki izlerle eşleştirir. Ara karelerde
kutular son ölçülen hızla ilerletilir. Amaç bir kimlik tanıma sistemi kurmak değil, modelin
çalışmadığı karelerde anonimleştirme bölgesinin nesnenin üzerinde kalmasını sağlamaktır.

Modül OpenCV veya YOLO'ya bağlı değildir; ortak tespit sözlükleriyle çalışır ve birim
testlerinde tamamen yapay kutularla doğrulanabilir.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math

import numpy as np


Kutu = Sequence[float]
Tespit = Dict[str, object]


def kutu_alani(kutu: Kutu) -> float:
    """Negatif genişlik/yükseklikleri sıfır kabul ederek kutu alanını döndür."""
    x1, y1, x2, y2 = map(float, kutu)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def kutu_iou(a: Kutu, b: Kutu) -> float:
    """İki kutunun kesişim/birleşim oranı."""
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    kesisim = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    birlesim = kutu_alani(a) + kutu_alani(b) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def kutu_merkezi(kutu: Kutu) -> Tuple[float, float]:
    x1, y1, x2, y2 = map(float, kutu)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def normalize_merkez_uzakligi(a: Kutu, b: Kutu) -> float:
    """Merkez uzaklığını iki kutunun ortalama köşegeniyle normalize et.

    0 aynı merkez, 1 yaklaşık bir kutu köşegeni uzaklık anlamına gelir. Küçük ve büyük
    nesnelerin aynı piksel eşiğine zorlanmaması için mutlak piksel uzaklığı kullanılmaz.
    """
    acx, acy = kutu_merkezi(a)
    bcx, bcy = kutu_merkezi(b)
    uzaklik = math.hypot(acx - bcx, acy - bcy)
    aw, ah = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
    bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    olcek = (math.hypot(aw, ah) + math.hypot(bw, bh)) / 2.0
    return uzaklik / max(1.0, olcek)


def kutu_sinirla(kutu: Kutu, genislik: int, yukseklik: int) -> List[float]:
    """Kutuyu görüntü sınırlarına kırp ve koordinat sırasını düzelt."""
    x1, y1, x2, y2 = map(float, kutu)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return [
        min(max(0.0, x1), float(genislik)),
        min(max(0.0, y1), float(yukseklik)),
        min(max(0.0, x2), float(genislik)),
        min(max(0.0, y2), float(yukseklik)),
    ]


def gecerli_kutu(kutu: Kutu, en_az_kenar: float = 2.0) -> bool:
    """Dört sonlu koordinatlı ve yeterli boyuttaki kutuları kabul et."""
    if kutu is None or len(kutu) != 4:
        return False
    try:
        x1, y1, x2, y2 = map(float, kutu)
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(v) for v in (x1, y1, x2, y2)) and (
        x2 - x1 >= en_az_kenar and y2 - y1 >= en_az_kenar
    )


@dataclass(frozen=True)
class TakipAyarlari:
    """Hafif kutu takipçisinin davranışını belirleyen ayarlar."""

    iou_esigi: float = 0.20
    merkez_esigi: float = 1.25
    maks_kayip: int = 3
    hiz_yumusatma: float = 0.65
    hiz_sonumleme: float = 0.90
    guven_sonumleme: float = 0.96
    min_guven: float = 0.01

    def __post_init__(self):
        for ad in ("iou_esigi", "hiz_yumusatma", "hiz_sonumleme", "guven_sonumleme", "min_guven"):
            deger = getattr(self, ad)
            if not 0 <= deger <= 1:
                raise ValueError(f"{ad} 0 ile 1 arasında olmalı")
        if self.merkez_esigi < 0:
            raise ValueError("merkez_esigi negatif olamaz")
        if self.maks_kayip < 0:
            raise ValueError("maks_kayip negatif olamaz")


@dataclass
class Iz:
    """Tek bir yüz veya plakanın zaman içindeki durumu."""

    kimlik: int
    sinif: str
    kutu: np.ndarray
    guven: float
    ilk_kare: int
    son_kare: int
    hiz: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    eslesme_sayisi: int = 1
    kayip_sayisi: int = 0
    kaynak: str = "tespit"

    @property
    def yas(self) -> int:
        return self.son_kare - self.ilk_kare + 1

    def tahmin_et(self, kare_no: int, ayarlar: TakipAyarlari, boyut: Tuple[int, int]):
        """Kutuyu ölçülen hızla istenen kareye ilerlet."""
        fark = max(0, kare_no - self.son_kare)
        if fark:
            self.kutu = self.kutu + self.hiz * fark
            self.hiz *= ayarlar.hiz_sonumleme ** fark
            self.guven *= ayarlar.guven_sonumleme ** fark
            self.son_kare = kare_no
        genislik, yukseklik = boyut
        self.kutu = np.asarray(kutu_sinirla(self.kutu, genislik, yukseklik), dtype=np.float32)
        self.kaynak = "takip"

    def olcumle_guncelle(self, tespit: Tespit, kare_no: int, ayarlar: TakipAyarlari,
                         boyut: Tuple[int, int]):
        """Yeni model tespitiyle konum, hız ve güveni güncelle."""
        genislik, yukseklik = boyut
        yeni = np.asarray(kutu_sinirla(tespit["kutu"], genislik, yukseklik), dtype=np.float32)
        delta = yeni - self.kutu
        a = ayarlar.hiz_yumusatma
        self.hiz = a * self.hiz + (1.0 - a) * delta
        self.kutu = yeni
        self.guven = float(tespit.get("guven", self.guven))
        self.son_kare = kare_no
        self.eslesme_sayisi += 1
        self.kayip_sayisi = 0
        self.kaynak = "tespit"

    def sozluk(self) -> Tespit:
        """İzi projenin ortak tespit biçimine dönüştür."""
        return {
            "sinif": self.sinif,
            "kutu": [int(round(v)) for v in self.kutu.tolist()],
            "guven": round(float(self.guven), 4),
            "iz_id": self.kimlik,
            "kaynak": self.kaynak,
        }


class KutuTakipci:
    """Sınıf duyarlı, doğrusal hareket tahminli çoklu kutu takipçisi."""

    def __init__(self, ayarlar: Optional[TakipAyarlari] = None):
        self.ayarlar = ayarlar or TakipAyarlari()
        self._izler: Dict[int, Iz] = {}
        self._siradaki_kimlik = 1
        self._son_kare = -1
        self._boyut: Optional[Tuple[int, int]] = None
        self.olusturulan_iz_sayisi = 0

    @property
    def izler(self) -> Tuple[Iz, ...]:
        return tuple(self._izler[k] for k in sorted(self._izler))

    def sifirla(self):
        self._izler.clear()
        self._siradaki_kimlik = 1
        self._son_kare = -1
        self._boyut = None
        self.olusturulan_iz_sayisi = 0

    def _boyutu_dogrula(self, boyut: Tuple[int, int]):
        if len(boyut) != 2 or boyut[0] <= 0 or boyut[1] <= 0:
            raise ValueError("boyut (genişlik, yükseklik) ve pozitif olmalı")
        if self._boyut is not None and self._boyut != boyut:
            raise ValueError("video sırasında kare boyutu değişemez")
        self._boyut = boyut

    def _kareyi_dogrula(self, kare_no: int):
        if kare_no < 0:
            raise ValueError("kare_no negatif olamaz")
        if kare_no < self._son_kare:
            raise ValueError("kareler artan sırada işlenmeli")

    def tahmin_et(self, kare_no: int, boyut: Tuple[int, int]) -> List[Tespit]:
        """Yeni model ölçümü olmadan bütün aktif izleri belirtilen kareye ilerlet."""
        self._boyutu_dogrula(boyut)
        self._kareyi_dogrula(kare_no)
        for iz in self._izler.values():
            iz.tahmin_et(kare_no, self.ayarlar, boyut)
        self._son_kare = kare_no
        self._temizle()
        return self.aktif_tespitler()

    def guncelle(self, tespitler: Iterable[Tespit], kare_no: int,
                 boyut: Tuple[int, int]) -> List[Tespit]:
        """Model tespitlerini izlerle eşleştir, yeni izleri ekle ve kayıpları kaldır."""
        self._boyutu_dogrula(boyut)
        self._kareyi_dogrula(kare_no)
        if kare_no > self._son_kare:
            self.tahmin_et(kare_no, boyut)

        temiz = self._tespitleri_temizle(tespitler, boyut)
        eslesmeler, bos_izler, bos_tespitler = self._eslestir(temiz)

        for iz_id, tespit_no in eslesmeler:
            self._izler[iz_id].olcumle_guncelle(
                temiz[tespit_no], kare_no, self.ayarlar, boyut
            )

        for iz_id in bos_izler:
            iz = self._izler[iz_id]
            iz.kayip_sayisi += 1
            iz.kaynak = "takip"

        for tespit_no in bos_tespitler:
            self._iz_olustur(temiz[tespit_no], kare_no, boyut)

        self._son_kare = kare_no
        self._temizle()
        return self.aktif_tespitler()

    def _tespitleri_temizle(self, tespitler: Iterable[Tespit],
                            boyut: Tuple[int, int]) -> List[Tespit]:
        genislik, yukseklik = boyut
        sonuc = []
        for t in tespitler:
            if not isinstance(t, dict) or not isinstance(t.get("sinif"), str):
                continue
            if not gecerli_kutu(t.get("kutu")):
                continue
            kutu = kutu_sinirla(t["kutu"], genislik, yukseklik)
            if not gecerli_kutu(kutu):
                continue
            try:
                guven = float(t.get("guven", 0.0))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(guven):
                continue
            sonuc.append({"sinif": t["sinif"], "kutu": kutu, "guven": min(1.0, max(0.0, guven))})
        return sonuc

    def _eslestir(self, tespitler: List[Tespit]):
        """Aday çiftleri puanlayıp açgözlü ve bire bir eşleştir."""
        adaylar = []
        for iz_id, iz in self._izler.items():
            for no, t in enumerate(tespitler):
                if iz.sinif != t["sinif"]:
                    continue
                iou = kutu_iou(iz.kutu, t["kutu"])
                uzaklik = normalize_merkez_uzakligi(iz.kutu, t["kutu"])
                if iou < self.ayarlar.iou_esigi and uzaklik > self.ayarlar.merkez_esigi:
                    continue
                # IoU öncelikli; yakın merkez, hızlı harekette eşleşmeyi kurtarır.
                puan = iou + max(0.0, 1.0 - uzaklik / max(self.ayarlar.merkez_esigi, 1e-9)) * 0.25
                adaylar.append((puan, iz_id, no))

        kullanilan_iz, kullanilan_tespit, eslesmeler = set(), set(), []
        for _, iz_id, no in sorted(adaylar, reverse=True):
            if iz_id in kullanilan_iz or no in kullanilan_tespit:
                continue
            kullanilan_iz.add(iz_id)
            kullanilan_tespit.add(no)
            eslesmeler.append((iz_id, no))

        bos_izler = set(self._izler) - kullanilan_iz
        bos_tespitler = set(range(len(tespitler))) - kullanilan_tespit
        return eslesmeler, bos_izler, bos_tespitler

    def _iz_olustur(self, tespit: Tespit, kare_no: int, boyut: Tuple[int, int]):
        genislik, yukseklik = boyut
        iz = Iz(
            kimlik=self._siradaki_kimlik,
            sinif=str(tespit["sinif"]),
            kutu=np.asarray(kutu_sinirla(tespit["kutu"], genislik, yukseklik), dtype=np.float32),
            guven=float(tespit["guven"]),
            ilk_kare=kare_no,
            son_kare=kare_no,
        )
        self._izler[iz.kimlik] = iz
        self._siradaki_kimlik += 1
        self.olusturulan_iz_sayisi += 1

    def _temizle(self):
        silinecek = [
            iz_id for iz_id, iz in self._izler.items()
            if iz.kayip_sayisi > self.ayarlar.maks_kayip
            or iz.guven < self.ayarlar.min_guven
            or not gecerli_kutu(iz.kutu)
        ]
        for iz_id in silinecek:
            del self._izler[iz_id]

    def aktif_tespitler(self) -> List[Tespit]:
        return [iz.sozluk() for iz in self.izler]
