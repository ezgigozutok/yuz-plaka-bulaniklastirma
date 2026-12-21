"""Video anonimleştirme işleminin makine ve insan tarafından okunabilir raporu."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set
import csv
import json
import os
import time


def utc_simdi() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sure_bicimlendir(saniye: float) -> str:
    saniye = max(0, int(round(saniye)))
    saat, kalan = divmod(saniye, 3600)
    dakika, saniye = divmod(kalan, 60)
    return f"{saat:02d}:{dakika:02d}:{saniye:02d}"


@dataclass
class KareKaydi:
    kare_no: int
    zaman_saniye: float
    yuz: int
    plaka: int
    model_tespiti: int
    takip_tespiti: int
    model_calisti: bool
    islem_ms: float


@dataclass
class VideoRaporu:
    girdi: str
    cikti: str
    ayar: str
    yontem: str
    cihaz: str
    fps: float
    genislik: int
    yukseklik: int
    toplam_kare: int
    algilama_araligi: int
    esikler: Dict[str, float]
    takip_acik: bool
    baslangic_utc: str = field(default_factory=utc_simdi)
    bitis_utc: Optional[str] = None
    durum: str = "çalışıyor"
    islenen_kare: int = 0
    model_cagrisi: int = 0
    yuz_kare_toplami: int = 0
    plaka_kare_toplami: int = 0
    takipten_kutu_toplami: int = 0
    modelden_kutu_toplami: int = 0
    toplam_islem_saniye: float = 0.0
    hata: Optional[str] = None
    kareler: List[KareKaydi] = field(default_factory=list)
    _baslama_monotonik: float = field(default_factory=time.perf_counter, repr=False)
    _yuz_izleri: Set[int] = field(default_factory=set, repr=False)
    _plaka_izleri: Set[int] = field(default_factory=set, repr=False)

    def kare_ekle(self, kare_no: int, zaman_saniye: float, tespitler: Iterable[dict],
                  model_calisti: bool, islem_ms: float):
        tespitler = list(tespitler)
        yuz = sum(t.get("sinif") == "yuz" for t in tespitler)
        plaka = sum(t.get("sinif") == "plaka" for t in tespitler)
        model_tespiti = sum(t.get("kaynak", "tespit") == "tespit" for t in tespitler)
        takip_tespiti = len(tespitler) - model_tespiti

        self.islenen_kare += 1
        self.model_cagrisi += int(model_calisti)
        self.yuz_kare_toplami += yuz
        self.plaka_kare_toplami += plaka
        self.modelden_kutu_toplami += model_tespiti
        self.takipten_kutu_toplami += takip_tespiti
        self.toplam_islem_saniye += max(0.0, islem_ms / 1000.0)

        for t in tespitler:
            iz_id = t.get("iz_id")
            if not isinstance(iz_id, int):
                continue
            if t.get("sinif") == "yuz":
                self._yuz_izleri.add(iz_id)
            elif t.get("sinif") == "plaka":
                self._plaka_izleri.add(iz_id)

        self.kareler.append(KareKaydi(
            kare_no=int(kare_no),
            zaman_saniye=round(float(zaman_saniye), 4),
            yuz=yuz,
            plaka=plaka,
            model_tespiti=model_tespiti,
            takip_tespiti=takip_tespiti,
            model_calisti=bool(model_calisti),
            islem_ms=round(float(islem_ms), 3),
        ))

    @property
    def benzersiz_yuz(self) -> int:
        return len(self._yuz_izleri)

    @property
    def benzersiz_plaka(self) -> int:
        return len(self._plaka_izleri)

    @property
    def ortalama_islem_ms(self) -> float:
        return 1000.0 * self.toplam_islem_saniye / self.islenen_kare if self.islenen_kare else 0.0

    @property
    def isleme_fps(self) -> float:
        return self.islenen_kare / self.toplam_islem_saniye if self.toplam_islem_saniye > 0 else 0.0

    @property
    def ilerleme(self) -> float:
        return min(1.0, self.islenen_kare / self.toplam_kare) if self.toplam_kare else 0.0

    def tamamla(self):
        self.bitis_utc = utc_simdi()
        self.durum = "tamamlandı"
        self.toplam_islem_saniye = max(
            self.toplam_islem_saniye,
            time.perf_counter() - self._baslama_monotonik,
        )

    def basarisiz(self, hata: Exception):
        self.bitis_utc = utc_simdi()
        self.durum = "hata"
        self.hata = f"{type(hata).__name__}: {hata}"
        self.toplam_islem_saniye = max(
            self.toplam_islem_saniye,
            time.perf_counter() - self._baslama_monotonik,
        )

    def ozet(self) -> Dict[str, object]:
        return {
            "durum": self.durum,
            "girdi": self.girdi,
            "cikti": self.cikti,
            "ayar": self.ayar,
            "yontem": self.yontem,
            "cihaz": self.cihaz,
            "cozunurluk": f"{self.genislik}x{self.yukseklik}",
            "video_fps": round(self.fps, 3),
            "toplam_kare": self.toplam_kare,
            "islenen_kare": self.islenen_kare,
            "ilerleme": round(self.ilerleme, 4),
            "model_cagrisi": self.model_cagrisi,
            "benzersiz_yuz": self.benzersiz_yuz,
            "benzersiz_plaka": self.benzersiz_plaka,
            "yuz_kare_toplami": self.yuz_kare_toplami,
            "plaka_kare_toplami": self.plaka_kare_toplami,
            "modelden_kutu_toplami": self.modelden_kutu_toplami,
            "takipten_kutu_toplami": self.takipten_kutu_toplami,
            "ortalama_islem_ms": round(self.ortalama_islem_ms, 3),
            "isleme_fps": round(self.isleme_fps, 3),
            "toplam_islem_saniye": round(self.toplam_islem_saniye, 3),
            "baslangic_utc": self.baslangic_utc,
            "bitis_utc": self.bitis_utc,
            "hata": self.hata,
            "algilama_araligi": self.algilama_araligi,
            "takip_acik": self.takip_acik,
            "esikler": dict(self.esikler),
        }

    def sozluk(self, kareleri_ekle: bool = True) -> Dict[str, object]:
        sonuc = self.ozet()
        if kareleri_ekle:
            sonuc["kareler"] = [asdict(k) for k in self.kareler]
        return sonuc

    def insan_ozeti(self) -> str:
        return (
            f"{self.islenen_kare}/{self.toplam_kare} kare · "
            f"{self.benzersiz_yuz} benzersiz yüz · {self.benzersiz_plaka} benzersiz plaka · "
            f"{self.isleme_fps:.1f} işleme FPS · {sure_bicimlendir(self.toplam_islem_saniye)}"
        )


def _atomik_metin_yaz(hedef: Path, yazici):
    hedef.parent.mkdir(parents=True, exist_ok=True)
    gecici = hedef.with_name(f".{hedef.name}.gecici")
    try:
        yazici(gecici)
        os.replace(gecici, hedef)
    except Exception:
        try:
            gecici.unlink(missing_ok=True)
        except TypeError:
            if gecici.exists():
                gecici.unlink()
        raise


def json_yaz(rapor: VideoRaporu, yol: str, kareleri_ekle: bool = True) -> str:
    hedef = Path(yol)

    def yaz(gecici):
        with gecici.open("w", encoding="utf-8") as f:
            json.dump(rapor.sozluk(kareleri_ekle), f, ensure_ascii=False, indent=2)

    _atomik_metin_yaz(hedef, yaz)
    return str(hedef)


CSV_ALANLARI = [
    "kare_no", "zaman_saniye", "yuz", "plaka", "model_tespiti",
    "takip_tespiti", "model_calisti", "islem_ms",
]


def csv_yaz(rapor: VideoRaporu, yol: str) -> str:
    hedef = Path(yol)

    def yaz(gecici):
        with gecici.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_ALANLARI)
            writer.writeheader()
            writer.writerows(asdict(k) for k in rapor.kareler)

    _atomik_metin_yaz(hedef, yaz)
    return str(hedef)
