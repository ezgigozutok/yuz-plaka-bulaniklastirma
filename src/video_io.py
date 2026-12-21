"""Video anonimleştirme için güvenli giriş/çıkış yardımcıları.

OpenCV'nin VideoCapture/VideoWriter ayrıntılarını ana işlem hattından ayırır. Çıktı önce
geçici bir dosyaya yazılır; işlem başarıyla biterse hedefe atomik olarak taşınır. Böylece
yarıda kesilen bir çalışma, tamamlanmış gibi görünen bozuk bir çıktı bırakmaz.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple
import math
import os

import cv2
import numpy as np


VIDEO_UZANTILARI = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")

# OpenCV derlemesine göre bazı kodekler bulunmayabilir. Sırayla denenir.
KODEK_ADAYLARI = {
    ".mp4": ("avc1", "mp4v"),
    ".m4v": ("avc1", "mp4v"),
    ".mov": ("avc1", "mp4v"),
    ".avi": ("XVID", "MJPG"),
    ".webm": ("VP90", "VP80"),
    ".mkv": ("avc1", "mp4v", "XVID"),
}


class VideoHatasi(RuntimeError):
    """Video açma, doğrulama veya yazma hatası."""


@dataclass(frozen=True)
class VideoBilgisi:
    yol: str
    genislik: int
    yukseklik: int
    fps: float
    kare_sayisi: int
    sure_saniye: float

    @property
    def boyut(self) -> Tuple[int, int]:
        return self.genislik, self.yukseklik

    @property
    def bos(self) -> bool:
        return self.kare_sayisi <= 0

    def kareden_saniyeye(self, kare_no: int) -> float:
        return kare_no / self.fps

    def saniyeden_kareye(self, saniye: float) -> int:
        return int(round(saniye * self.fps))


def video_uzantisi_mi(yol) -> bool:
    return Path(yol).suffix.lower() in VIDEO_UZANTILARI


def video_dosyalari_bul(girdi: str, ozyinelemeli: bool = False) -> List[str]:
    """Tek dosyayı veya klasördeki desteklenen videoları sıralı döndür."""
    yol = Path(girdi).expanduser()
    if yol.is_file():
        if not video_uzantisi_mi(yol):
            raise VideoHatasi(f"Desteklenmeyen video uzantısı: {yol.suffix or '(yok)'}")
        return [str(yol)]
    if not yol.exists():
        raise VideoHatasi(f"Girdi bulunamadı: {girdi}")
    if not yol.is_dir():
        raise VideoHatasi(f"Girdi dosya veya klasör olmalı: {girdi}")

    adaylar = yol.rglob("*") if ozyinelemeli else yol.glob("*")
    return sorted(str(p) for p in adaylar if p.is_file() and video_uzantisi_mi(p))


def guvenli_dosya_govdesi(ad: str) -> str:
    """Rapor/çıktı adında sorun çıkarabilecek karakterleri sadeleştir."""
    sonuc = "".join(c if c.isalnum() or c in "-_." else "_" for c in ad.strip())
    sonuc = sonuc.strip("._")
    return sonuc or "video"


def cikti_yolu_olustur(girdi: str, cikti_klasoru: str, ek: str = "anonim",
                        uzanti: str = ".mp4") -> str:
    if not uzanti.startswith("."):
        uzanti = "." + uzanti
    govde = guvenli_dosya_govdesi(Path(girdi).stem)
    return str(Path(cikti_klasoru) / f"{govde}_{ek}{uzanti.lower()}")


def kodek_adaylari(uzanti: str) -> Sequence[str]:
    return KODEK_ADAYLARI.get(uzanti.lower(), ("mp4v",))


def kare_araligi(bilgi: VideoBilgisi, baslangic: float = 0.0,
                 bitis: Optional[float] = None) -> Tuple[int, int]:
    """[başlangıç, bitiş) kare aralığını video sınırlarına kırp."""
    if not math.isfinite(baslangic) or baslangic < 0:
        raise VideoHatasi("Başlangıç saniyesi negatif veya geçersiz olamaz")
    if bitis is not None and (not math.isfinite(bitis) or bitis <= baslangic):
        raise VideoHatasi("Bitiş saniyesi başlangıçtan büyük olmalı")

    ilk = min(bilgi.kare_sayisi, max(0, int(math.floor(baslangic * bilgi.fps))))
    son = bilgi.kare_sayisi
    if bitis is not None:
        son = min(son, max(ilk, int(math.ceil(bitis * bilgi.fps))))
    return ilk, son


def _pozitif_sonlu(deger) -> bool:
    try:
        return math.isfinite(float(deger)) and float(deger) > 0
    except (TypeError, ValueError):
        return False


def video_bilgisi_oku(capture, yol: str) -> VideoBilgisi:
    """Açık VideoCapture nesnesinin metadatasını doğrula."""
    genislik = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    yukseklik = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    kare_sayisi = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))

    if genislik <= 0 or yukseklik <= 0:
        raise VideoHatasi(f"Video boyutu okunamadı: {yol}")
    if not _pozitif_sonlu(fps):
        raise VideoHatasi(f"Video FPS değeri okunamadı: {yol}")
    if kare_sayisi < 0:
        kare_sayisi = 0
    return VideoBilgisi(
        yol=str(yol),
        genislik=genislik,
        yukseklik=yukseklik,
        fps=fps,
        kare_sayisi=kare_sayisi,
        sure_saniye=kare_sayisi / fps if kare_sayisi else 0.0,
    )


class VideoOkuyucu:
    """VideoCapture için bağlam yöneticisi ve sınırlı kare iteratorü."""

    def __init__(self, yol: str, baslangic: float = 0.0, bitis: Optional[float] = None,
                 capture_factory=None):
        self.yol = str(yol)
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._capture = self._capture_factory(self.yol)
        if not self._capture or not self._capture.isOpened():
            if self._capture:
                self._capture.release()
            raise VideoHatasi(f"Video açılamadı: {self.yol}")
        try:
            self.bilgi = video_bilgisi_oku(self._capture, self.yol)
            self.ilk_kare, self.son_kare = kare_araligi(self.bilgi, baslangic, bitis)
            self._siradaki = self.ilk_kare
            if self.ilk_kare:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, self.ilk_kare)
        except Exception:
            self._capture.release()
            raise

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        while self._siradaki < self.son_kare:
            basarili, kare = self._capture.read()
            if not basarili or kare is None:
                break
            no = self._siradaki
            self._siradaki += 1
            yield no, kare

    @property
    def beklenen_kare_sayisi(self) -> int:
        return max(0, self.son_kare - self.ilk_kare)

    def kapat(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.kapat()
        return False


def kareyi_bgr_yap(kare: np.ndarray, boyut: Tuple[int, int]) -> np.ndarray:
    """Yazıcıya giden kareyi uint8 BGR ve beklenen boyuta getir."""
    if not isinstance(kare, np.ndarray) or kare.size == 0:
        raise VideoHatasi("Yazılacak kare boş veya NumPy dizisi değil")
    if kare.ndim == 2:
        kare = cv2.cvtColor(kare, cv2.COLOR_GRAY2BGR)
    elif kare.ndim == 3 and kare.shape[2] == 4:
        kare = cv2.cvtColor(kare, cv2.COLOR_BGRA2BGR)
    elif kare.ndim != 3 or kare.shape[2] != 3:
        raise VideoHatasi("Kare 1, 3 veya 4 kanallı olmalı")
    if kare.dtype != np.uint8:
        kare = np.clip(kare, 0, 255).astype(np.uint8)
    genislik, yukseklik = boyut
    if kare.shape[1] != genislik or kare.shape[0] != yukseklik:
        raise VideoHatasi(
            f"Kare boyutu değişti: {kare.shape[1]}x{kare.shape[0]}, beklenen {genislik}x{yukseklik}"
        )
    return kare


class VideoYazici:
    """Başarılı bitişte atomik çıktı üreten VideoWriter sarmalayıcısı."""

    def __init__(self, hedef: str, fps: float, boyut: Tuple[int, int],
                 writer_factory=None, kodekler: Optional[Sequence[str]] = None):
        if not _pozitif_sonlu(fps):
            raise VideoHatasi("Çıktı FPS değeri pozitif olmalı")
        if len(boyut) != 2 or boyut[0] <= 0 or boyut[1] <= 0:
            raise VideoHatasi("Çıktı boyutu pozitif olmalı")

        self.hedef = Path(hedef)
        self.hedef.parent.mkdir(parents=True, exist_ok=True)
        self.gecici = self.hedef.with_name(f".{self.hedef.stem}.gecici{self.hedef.suffix}")
        self.fps = float(fps)
        self.boyut = int(boyut[0]), int(boyut[1])
        self.kare_sayisi = 0
        self.kodek = None
        self._tamamlandi = False
        self._writer_factory = writer_factory or cv2.VideoWriter
        self._writer = None

        adaylar = tuple(kodekler or kodek_adaylari(self.hedef.suffix))
        for kodek in adaylar:
            fourcc = cv2.VideoWriter_fourcc(*kodek)
            writer = self._writer_factory(str(self.gecici), fourcc, self.fps, self.boyut)
            if writer and writer.isOpened():
                self._writer = writer
                self.kodek = kodek
                break
            if writer:
                writer.release()
        if self._writer is None:
            raise VideoHatasi(f"Video yazıcı açılamadı; denenen kodekler: {', '.join(adaylar)}")

    def yaz(self, kare: np.ndarray):
        if self._writer is None:
            raise VideoHatasi("Video yazıcı kapalı")
        kare = kareyi_bgr_yap(kare, self.boyut)
        self._writer.write(kare)
        self.kare_sayisi += 1

    def tamamla(self) -> str:
        if self._tamamlandi:
            return str(self.hedef)
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.kare_sayisi <= 0:
            self.iptal()
            raise VideoHatasi("Hiç kare yazılmadığı için çıktı oluşturulmadı")
        if not self.gecici.exists():
            raise VideoHatasi(f"Video yazıcı geçici dosyayı oluşturmadı: {self.gecici}")
        os.replace(self.gecici, self.hedef)
        self._tamamlandi = True
        return str(self.hedef)

    def iptal(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        try:
            self.gecici.unlink(missing_ok=True)
        except TypeError:  # Python 3.7 uyumluluğu
            if self.gecici.exists():
                self.gecici.unlink()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.tamamla()
        else:
            self.iptal()
        return False
