"""
Model ağırlıklarını indirir - 8. hafta (FOG-9, FOG-10)

README'deki 'mkdir -p models && curl ...' komutu Windows'un komut isteminde çalışmıyor.
Bu betik aynı dosyayı yalnızca Python ile indirir; Windows, macOS ve Linux'ta aynı komut:

    python src/model_indir.py

Model: YOLO26m Face & License-Plate v3.0.0, ~130 MB (raporlarda kaynak [7]).
Dosya models/ klasörüne iner; *.pt .gitignore'da olduğu için GitHub'a gitmez.
"""

import os
import sys
import urllib.request

from tespit import MODEL_LINKI, MODEL_YOLU
from ortak import PROJE

BEKLENEN_BOYUT = 131_253_871        # v3.0.0 sürümünün bayt cinsinden boyutu


def indir(url, hedef, parca=1 << 20):
    """1 MB'lık parçalarla indirir; yüzde yalnızca değiştiğinde yazılır."""
    with urllib.request.urlopen(url) as yanit, open(hedef, "wb") as f:
        toplam, inen, son = int(yanit.headers.get("Content-Length", 0)), 0, -1
        while veri := yanit.read(parca):
            f.write(veri)
            inen += len(veri)
            yuzde = inen * 100 // toplam if toplam else 0
            if yuzde != son:
                print(f"\r  %{yuzde}", end="", flush=True)
                son = yuzde


if __name__ == "__main__":
    hedef = os.path.join(PROJE, MODEL_YOLU)
    if os.path.exists(hedef) and os.path.getsize(hedef) == BEKLENEN_BOYUT:
        print(f"Model zaten var: {os.path.relpath(hedef)}")
        sys.exit(0)
    os.makedirs(os.path.dirname(hedef), exist_ok=True)
    print(f"İndiriliyor: {MODEL_LINKI}")
    indir(MODEL_LINKI, hedef + ".indiriliyor")
    os.replace(hedef + ".indiriliyor", hedef)        # yarım kalan indirme model gibi görünmesin
    boyut = os.path.getsize(hedef)
    print(f"\nKaydedildi: {os.path.relpath(hedef)} ({boyut / 1e6:.0f} MB)")
    if boyut != BEKLENEN_BOYUT:
        print(f"  ! Boyut beklenenden farklı ({BEKLENEN_BOYUT} bayt). Sürüm değişmiş olabilir; "
              "sonuçlar raporlardakinden farklı çıkabilir.")
