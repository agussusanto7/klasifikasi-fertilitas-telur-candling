"""Buat ulang gambar dan peluang untuk diagram di halaman Model. Jalankan lagi setelah bobot diganti:

python scripts/buat_alur.py
"""
import json
import sys
from pathlib import Path

from PIL import Image

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR))

from src.config import CLASSES, ENSEMBLE, LABEL_ID, Paths  # noqa: E402
from src.gradcam import GradCAM  # noqa: E402
from src.predictor import EggPredictor  # noqa: E402

# Pada foto ini telur kecil di dalam bingkai dan kedua model melihat bagian yang berbeda.
CONTOH = "mati_3"


def simpan(gambar, nama):
    Image.fromarray(gambar).save(AKAR / "static" / "alur" / f"{nama}.webp", quality=86, method=6)


def main():
    prediktor = EggPredictor(Paths(AKAR))
    data = (AKAR / "outputs" / "samples" / f"{CONTOH}.jpg").read_bytes()
    asli = prediktor.cropper.decode(data)
    hasil = prediktor.predict(data, ENSEMBLE)
    simpan(asli, "asli")
    simpan(hasil.image, "potong")
    for nama, peta in hasil.cams.items():
        simpan(GradCAM.overlay(hasil.image, peta), nama)

    def baca(probs):
        return {LABEL_ID[c]: round(float(p), 6) for c, p in zip(CLASSES, probs)}

    isi = {"contoh": CONTOH, "ukuran": [asli.shape[1], asli.shape[0]], "tebakan": hasil.label,
           "peluang": {**{n: baca(p) for n, p in hasil.per_model.items()}, ENSEMBLE: baca(hasil.probs)}}
    (AKAR / "static" / "alur" / "alur.json").write_text(json.dumps(isi, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
