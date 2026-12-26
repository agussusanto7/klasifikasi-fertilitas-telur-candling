"""Bagian yang dipakai bersama oleh app.py dan semua halaman di folder halaman/."""
import base64
import json
import re
from dataclasses import dataclass
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import CLASSES, ENSEMBLE, LABEL_ID, MODEL_NAMES, Paths

PATHS = Paths()
STATIS = PATHS.root / "static"
PILIHAN = MODEL_NAMES + [ENSEMBLE]
GABUNGAN = "(ResNet50 + MobileNetV2)"
REPO = "https://github.com/agussusanto7/klasifikasi-fertilitas-telur-candling"
KAGGLE = "https://www.kaggle.com/datasets/hlnkmb/chicken-egg-analysis-dataset"
FIGMA = "https://www.figma.com/community/file/1277399551333222701/chicken-meat-website"


def data_uri(nama):
    """Isi gambar di static/ sebagai data URI, supaya tetap tampil tanpa setelan enableStaticServing di server."""
    isi = base64.b64encode((STATIS / nama).read_bytes()).decode()
    return f"data:image/webp;base64,{isi}"


def persen(x, desimal=0):
    return f"{x * 100:.{desimal}f}%".replace(".", ",")


def persen_peluang(p, desimal=1, ringkas=False):
    """Peluang softmax tidak pernah tepat 0 atau 1, jadi nilai ekstrem ditulis sebagai batas. ringkas: pakai < dan >."""
    atas, bawah = ("&gt;", "&lt;") if ringkas else ("di atas ", "di bawah ")
    batas = 10 ** -(desimal + 2)
    if p >= 1 - batas / 2:
        return atas + persen(1 - batas, desimal)
    return bawah + persen(batas, desimal) if p < batas / 2 else persen(p, desimal)


def angka(x, desimal=1):
    return f"{x:,.{desimal}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


@dataclass(frozen=True)
class HasilUji:
    """Isi folder outputs/ yang ditulis notebook. tabel bernilai None bila evaluasi belum pernah dijalankan."""

    hilang: list
    info: dict
    terbaik: str
    tabel: pd.DataFrame | None
    laporan: str
    n_uji: int | None
    berkas_tuning = PATHS.metrics / "tuning.csv"

    def akurasi(self, model):
        return float(self.tabel.loc[self.tabel["Model"] == model, "Accuracy"].iloc[0])

    def salah(self, model):
        return round((1 - self.akurasi(model)) * self.n_uji) if self.n_uji else None

    def skor(self, model):
        """'597 dari 599', atau persen bila jumlah foto uji tidak tercatat di laporan."""
        if not self.n_uji:
            return persen(self.akurasi(model), 1)
        return f"{self.n_uji - self.salah(model)} dari {self.n_uji}"

    def per_kelas(self, model):
        """Baris tiap kelas dari laporan_klasifikasi.txt, atau None bila model itu tidak ada di sana."""
        bagian = re.search(rf"^{re.escape(model)}\n(.*?)accuracy", self.laporan, re.S | re.M)
        if not bagian:
            return None
        baris = []
        for c in sorted(CLASSES, key=LABEL_ID.get):
            presisi, recall, f1, jumlah = re.search(rf"^\s*{c}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", bagian[1],
                                                    re.M).groups()
            n = int(jumlah)
            baris.append({"kelas": LABEL_ID[c], "n": n, "salah": n - round(float(recall) * n),
                          "presisi": float(presisi), "recall": float(recall), "f1": float(f1)})
        return pd.DataFrame(baris)

    def audit_ukuran(self):
        """(akurasi dari ukuran foto saja, tebakan acak), atau None."""
        cocok = re.search(r"akurasi uji ([\d.]+) \(acak ([\d.]+)\)", self.laporan)
        return tuple(float(v) for v in cocok.groups()) if cocok else None


def hasil_uji():
    hilang = [p.relative_to(PATHS.root).as_posix()
              for p in [PATHS.weights(n) for n in MODEL_NAMES] + [PATHS.best_model_info] if not p.exists()]
    info = json.loads(PATHS.best_model_info.read_text(encoding="utf-8")) if PATHS.best_model_info.exists() else {}
    csv, txt = PATHS.metrics / "hasil.csv", PATHS.metrics / "laporan_klasifikasi.txt"
    laporan = txt.read_text(encoding="utf-8") if txt.exists() else ""
    jumlah = re.search(r"accuracy\s+[\d.]+\s+(\d+)", laporan)
    return HasilUji(hilang, info, info["terbaik"] if info.get("terbaik") in PILIHAN else MODEL_NAMES[0],
                    pd.read_csv(csv) if csv.exists() else None, laporan, int(jumlah[1]) if jumlah else None)


def foto_contoh():
    """Nama contoh -> berkas foto di outputs/samples."""
    return {p.stem: p for p in sorted(PATHS.samples.glob("*.jpg"))}


def kepala_halaman(judul, teks, telur=None):
    """Pita judul di atas tiap halaman selain Beranda. telur: nama berkas di static/ yang dipotong tepi kanan."""
    gambar = f'<img class="kepala-telur" src="{data_uri(telur)}" width="760" height="592" alt="">' if telur else ""
    with st.container(key="kepala"):
        st.html(f'<div class="kepala">{gambar}<h1>{judul}</h1><p>{teks}</p></div>')


def tabel_html(df, disorot=None, padat=False):
    """Tabel statis. Di layar sempit tiap baris menjadi blok berlabel; padat: labelnya di atas angka, beberapa sejajar."""
    kepala = "".join(f'<th scope="col">{escape(k)}</th>' for k in df.columns)
    baris = []
    for _, r in df.iterrows():
        sel = "".join(f'<td data-kolom="{escape(k)}">{escape(str(r[k]))}</td>' for k in df.columns[1:])
        dipilih = disorot is not None and disorot(r)
        kecil = "<small>dipakai aplikasi</small>" if dipilih else ""
        if r.iloc[0] == ENSEMBLE:
            kecil = f"<small>{GABUNGAN}</small>" + kecil
        baris.append(f'<tr{" class=pilihan" if dipilih else ""}><th scope="row">{escape(str(r.iloc[0]))}{kecil}</th>'
                     f'{sel}</tr>')
    return f'<table class="tabel{" padat" if padat else ""}"><thead><tr>{kepala}</tr></thead><tbody>{"".join(baris)}</tbody></table>'


@st.cache_data(show_spinner=False)
def _tanpa_tepi_putih(berkas, diubah, tanpa_judul):
    """Buang tepi putih gambar matplotlib. diubah ikut jadi kunci cache supaya berkas baru dibaca ulang."""
    with Image.open(berkas) as gambar:
        isi = np.asarray(gambar.convert("RGB"))
    berisi = isi.min(axis=2) < 250
    if tanpa_judul:
        awal = berisi.any(axis=1).argmax()
        berisi[:awal + (~berisi[awal:].any(axis=1)).argmax()] = False
    y, x = np.where(berisi.any(axis=1))[0], np.where(berisi.any(axis=0))[0]
    tepi = 16
    return isi[max(y[0] - tepi, 0):y[-1] + tepi, max(x[0] - tepi, 0):x[-1] + tepi]


def grafik(wadah, berkas, alt, caption=None, tanpa_judul=False):
    """Gambar dari outputs/figures. tanpa_judul: buang judul besar yang lebih lebar dari isinya."""
    gambar = _tanpa_tepi_putih(str(berkas), berkas.stat().st_mtime, tanpa_judul)
    tinggi, lebar = gambar.shape[:2]
    with wadah.container(key=f"grafik_{berkas.stem}"):
        # Rasionya ditulis ke CSS supaya halaman tidak meloncat saat gambar selesai dimuat.
        st.html(f"<style>.st-key-grafik_{berkas.stem} img {{ aspect-ratio: {lebar} / {tinggi}; }}</style>")
        st.image(gambar, caption=caption, width="content" if tanpa_judul else "stretch", alt=alt)
