import streamlit as st

from tampilan import FIGMA, KAGGLE, REPO, STATIS, data_uri

NAMA = "Cek Telur Tetas"

st.set_page_config(page_icon=str(STATIS / "telur_infertil.webp"), layout="wide")
st.html(STATIS / "gaya.css")
st.html(f"<style>.stApp {{ --marmer: url({data_uri('marmer.webp')}); }}</style>")

MENU = {"beranda": "Beranda", "periksa": "Periksa", "model": "Model", "evaluasi": "Evaluasi", "tentang": "Tentang"}
JUDUL_TAB = {"beranda": f"Klasifikasi Fertilitas Telur Ayam | {NAMA}", "periksa": f"Periksa foto telur | {NAMA}"}
rute = {nama: st.Page(f"halaman/{nama}.py", title=JUDUL_TAB.get(nama, f"{label} | {NAMA}"), default=nama == "beranda")
        for nama, label in MENU.items()}
aktif = st.navigation(list(rute.values()), position="hidden")
nama_aktif = next(nama for nama, halaman in rute.items() if halaman == aktif)


def alamat(nama):
    return "./" if nama == "beranda" else nama


kerangka = st.container(key="halaman", gap=None)

with kerangka.container(key="bilah"):
    tautan = "".join(f'<a href="{alamat(n)}" data-halaman="{n}"><span>{label}</span></a>' for n, label in MENU.items())
    st.html(f"""
    <header class="bilah">
      <a class="logo" href="./" data-halaman="beranda" aria-label="{NAMA}, ke beranda">{NAMA}</a>
      <nav aria-label="Halaman">{tautan}</nav>
      <a class="kode" href="{REPO}" target="_blank" rel="noopener">Kode di GitHub</a>
    </header>""")

# Isi halaman mengisi wadah ini paling akhir, supaya kaki halaman sudah tampil saat model masih menghitung.
isi = kerangka.container(key="isi", gap=None)

with kerangka.container(key="kaki"):
    st.html(f"""
    <footer class="marmer kaki">
      <span class="logo">{NAMA}</span>
      <p>Dibuat untuk UAP Praktikum Pembelajaran Mesin, kelas A, semester 7.</p>
      <ul>
        <li><a href="{REPO}" target="_blank" rel="noopener">Kode dan notebook di GitHub</a></li>
        <li><a href="{KAGGLE}" target="_blank" rel="noopener">Dataset di Kaggle</a></li>
      </ul>
      <p class="kredit">Tampilan dan tekstur marmer diadaptasi dari
        <a href="{FIGMA}" target="_blank" rel="noopener">Chicken Meat Website</a> karya Hamdi Thalat,
        <a href="https://creativecommons.org/licenses/by/4.0/deed.id" target="_blank" rel="noopener">CC BY 4.0</a>.
        Foto telur dari dataset di atas.</p>
    </footer>""")

with kerangka.container(key="rute"):
    for nama, halaman in rute.items():
        with st.container(key=f"rute_{nama}"):
            st.page_link(halaman, label=MENU[nama])
    skrip = (STATIS / "bilah.js").read_text(encoding="utf-8")
    st.html(f'<script data-halaman="{nama_aktif}">{skrip}</script>', unsafe_allow_javascript=True)

with isi:
    aktif.run()
