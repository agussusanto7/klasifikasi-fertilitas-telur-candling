import base64
import math

import streamlit as st

from src.config import ENSEMBLE
from tampilan import GABUNGAN, data_uri, hasil_uji, persen

uji = hasil_uji()

# Telur setinggi 13 dalam petak 11 x 15, ujung runcingnya di atas.
TELUR = "M5.5 1C8 1 10 5 10 8.6A4.5 4.9 0 0 1 1 8.6C1 5 3 1 5.5 1Z"


def nampan(n, salah, baris):
    """SVG satu nampan: n telur menyala, yang salah ditebak digambar padam di ujung nampan."""
    kolom = math.ceil(n / baris)
    padam = {(i // baris, i % baris) for i in range(n - salah, n)}
    menyala = "".join(f"M{k * 11} {b * 15}h11v15h-11z" for k in range(kolom) for b in range(baris)
                      if k * baris + b < n and (k, b) not in padam)
    mati = "".join(f'<path transform="translate({k * 11} {b * 15})" d="{TELUR}"/>' for k, b in padam)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {kolom * 11} {baris * 15}" '
           f'width="{kolom * 11}" height="{baris * 15}"><defs><radialGradient id="c" cy=".6"><stop stop-color="#ffcf7d"/>'
           f'<stop offset="1" stop-color="#f08a24"/></radialGradient><pattern id="t" width="11" height="15" '
           f'patternUnits="userSpaceOnUse"><path d="{TELUR}" fill="url(#c)"/></pattern></defs>'
           f'<path d="{menyala}" fill="url(#t)"/><g fill="#0e101c" stroke="#fef9f3" stroke-width="1">{mati}</g></svg>')
    return f"data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}", kolom, baris


def baris_nampan(model):
    """Tiga nampan satu model, satu per kelas. Layar sempit memakai nampan yang lebih tinggi."""
    kelas = uji.per_kelas(model)
    if kelas is None:
        return ""
    isi = []
    for k in kelas.itertuples():
        teks = f"{model}, {k.kelas}: {k.n - k.salah} dari {k.n} foto benar, {k.salah} salah"
        gambar = "".join(f'<img class="nampan-{ukuran}" src="{src}" width="{kol * 11}" height="{bar * 15}" alt="{teks}">'
                         for ukuran, (src, kol, bar) in
                         [("lebar", nampan(k.n, k.salah, 6)), ("sempit", nampan(k.n, k.salah, 14))])
        isi.append(f'<div style="flex:{math.ceil(k.n / 6)} 1 0">{gambar}'
                   f'<p>{k.kelas} <span>{k.salah or "tidak ada yang"} salah</span></p></div>')
    bawaan = "<small>Model bawaan</small>" if model == uji.terbaik else ""
    if model == ENSEMBLE:
        bawaan = f"<small>{GABUNGAN}</small>" + bawaan
    return (f'<div class="nampan"><h3>{model}{bawaan}</h3><p class="salah"><b>{uji.salah(model)}</b> salah</p>'
            f'<div class="nampan-kelas">{"".join(isi)}</div></div>')


fakta = {"Tugas": "UAP Praktikum Pembelajaran Mesin, kelas A", "Data": "5.400 foto",
         "Kelas": "Fertil, infertil, mati"}
if uji.tabel is not None:
    fakta["Akurasi uji"] = f"{persen(uji.akurasi(uji.terbaik), 2)} dengan {uji.terbaik}"

with st.container(key="hero"):
    baris_fakta = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in fakta.items())
    st.html(f"""
    <section class="hero">
      <figure class="hero-telur">
        <img src="{data_uri('telur_hero.webp')}" width="999" height="981"
             alt="Telur ayam fertil disinari dari dalam gelap. Cangkangnya menyala jingga dan pembuluh darahnya terlihat bercabang.">
        <figcaption>Pembuluh darah<small>tanda telur fertil</small></figcaption>
      </figure>
      <div class="hero-isi">
        <h1>Klasifikasi fertilitas telur ayam
          <span>dari citra candling dengan MobileNetV2, ResNet50, dan Ensemble</span></h1>
        <p>Unggah foto telur yang disinari di ruang gelap. Model menebak kondisinya dan menandai bagian foto yang paling
          memengaruhi tebakan. Hasilnya alat bantu, bukan kepastian.</p>
        <div class="tombol-baris">
          <a class="tombol" href="periksa" data-halaman="periksa">Periksa foto telur</a>
          <a class="tautan" href="evaluasi" data-halaman="evaluasi">Lihat hasil uji model</a>
        </div>
      </div>
      <dl class="fakta">{baris_fakta}</dl>
    </section>
    <script>
      // Lewat skrip karena penyaring st.html membuang atribut fetchpriority.
      document.querySelector(".hero-telur img").fetchPriority = "high";
    </script>""", unsafe_allow_javascript=True)

with st.container(key="kondisi"):
    st.html(f"""
    <section class="marmer">
      <h2 class="judul">Fertil, infertil, atau mati?</h2>
      <div class="kondisi">
        <figure><img src="{data_uri('telur_fertil.webp')}" width="760" height="589" loading="lazy"
                     alt="Telur fertil berwarna merah dengan pembuluh darah bercabang di sisi kiri">
          <figcaption><strong>Fertil</strong><span>Telur dibuahi dan embrionya berkembang. Di foto ini pembuluh
            darahnya bercabang di sisi kiri.</span></figcaption></figure>
        <figure><img src="{data_uri('telur_infertil.webp')}" width="760" height="597" loading="lazy"
                     alt="Telur infertil yang menyala kuning jingga di seluruh bagian">
          <figcaption><strong>Infertil</strong><span>Telur tidak dibuahi. Cahaya menembus seluruh telur dan tidak ada
            pembuluh darah.</span></figcaption></figure>
        <figure><img src="{data_uri('telur_mati.webp')}" width="760" height="592" loading="lazy"
                     alt="Telur dengan embrio mati, sisi kirinya gelap dan sisi kanannya menyala kuning">
          <figcaption><strong>Mati</strong><span>Embrio sempat berkembang lalu mati. Di foto ini lebih dari separuh
            telur gelap dan tidak tembus cahaya.</span></figcaption></figure>
      </div>
    </section>""")

with st.container(key="ringkasan"):
    if uji.tabel is None or not uji.n_uji:
        st.html("""<section><h2 class="judul">Model belum diuji</h2>
          <p class="antar">Jalankan notebooks/UAP_Telur.ipynb lalu ekstrak outputs.zip ke folder outputs/. Jumlah tebakan
            yang benar akan tampil di sini.</p></section>""")
    else:
        urutan = uji.tabel.sort_values("Accuracy", ascending=False)["Model"]
        audit = uji.audit_ukuran()
        hati = (f"Baca angka ini hati-hati: ukuran fotonya saja sudah bisa menebak kelas dengan akurasi "
                f"{persen(audit[0])}, jadi sebagian akurasi bisa berasal dari cara foto diambil." if audit else "")
        st.html(f"""
        <section>
          <div class="ringkasan-kepala">
            <h2 class="skor">{uji.skor(uji.terbaik)}<small>foto uji ditebak benar oleh {uji.terbaik}</small></h2>
            <p class="antar">Satu telur kecil adalah satu foto uji yang belum pernah dilihat model. Telur yang padam salah
              ditebak. {hati}</p>
          </div>
          {"".join(baris_nampan(m) for m in urutan)}
          <p class="tautan-baris">
            <a class="tautan" href="model" data-halaman="model">Bandingkan ketiga model</a>
            <a class="tautan" href="evaluasi" data-halaman="evaluasi">Buka evaluasi lengkap</a>
          </p>
        </section>""")
