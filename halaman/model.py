import json

import pandas as pd
import streamlit as st

from src.config import ENSEMBLE, LABEL_ID, MODEL_NAMES
from tampilan import STATIS, angka, data_uri, hasil_uji, kepala_halaman, persen, persen_peluang, tabel_html

uji = hasil_uji()
alur = json.loads((STATIS / "alur" / "alur.json").read_text(encoding="utf-8"))
URUTAN = sorted(LABEL_ID.values())

CARA_KERJA = {
    "MobileNetV2": "Jaringan ringan yang memecah konvolusi menjadi dua langkah kecil, jadi bobotnya sedikit.",
    "ResNet50": "Jaringan 50 lapis dengan jalan pintas antarlapisan, jadi bobotnya jauh lebih banyak.",
}
COCOK = {
    "MobileNetV2": "Perangkat dengan memori terbatas",
    "ResNet50": "Pemeriksaan sehari-hari, model bawaan",
    ENSEMBLE: "Melihat apakah kedua model sepakat",
}


def peluang_html(model):
    nilai = alur["peluang"][model]
    tertinggi = max(nilai, key=nilai.get)
    baris = "".join(f'<div class="{"tebakan" if k == tertinggi else ""}"><dt>{k}</dt>'
                    f'<dd>{persen_peluang(nilai[k], 2, ringkas=True)}</dd></div>' for k in URUTAN)
    return f'<dl class="angka">{baris}</dl>'


kepala_halaman("Dua model, satu ensemble",
               "MobileNetV2 dan ResNet50 memeriksa foto yang sama secara terpisah. Ensemble merata-ratakan jawaban "
               "keduanya.", "telur_fertil.webp")

with st.container(key="alur"):
    lebar, tinggi = alur["ukuran"]
    simpul = "".join(f"""
        <article>
          <img src="{data_uri(f'alur/{m}.webp')}" width="224" height="224" alt="Peta Grad-CAM {m} pada foto yang sama">
          <div><h3>{m}</h3><p>{CARA_KERJA[m]}</p>{peluang_html(m)}</div>
        </article>""" for m in MODEL_NAMES)
    st.html(f"""
    <section>
      <h2 class="judul">Perjalanan satu foto</h2>
      <p class="antar">Foto dan semua angka di bawah berasal dari satu telur contoh dengan label asli Mati.</p>
      <div class="alur">
        <figure class="alur-asli">
          <img src="{data_uri('alur/asli.webp')}" width="{lebar}" height="{tinggi}" alt="Foto asli, telur di atas dudukan lampu">
          <figcaption><strong>Foto asli</strong>{lebar} × {tinggi} piksel. Dudukan lampu dan meja ikut terlihat.</figcaption>
        </figure>
        <figure class="alur-potong">
          <img src="{data_uri('alur/potong.webp')}" width="224" height="224" alt="Foto yang sama setelah dipotong pada telur">
          <figcaption><strong>Dipotong pada telur</strong>Area paling terang diambil, diberi bingkai hitam sampai persegi,
            lalu dijadikan 224 × 224 piksel.</figcaption>
        </figure>
        <div class="alur-model">{simpul}
        </div>
        <div class="alur-gabung">
          <h3>Ensemble</h3>
          <p>Peluang tiap kelas dirata-rata, lalu kelas dengan rata-rata tertinggi menjadi tebakan.</p>
          {peluang_html(ENSEMBLE)}
          <p class="alur-vonis">{alur["tebakan"]}</p>
        </div>
      </div>
      <p class="catatan">Merah pada peta Grad-CAM menandai bagian yang paling memengaruhi tebakan. Kedua model menebak Mati,
        tetapi melihat bagian telur yang berbeda.</p>
    </section>""")

with st.container(key="banding"):
    if uji.tabel is None:
        isi = """<p class="antar">Belum ada hasil evaluasi. Jalankan notebooks/UAP_Telur.ipynb lalu ekstrak outputs.zip ke
          folder outputs/.</p>"""
    else:
        t = uji.tabel
        banding = pd.DataFrame({"Model": t["Model"]})
        banding["Cocok untuk"] = t["Model"].map(COCOK)
        if uji.n_uji:
            banding["Salah pada foto uji"] = [f"{uji.salah(m)} dari {uji.n_uji}" for m in t["Model"]]
        for asal, nama, ubah in [("Parameter", "Parameter", lambda v: f"{angka(v / 1e6)} juta"),
                                 ("Ukuran bobot (MB)", "Ukuran bobot", lambda v: f"{angka(v)} MB"),
                                 ("Waktu CPU per foto (ms)", "Waktu CPU per foto", lambda v: f"{angka(v, 0)} ms")]:
            if asal in t:
                banding[nama] = t[asal].map(ubah)
        kalah = uji.akurasi(ENSEMBLE) < uji.akurasi(uji.terbaik) if ENSEMBLE in set(t["Model"]) else False
        putusan = (f"Pada data uji, Ensemble tidak lebih akurat daripada {uji.terbaik} dan paling lama dihitung. Gunanya di "
                   "aplikasi ini adalah pendapat kedua: saat kedua model berbeda jawaban, telurnya perlu dilihat lagi."
                   if kalah else "Ensemble menjalankan kedua model sekaligus, jadi waktunya paling lama.")
        isi = (f'<p class="antar">{putusan}</p>' + tabel_html(banding, lambda r: r["Model"] == uji.terbaik)
               + '<p class="catatan">Waktu diukur di CPU karena aplikasi ini berjalan tanpa GPU. Angka Ensemble adalah '
                 'jumlah kedua model.</p>')
    st.html(f'<section class="marmer"><h2 class="judul">Pilih model sesuai kebutuhan</h2>{isi}</section>')

with st.container(key="latihan"):
    st.html(f"""
    <section>
      <h2 class="judul">Cara model dilatih</h2>
      <div class="bagi">
        <div style="flex:3063 1 0;--porsi:71.6%"><span>Latih</span><b>3.063</b></div>
        <div style="flex:613 1 0;--porsi:14.3%"><span>Validasi</span><b>613</b></div>
        <div style="flex:599 1 0;--porsi:14%"><span>Uji</span><b>599</b></div>
      </div>
      <p class="antar">4.275 foto dibagi tiga. Sebanyak 324 foto punya kembaran, dan foto kembar selalu masuk bagian yang
        sama supaya soal ujian tidak bocor ke data latih. Data latih ditambah 1.125 foto hasil augmentasi: dicerminkan,
        diputar, diperbesar sedikit, dan diubah terang serta warnanya.</p>
      <div class="fase">
        <div>
          <h3 class="subjudul">Fase 1: kepala baru</h3>
          <p>Jaringan dari ImageNet dibekukan. Hanya lapisan tebakan tiga kelas yang dilatih, paling lama 8 epoch dengan
            learning rate 0,001.</p>
        </div>
        <div>
          <h3 class="subjudul">Fase 2: fine-tuning</h3>
          <p>30 lapisan terakhir jaringan ikut dilepas dan dilatih pelan, paling lama 8 epoch lagi dengan learning rate
            0,00001. Bobot dengan loss validasi terendah yang disimpan.</p>
        </div>
      </div>
    </section>""")
    berkas = uji.berkas_tuning
    if berkas.exists():
        tuning = pd.read_csv(berkas)
        dipakai = uji.info.get("konfigurasi", {})
        tuning["Val accuracy"] = tuning["Val accuracy"].map(lambda v: persen(v, 2))
        tuning["Dropout"] = tuning["Dropout"].map(angka)
        st.html('<h2 class="subjudul">Konfigurasi yang dicoba</h2>'
                + tabel_html(tuning.rename(columns={"Val accuracy": "Akurasi validasi"}),
                             lambda r: r["Crop telur"] == "ya" and r["Konfigurasi"] == dipakai.get(r["Model"]), padat=True)
                + '<p class="catatan">Baris tanpa crop adalah pembanding: MobileNetV2 dilatih pada foto utuh untuk melihat '
                  'apakah memotong telur membantu.</p>')
