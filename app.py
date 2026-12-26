import base64
import json
import re
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import CLASSES, LABEL_ID, MODEL_NAMES, Paths

PATHS = Paths()
STATIS = PATHS.root / "static"



def data_uri(nama):
    """Isi gambar di static/ sebagai data URI, supaya tetap tampil tanpa setelan enableStaticServing di server."""
    isi = base64.b64encode((STATIS / nama).read_bytes()).decode()
    return f"data:image/webp;base64,{isi}"


st.set_page_config(page_title="Cek Telur Tetas", page_icon=str(STATIS / "telur_infertil.webp"), layout="wide")
st.html(STATIS / "gaya.css")
st.html(f"<style>.stApp {{ --marmer: url({data_uri('marmer.webp')}); }}</style>")

PILIHAN = list(MODEL_NAMES)
BATAS_YAKIN = 0.7
REPO = "https://github.com/agussusanto7/klasifikasi-fertilitas-telur-candling"
KAGGLE = "https://www.kaggle.com/datasets/hlnkmb/chicken-egg-analysis-dataset"
FIGMA = "https://www.figma.com/community/file/1277399551333222701/chicken-meat-website"


def persen(x, desimal=0):
    return f"{x * 100:.{desimal}f}%".replace(".", ",")


def persen_peluang(p):
    """Peluang softmax tidak pernah tepat 0 atau 1, jadi nilai ekstrem ditulis sebagai batas."""
    if p >= 0.9995:
        return "di atas 99,9%"
    return "di bawah 0,1%" if p < 0.0005 else persen(p, 1)


def angka(x, desimal=1):
    return f"{x:,.{desimal}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


@st.cache_resource(show_spinner=False)
def muat_prediktor():
    """Satu EggPredictor untuk semua pengunjung; model di dalamnya dimuat sekali saat pertama dipakai."""
    # Diimpor di sini karena TensorFlow butuh beberapa detik, dan halaman harus tampil lebih dulu.
    from src.predictor import EggPredictor
    return EggPredictor(PATHS)


# cache_resource, bukan cache_data: setelah Streamlit memuat ulang src/, Prediction dari prediktor lama gagal di-pickle.
@st.cache_resource(max_entries=64, show_spinner=False)
def analisis(data, pilihan):
    """(Prediction, foto jelas atau tidak), atau None bila berkas bukan gambar. Dipakai bersama, jangan diubah."""
    prediktor = muat_prediktor()
    hasil = prediktor.predict(data, pilihan)
    return hasil and (hasil, foto_jelas(prediktor.cropper.decode(data)))


def foto_jelas(gambar):
    """False bila foto nyaris hitam atau polos. Ambang Otsu di EggCropper tetap menemukan "telur" di foto seperti itu."""
    # Dari 1.500 foto dataset, yang tergelap punya persentil 98 = 128 dan yang terpolos punya selisih 27.
    langkah = max(1, min(gambar.shape[:2]) // 200)
    bawah, atas = np.percentile(gambar[::langkah, ::langkah].max(axis=2), [5, 98])
    return bool(atas >= 60 and atas - bawah >= 15)


@st.cache_data(show_spinner=False)
def jumlah_foto_uji(teks_laporan):
    """Banyaknya foto uji, dibaca dari baris accuracy di laporan_klasifikasi.txt."""
    cocok = re.search(r"accuracy\s+[\d.]+\s+(\d+)", teks_laporan)
    return int(cocok.group(1)) if cocok else None


def nama_contoh(stem):
    """'fertil_1' menjadi 'Fertil 1'."""
    return stem.replace("_", " ").capitalize()


def ubah_contoh(stem):
    terpilih = st.session_state.contoh
    st.session_state.contoh = [s for s in terpilih if s != stem] if stem in terpilih else [stem, *terpilih]


def isi_contoh(daftar):
    st.session_state.contoh = list(daftar)


def kelas_ubin(stem):
    """Kelas CSS yang dibuat Streamlit dari key: karakter selain huruf, angka, _ dan - menjadi -."""
    return ".st-key-contoh_" + re.sub(r"[^a-zA-Z0-9_-]", "-", stem)


def foto_ubin(daftar):
    ada = [s for s in daftar if (STATIS / "contoh" / f"{s}.webp").exists()]
    return "".join(f"{kelas_ubin(s)} {{ --ubin-foto: url({data_uri(f'contoh/{s}.webp')}); }}" for s in ada)


def warna_ubin(terpilih):
    # type="primary" tidak dipakai: saat tipenya berganti, Streamlit membuat ulang tombol dan fokus keyboard hilang.
    return "".join(f"{kelas_ubin(s)} {{ --ubin-tepi: var(--lime); --ubin-latar: var(--lime); --ubin-teks: var(--tinta); }}"
                   for s in terpilih)


def tabel_html(df, disorot=None):
    """Tabel statis. Di layar sempit tiap baris menjadi blok berlabel lewat atribut data-kolom."""
    kepala = "".join(f'<th scope="col">{escape(k)}</th>' for k in df.columns)
    baris = []
    for _, r in df.iterrows():
        sel = "".join(f'<td data-kolom="{escape(k)}">{escape(str(r[k]))}</td>' for k in df.columns[1:])
        kelas = ' class="pilihan"' if disorot is not None and disorot(r) else ""
        catatan = "<small>dipakai aplikasi</small>" if kelas else ""
        baris.append(f'<tr{kelas}><th scope="row">{escape(str(r.iloc[0]))}{catatan}</th>{sel}</tr>')
    return f'<table class="tabel"><thead><tr>{kepala}</tr></thead><tbody>{"".join(baris)}</tbody></table>'


def tabel_hasil(df, n_uji):
    """Format hasil.csv untuk dibaca: persen dan angka dengan koma desimal."""
    out = pd.DataFrame({"Model": df["Model"]})
    if n_uji:
        out["Foto uji benar"] = df["Accuracy"].map(lambda v: f"{round(v * n_uji)} dari {n_uji}")
    kolom = {"Accuracy": "Akurasi", "F1 (macro)": "F1 makro", "Precision (macro)": "Presisi makro",
             "Recall (macro)": "Recall makro", "Val accuracy": "Akurasi validasi"}
    for asal, nama in kolom.items():
        if asal in df:
            out[nama] = df[asal].map(lambda v: persen(v, 1))
    if "Parameter" in df:
        out["Parameter"] = df["Parameter"].map(lambda v: f"{angka(v / 1e6)} juta")
    if "Ukuran bobot (MB)" in df:
        out["Ukuran bobot"] = df["Ukuran bobot (MB)"].map(lambda v: f"{angka(v)} MB")
    if "Waktu CPU per foto (ms)" in df:
        out["Waktu CPU per foto"] = df["Waktu CPU per foto (ms)"].map(lambda v: f"{angka(v, 0)} ms")
    return out


def vonis_html(nama, hasil, jelas, asli):
    urut = sorted(zip(CLASSES, hasil.probs), key=lambda pasangan: LABEL_ID[pasangan[0]])
    peluang = "".join(
        f'<div class="{"tebakan" if p == hasil.probs.max() else ""}"><dt>{LABEL_ID[c]}</dt><dd>{persen_peluang(p)}</dd>'
        f'<span><i style="width:{p * 100:.2f}%"></i></span></div>' for c, p in urut)
    ragu = ' class="ragu"' if perlu_dicek(hasil, jelas) else ""
    cocok = ""
    if asli:
        benar = asli == hasil.label
        cocok = (f'<p class="asli{"" if benar else " salah"}">Label asli {asli}. '
                 f'<strong>{"Tebakan benar" if benar else "Tebakan salah"}</strong></p>')
    return (f'<div class="vonis"><p>{escape(nama)}</p><h4{ragu}>{hasil.label}</h4>'
            f'<dl class="peluang">{peluang}</dl>{cocok}</div>')


def perlu_dicek(hasil, jelas):
    """True bila kartu memuat peringatan: foto gelap/polos, telur tidak terdeteksi, atau keyakinan rendah."""
    return not (jelas and hasil.egg_found and hasil.confidence >= BATAS_YAKIN)


def rekap_html(baris):
    """Jumlah tebakan per kelas, untuk satu nampan telur sekaligus. Hanya tampil bila fotonya lebih dari satu."""
    if len(baris) < 2:
        return ""
    jumlah = [(LABEL_ID[c], sum(b["tebakan"] == LABEL_ID[c] for b in baris))
              for c in sorted(CLASSES, key=LABEL_ID.get)]
    jumlah.append(("Perlu dicek ulang", sum(b["_dicek"] for b in baris)))
    return '<dl class="rekap">' + "".join(f"<div><dt>{k}</dt><dd>{n}</dd></div>" for k, n in jumlah) + "</dl>"


def kepala_hasil(teks, rekap=""):
    return (f'<div class="kepala-hasil" id="hasil"><h3 class="judul">Hasil</h3><p role="status">{teks}</p>'
            f'{rekap}</div>')


def kartu_hasil(nomor, nama, hasil, jelas, alpha, asli=None):
    from src.gradcam import GradCAM

    with st.container(key=f"hasil_{nomor}"):
        kolom = st.columns([1.1] + [1] * (len(hasil.cams) + 1), gap="medium")
        with kolom[0]:
            st.html(vonis_html(nama, hasil, jelas, asli))
        potongan = "setelah dipotong" if hasil.egg_found else "utuh, tidak dipotong"
        kolom[1].image(hasil.image, caption=f"Foto {potongan}", width="stretch", alt=f"{nama}, foto {potongan}")
        for k, (model, cam) in zip(kolom[2:], hasil.cams.items()):
            k.image(GradCAM.overlay(hasil.image, cam, alpha / 100), caption=f"Grad-CAM {model}", width="stretch",
                    alt=f"Peta Grad-CAM {model} di atas foto {nama}")
        if not jelas:
            st.warning("Telur tidak terlihat: foto ini hampir hitam atau polos, jadi tebakannya tidak bisa dipakai. "
                       "Pakai foto telur yang disinari dari bawah di ruang gelap.", icon=":material/visibility_off:")
        elif not hasil.egg_found:
            st.warning("Telur tidak terdeteksi: tidak ada area terang yang cukup besar, jadi foto dianalisis utuh. "
                       "Hasilnya kemungkinan keliru. Pakai foto telur yang disinari dari bawah di ruang gelap.",
                       icon=":material/visibility_off:")
        if hasil.confidence < BATAS_YAKIN:
            st.warning(f"Model kurang yakin (peluang tertinggi di bawah {persen(BATAS_YAKIN)}). "
                       "Cek ulang dengan foto yang lebih jelas.", icon=":material/help:")


def grafik(wadah, berkas, alt, caption=None):
    """Gambar dari outputs/figures. Rasionya ditulis ke CSS supaya halaman tidak meloncat saat gambar selesai dimuat."""
    with Image.open(berkas) as gambar:
        lebar, tinggi = gambar.size
    with wadah.container(key=f"grafik_{berkas.stem}"):
        st.html(f"<style>.st-key-grafik_{berkas.stem} img {{ aspect-ratio: {lebar} / {tinggi}; }}</style>")
        st.image(str(berkas), caption=caption, width="stretch", alt=alt)


hilang = [p.relative_to(PATHS.root).as_posix()
          for p in [PATHS.weights(n) for n in MODEL_NAMES] + [PATHS.best_model_info] if not p.exists()]
info = {} if hilang else json.loads(PATHS.best_model_info.read_text(encoding="utf-8"))
terbaik = info["terbaik"] if info.get("terbaik") in PILIHAN else MODEL_NAMES[0]
berkas_hasil = PATHS.metrics / "hasil.csv"
hasil_csv = pd.read_csv(berkas_hasil) if berkas_hasil.exists() else None
if hasil_csv is not None:
    # hasil.csv dari run lama masih memuat baris Ensemble, yang tidak lagi dipakai aplikasi.
    hasil_csv = hasil_csv[hasil_csv["Model"].isin(PILIHAN)].reset_index(drop=True)
berkas_laporan = PATHS.metrics / "laporan_klasifikasi.txt"
laporan = berkas_laporan.read_text(encoding="utf-8") if berkas_laporan.exists() else ""
n_uji = jumlah_foto_uji(laporan)
sampel = {p.stem: p for p in sorted(PATHS.samples.glob("*.jpg"))}
st.session_state.setdefault("contoh", [])

keterangan = {"MobileNetV2": "Ringan dan cepat", "ResNet50": "Sekitar 10 kali lebih besar"}
if hasil_csv is not None and {"Ukuran bobot (MB)", "Waktu CPU per foto (ms)"} <= set(hasil_csv.columns):
    for _, r in hasil_csv.iterrows():
        if r["Model"] in keterangan:
            keterangan[r["Model"]] = (f"{angka(r['Ukuran bobot (MB)'])} MB, "
                                      f"{angka(r['Waktu CPU per foto (ms)'], 0)} ms per foto di CPU")
keterangan[terbaik] = "Bawaan. " + keterangan[terbaik]

halaman = st.container(key="halaman", gap=None)

with halaman.container(key="bilah"):
    st.html(f"""
    <header class="bilah">
      <a class="logo" href="#atas">Cek Telur Tetas</a>
      <nav aria-label="Bagian halaman">
        <a href="#periksa"><span>Periksa</span></a>
        <a href="#tentang"><span>Tentang</span></a>
        <a href="#performa"><span>Performa</span></a>
      </nav>
      <a class="kode" href="{REPO}" target="_blank" rel="noopener">Kode di GitHub</a>
    </header>
    <script>{(STATIS / "bilah.js").read_text(encoding="utf-8")}</script>""", unsafe_allow_javascript=True)

with halaman.container(key="hero"):
    kartu = f"""
      <a class="kartu-contoh" href="#contoh">
        <img src="{data_uri('telur_infertil.webp')}" width="760" height="597" alt="">
        <span><span class="tebal">Belum punya foto?</span><span>Ada {len(sampel)} telur contoh di bawah.</span></span>
      </a>""" if sampel and not hilang else ""
    st.html(f"""
    <section class="hero" id="atas">
      <img class="hero-telur" src="{data_uri('telur_hero.webp')}" width="999" height="981"
           alt="Telur ayam fertil disinari dari dalam gelap. Cangkangnya menyala jingga dan pembuluh darahnya terlihat bercabang.">
      <div class="hero-isi">
        <h1>Fertil, infertil, atau mati?</h1>
        <p>Sinari telur dengan senter di ruang gelap, foto, lalu unggah. Model menebak kondisinya dan menandai
           bagian foto yang paling memengaruhi tebakan. Hasilnya alat bantu, bukan kepastian.</p>
        <a class="tombol" href="#periksa">Periksa foto telur</a>{kartu}
      </div>
    </section>
    <script>
      document.documentElement.lang = "id";
      // Lewat skrip karena penyaring st.html membuang atribut fetchpriority.
      document.querySelector(".hero-telur").fetchPriority = "high";
    </script>""", unsafe_allow_javascript=True)

masuk = []
with halaman.container(key="periksa", gap="medium"):
    st.html("""<h2 class="judul" id="periksa">Periksa foto telur</h2>
      <p class="antar">Pakai foto candling: telur disinari dari bawah, sekelilingnya gelap, satu telur per foto.</p>""")
    if hilang:
        st.error("Bobot model belum ada: " + ", ".join(hilang) + ". Jalankan notebooks/UAP_Telur.ipynb di Colab, "
                 "lalu ekstrak outputs.zip ke folder outputs/ dan muat ulang halaman.", icon=":material/error:")
    else:
        if info.get("uji_cepat"):
            st.warning("Bobot ini dari mode uji cepat (40 foto per kelas, 1 epoch, tanpa ImageNet), jadi tebakan dan "
                       "angkanya belum bermakna. Ganti isi folder outputs/ dengan isi outputs.zip dari Colab.",
                       icon=":material/science:")
        kiri, kanan = st.columns(2, gap="medium")
        with kiri.container(key="panel_unggah", height="stretch"):
            st.html('<h3 class="subjudul">Unggah foto sendiri</h3>')
            files = st.file_uploader("JPG atau PNG, maksimal 10 MB per foto, boleh lebih dari satu",
                                     type=["jpg", "jpeg", "png"], accept_multiple_files=True)
            foto_kamera = st.camera_input("Foto dari kamera") if st.toggle("Ambil foto dengan kamera") else None
        masuk = [(f.name, f.getvalue(), None) for f in files or []]
        if foto_kamera is not None:
            masuk.append(("Foto kamera", foto_kamera.getvalue(), None))
        masuk += [(f"Contoh {nama_contoh(s)}", sampel[s].read_bytes(), s.rsplit("_", 1)[0].capitalize())
                  for s in st.session_state.contoh if s in sampel]
        with kanan.container(key="panel_contoh", height="stretch"):
            if sampel:
                st.html(f"<style>{foto_ubin(sampel)}</style>")
                st.html(f"<style>/* ubin terpilih */ {warna_ubin(st.session_state.contoh)}</style>")
                st.html("""<h3 class="subjudul" id="contoh">Atau pilih telur contoh</h3>
                  <p class="antar">Diambil dari data uji, jadi model belum pernah melihatnya.</p>""")
                with st.grid(3, min_column_width=88, gap="small"):
                    for s in sampel:
                        aktif = s in st.session_state.contoh
                        st.button(nama_contoh(s), key=f"contoh_{s}", icon=":material/check:" if aktif else None,
                                  width="stretch", on_click=ubah_contoh, args=(s,))
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.button(f"Pilih semua {len(sampel)}", on_click=isi_contoh, args=(sampel,),
                              disabled=len(st.session_state.contoh) == len(sampel))
                    st.button("Kosongkan pilihan", on_click=isi_contoh, args=((),),
                              disabled=not st.session_state.contoh)
                    if masuk:
                        st.html(f'<a class="ke-hasil" href="#hasil">Lihat hasil {len(masuk)} foto di bawah</a>',
                                width="content")
        with st.container(key="panel_model"):
            st.html(f"""<h3 class="subjudul">Model yang memeriksa</h3>
              <p class="antar">{terbaik} jadi bawaan berdasarkan akurasi validasi.</p>""")
            pilihan = st.radio("Model yang memeriksa", PILIHAN, label_visibility="collapsed", index=PILIHAN.index(terbaik), key="pilih_model",
                               captions=[keterangan[p] for p in PILIHAN], width="stretch")
        wadah_hasil = st.container(gap="medium")

with halaman.container(key="tentang"):
    st.html(f"""
    <section class="marmer">
      <h2 class="judul" id="tentang">Tiga kondisi yang dibedakan</h2>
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
      <div class="rincian">
        <div>
          <h3 class="subjudul">Kapan hasilnya tidak bisa dipegang</h3>
          <ul>
            <li>Semua foto latih berasal dari satu dataset. Foto dari kamera, lampu, atau tata letak lain bisa
              menurunkan akurasi.</li>
            <li>Model hanya mengenal tiga kelas dan tidak punya jawaban "bukan telur". Foto apa pun tetap diberi salah
              satu kelas. Peringatan keyakinan rendah dan deteksi telur membantu, tetapi tidak menjamin.</li>
            <li>Peta Grad-CAM kasar karena berasal dari grid 7×7 yang diperbesar. Peta menunjukkan di mana model
              melihat, bukan alasan biologisnya.</li>
            <li>Foto tidak ditulis ke disk. Hasil 64 foto terakhir disimpan sementara di memori server agar tidak
              dihitung ulang, lalu hilang saat aplikasi dimulai ulang.</li>
          </ul>
        </div>
        <div>
          <h3 class="subjudul">Cara kerja</h3>
          <p>Bagian telur yang paling terang dipotong lalu dijadikan persegi 224×224 piksel, supaya jarak foto seragam.
            Potongan itu diperiksa MobileNetV2 yang ringan atau ResNet50 yang jauh lebih besar, keduanya dilatih dari
            bobot ImageNet. Pengguna memilih salah satunya.</p>
          <h3 class="subjudul">Data</h3>
          <p><a href="{KAGGLE}" target="_blank" rel="noopener">Chicken Egg Analysis Dataset</a> di Kaggle, pengunggah
            hlnkmb: 4.275 foto, 1.425 per kelas. Lisensinya tertulis "Unknown", jadi yang disertakan di sini hanya
            {len(sampel)} foto contoh dan 4 potongan telur untuk ilustrasi halaman ini.</p>
        </div>
      </div>
    </section>""")

with halaman.container(key="performa", gap="large"):
    if hasil_csv is None:
        st.html('<h2 class="judul" id="performa">Seberapa sering model benar</h2>')
        st.write("Belum ada hasil evaluasi. Jalankan notebooks/UAP_Telur.ipynb lalu ekstrak outputs.zip ke folder "
                 "outputs/. Isi outputs/metrics/hasil.csv akan tampil di sini.")
    else:
        gambar_cm = {k: PATHS.figures / f"cm_{k}.png" for k in PILIHAN}
        akurasi = float(hasil_csv.loc[hasil_csv["Model"] == terbaik, "Accuracy"].iloc[0])
        skor = f"{round(akurasi * n_uji)} dari {n_uji}" if n_uji else persen(akurasi, 1)
        kiri, kanan = st.columns([1.25, 1], gap="large")
        with kiri:
            st.html(f"""<h2 class="judul" id="performa">Seberapa sering model benar</h2>
              <p class="skor">{skor}<small>foto uji ditebak benar oleh {terbaik}, model bawaan aplikasi ini.</small></p>
              <p class="antar">Foto uji tidak dipakai saat latihan. {terbaik} dipilih dari akurasi validasi, bukan dari
                data uji.</p>""")
            audit = re.search(r"akurasi uji ([\d.]+) \(acak ([\d.]+)\)", laporan)
            if audit:
                ukuran, acak = (persen(float(v)) for v in audit.groups())
                st.html(f"""<p class="antar">Angka setinggi ini perlu dibaca hati-hati. Ukuran foto asli saja, tanpa
                  melihat isi telur, sudah bisa menebak kelas dengan akurasi {ukuran} (tebakan acak {acak}). Sebagian
                  akurasi bisa berasal dari cara foto diambil.</p>""")
        if gambar_cm[terbaik].exists():
            grafik(kanan.container(key="panel_cm"), gambar_cm[terbaik], f"Confusion matrix {terbaik}: {skor} foto uji benar",
                   "Baris adalah label asli, kolom adalah tebakan. Angka di luar diagonal adalah foto yang salah ditebak.")

        st.html('<h3 class="subjudul">Perbandingan kedua model</h3>'
                + tabel_html(tabel_hasil(hasil_csv, n_uji), lambda r: r["Model"] == terbaik)
                + '<p class="catatan">Keduanya diuji pada foto yang sama. Waktu diukur di CPU karena aplikasi ini '
                  'berjalan tanpa GPU.</p>')

        if (PATHS.figures / "kurva.png").exists():
            gambar, teks = st.container(key="kurva").columns([1.9, 1], gap="large")
            grafik(gambar, PATHS.figures / "kurva.png",
                   "Akurasi dan loss latih dan validasi berimpit sampai epoch terakhir pada kedua model")
            with teks:
                st.html("""<h3 class="subjudul">Apakah model menghafal data latih?</h3>
                  <p class="antar">Celah lebar antara kurva latih dan validasi berarti model menghafal. Biru
                    adalah data latih, jingga data validasi. Garis putus-putus menandai awal fine-tuning.</p>""")

        lainnya = [(k, p) for k, p in gambar_cm.items() if k != terbaik and p.exists()]
        if lainnya:
            # Rasio dan kartu sama dengan confusion matrix model bawaan di atas, supaya keduanya sebanding ukurannya.
            teks, *kolom = st.columns([1.25] + [1] * len(lainnya), gap="large", vertical_alignment="center")
            kolom = [k.container(key=f"panel_cm_{nama}") for k, (nama, _) in zip(kolom, lainnya)]
            with teks:
                st.html(f"""<h3 class="subjudul">Kelas mana yang tertukar pada {" dan ".join(k for k, _ in lainnya)}?</h3>
                  <p class="antar">Cara membacanya sama: makin banyak angka di luar diagonal, makin sering tertukar.</p>""")
            for k, (nama, p) in zip(kolom, lainnya):
                grafik(k, p, f"Confusion matrix {nama}")

        if (PATHS.metrics / "tuning.csv").exists():
            tuning = pd.read_csv(PATHS.metrics / "tuning.csv")
            dipakai = info.get("konfigurasi", {})
            tuning["Val accuracy"] = tuning["Val accuracy"].map(lambda v: persen(v, 1))
            tuning["Dropout"] = tuning["Dropout"].map(angka)
            st.html('<h3 class="subjudul">Konfigurasi yang dicoba</h3>'
                    + tabel_html(tuning.rename(columns={"Val accuracy": "Akurasi validasi"}),
                                 lambda r: r["Crop telur"] == "ya" and r["Konfigurasi"] == dipakai.get(r["Model"]))
                    + '<p class="catatan">Baris tanpa crop adalah pembanding: MobileNetV2 dilatih pada foto utuh untuk '
                      'melihat apakah memotong telur membantu.</p>')

        lain = [(p, c) for p, c in [
            (PATHS.figures / "gradcam.png", "Grad-CAM pada data uji, benar dan salah, untuk tiap model"),
            (PATHS.figures / "salah_tebak.png", "Foto uji yang salah ditebak model bawaan"),
            (PATHS.figures / "ablasi_crop.png", "Grad-CAM MobileNetV2 dengan dan tanpa crop telur")] if p.exists()]
        with st.container(gap="small"):
            if lain:
                lipatan = st.expander("Grad-CAM, foto yang salah ditebak, dan pembanding tanpa crop")
                for p, c in lain:
                    grafik(lipatan, p, c, c)
            if laporan:
                with st.expander("Laporan per kelas dan audit ukuran foto"):
                    st.code(laporan, language=None)

with halaman.container(key="kaki"):
    st.html(f"""
    <footer class="marmer kaki">
      <span class="logo">Cek Telur Tetas</span>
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

# Dijalankan paling akhir supaya seluruh halaman sudah tampil saat model masih menghitung.
if not hilang:
    with wadah_hasil:
        if not masuk:
            st.html("""<div class="kosong" id="hasil"><h3 class="subjudul">Belum ada foto yang diperiksa</h3>
              <p>Unggah foto candling atau pilih salah satu telur contoh. Hasilnya muncul di sini.</p></div>""")
        else:
            kepala, geser, unduh = st.columns([1.6, 1.3, 1], gap="medium", vertical_alignment="bottom")
            judul = kepala.empty()
            judul.html(kepala_hasil(f"Sedang memeriksa {len(masuk)} foto dengan {pilihan}..."))
            with geser:
                alpha = st.slider("Kepekatan warna Grad-CAM", 0, 100, 40, step=5, format="%d%%")
                # Urutan warna COLORMAP_JET yang dipakai GradCAM.overlay().
                st.html("""<div class="legenda"><div></div>
                  <p><span>Sedikit berpengaruh</span><span>Paling berpengaruh</span></p></div>""")
            with st.spinner(f"Memuat model {pilihan}..."):
                prediktor = muat_prediktor()
                prediktor.load(pilihan)
            baris = []
            for nomor, (nama, data, asli) in enumerate(masuk):
                with st.spinner(f"Memeriksa {nama}..."):
                    temuan = analisis(data, pilihan)
                if temuan is None:
                    st.error(f"{nama} tidak bisa dibaca sebagai gambar. Pastikan berkasnya JPG atau PNG yang tidak rusak.",
                             icon=":material/broken_image:")
                    continue
                hasil, jelas = temuan
                kartu_hasil(nomor, nama, hasil, jelas, alpha, asli)
                baris.append({"berkas": nama, "model": pilihan, "tebakan": hasil.label,
                              **{f"peluang_{LABEL_ID[c].lower()}": round(float(p), 4)
                                 for c, p in zip(CLASSES, hasil.probs)},
                              "telur_terdeteksi": hasil.egg_found and jelas,
                              "_dicek": perlu_dicek(hasil, jelas), "_asli": asli})
            teks = f"{len(baris)} dari {len(masuk)} foto diperiksa dengan {pilihan}."
            berlabel = [b for b in baris if b["_asli"]]
            if berlabel:
                benar = sum(b["_asli"] == b["tebakan"] for b in berlabel)
                teks += f" Tebakan sesuai label asli pada {benar} dari {len(berlabel)} telur contoh."
            judul.html(kepala_hasil(teks, rekap_html(baris)))
            if baris:
                tabel = pd.DataFrame(baris).drop(columns=["_dicek", "_asli"])
                unduh.download_button("Unduh hasil (CSV)", tabel.to_csv(index=False).encode("utf-8"),
                                      file_name="hasil_cek_telur.csv", mime="text/csv", icon=":material/download:",
                                      key="unduh_csv", width="stretch")
