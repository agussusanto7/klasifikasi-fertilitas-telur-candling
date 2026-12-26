import re
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from src.config import CLASSES, ENSEMBLE, LABEL_ID
from tampilan import (GABUNGAN, PATHS, PILIHAN, STATIS, angka, data_uri, foto_contoh, hasil_uji, kepala_halaman, persen,
                      persen_peluang)

BATAS_YAKIN = 0.7
URUTAN_KELAS = sorted(CLASSES, key=LABEL_ID.get)


@st.cache_resource(show_spinner=False)
def prediktor_bersama():
    """Satu EggPredictor untuk semua pengunjung; model di dalamnya dimuat sekali saat pertama dipakai."""
    # Diimpor di sini karena TensorFlow butuh beberapa detik, dan halaman harus tampil lebih dulu.
    from src.predictor import EggPredictor
    return EggPredictor(PATHS)


# cache_resource, bukan cache_data: setelah Streamlit memuat ulang src/, Prediction dari prediktor lama gagal di-pickle.
@st.cache_resource(max_entries=64, show_spinner=False)
def periksa_foto(data, pilihan):
    """(Prediction, foto jelas atau tidak), atau None bila berkas bukan gambar. Dipakai bersama, jangan diubah."""
    prediktor = prediktor_bersama()
    hasil = prediktor.predict(data, pilihan)
    return hasil and (hasil, foto_jelas(prediktor.cropper.decode(data)))


def foto_jelas(gambar):
    """False bila foto nyaris hitam atau polos. Ambang Otsu di EggCropper tetap menemukan "telur" di foto seperti itu."""
    # Dari 1.500 foto dataset, yang tergelap punya persentil 98 = 128 dan yang terpolos punya selisih 27.
    langkah = max(1, min(gambar.shape[:2]) // 200)
    bawah, atas = np.percentile(gambar[::langkah, ::langkah].max(axis=2), [5, 98])
    return bool(atas >= 60 and atas - bawah >= 15)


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


def keterangan_model(uji):
    """Teks kecil di bawah tiap pilihan model, dari hasil.csv."""
    teks = {"MobileNetV2": "Ringan dan cepat", "ResNet50": "Sekitar 10 kali lebih besar",
            ENSEMBLE: "Rata-rata peluang kedua model"}
    if uji.tabel is not None and {"Ukuran bobot (MB)", "Waktu CPU per foto (ms)"} <= set(uji.tabel.columns):
        for _, r in uji.tabel.iterrows():
            ukuran = f"{angka(r['Ukuran bobot (MB)'])} MB, {angka(r['Waktu CPU per foto (ms)'], 0)} ms per foto di CPU"
            awal = "Rata-rata keduanya. " if r["Model"] == ENSEMBLE else ""
            teks[r["Model"]] = awal + ukuran
    teks[uji.terbaik] = "Bawaan. " + teks[uji.terbaik]
    return [teks[p] for p in PILIHAN]


def perlu_dicek(hasil, jelas):
    """True bila kartu memuat peringatan."""
    return not (jelas and hasil.egg_found and hasil.confidence >= BATAS_YAKIN and hasil.agreed)


def pendapat_html(hasil):
    """Tabel peluang tiap model di balik Ensemble. Kosong untuk model tunggal."""
    if len(hasil.per_model) < 2:
        return ""

    def baris(nama, probs, kelas=""):
        nilai = dict(zip(CLASSES, probs))
        sel = "".join(f'<td data-kolom="{LABEL_ID[c]}"{" class=tebakan" if nilai[c] == probs.max() else ""}>'
                      f'{persen_peluang(nilai[c], ringkas=True)}</td>' for c in URUTAN_KELAS)
        return f'<tr{kelas}><th scope="row">{nama}</th>{sel}</tr>'

    kepala = "".join(f'<th scope="col">{LABEL_ID[c]}</th>' for c in URUTAN_KELAS)
    isi = "".join(baris(n, p) for n, p in hasil.per_model.items())
    putusan = "Kedua model sepakat" if hasil.agreed else "Kedua model berbeda pendapat"
    return (f'<table class="pendapat"><caption>{putusan}</caption>'
            f'<thead><tr><th scope="col">Model</th>{kepala}</tr></thead>'
            f'<tbody>{isi}{baris("Rata-rata", hasil.probs, " class=rata")}</tbody></table>')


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
    return (f'<div class="vonis"><p>{escape(nama)}</p><h3{ragu}>{hasil.label}</h3>'
            f'<dl class="peluang">{peluang}</dl>{cocok}</div>')


def rekap_html(baris):
    """Jumlah tebakan per kelas, untuk satu nampan telur sekaligus. Hanya tampil bila fotonya lebih dari satu."""
    if len(baris) < 2:
        return ""
    jumlah = [(LABEL_ID[c], sum(b["tebakan"] == LABEL_ID[c] for b in baris)) for c in URUTAN_KELAS]
    jumlah.append(("Perlu dicek ulang", sum(b["_dicek"] for b in baris)))
    return '<dl class="rekap">' + "".join(f"<div><dt>{k}</dt><dd>{n}</dd></div>" for k, n in jumlah) + "</dl>"


def kepala_hasil(teks, rekap=""):
    return (f'<div class="kepala-hasil" id="hasil"><h2 class="subjudul">Hasil</h2><p role="status">{teks}</p>'
            f'{rekap}</div>')


def kartu_hasil(nomor, nama, hasil, jelas, alpha, asli=None):
    from src.gradcam import GradCAM

    with st.container(key=f"hasil_{nomor}"):
        gabungan = len(hasil.per_model) > 1
        if gabungan:
            kiri, kanan = st.columns([1, 1.35], gap="medium")
            kiri.html(vonis_html(nama, hasil, jelas, asli))
            kanan.html(pendapat_html(hasil))
            gambar = st.columns(3, gap="small")
        else:
            kiri, *gambar = st.columns([1.05, 1, 1], gap="medium")
            kiri.html(vonis_html(nama, hasil, jelas, asli))
        potongan = "setelah dipotong" if hasil.egg_found else "utuh, tidak dipotong"
        gambar[0].image(hasil.image, caption=f"Foto {potongan}", width="stretch", alt=f"{nama}, foto {potongan}")
        for k, (model, cam) in zip(gambar[1:], hasil.cams.items()):
            k.image(GradCAM.overlay(hasil.image, cam, alpha / 100), caption=f"Grad-CAM {model}", width="stretch",
                    alt=f"Peta Grad-CAM {model} di atas foto {nama}")
        if not jelas:
            st.warning("Telur tidak terlihat: foto ini hampir hitam atau polos, jadi tebakannya tidak bisa dipakai. "
                       "Pakai foto telur yang disinari dari bawah di ruang gelap.", icon=":material/visibility_off:")
        elif not hasil.egg_found:
            st.warning("Telur tidak terdeteksi: tidak ada area terang yang cukup besar, jadi foto dianalisis utuh. "
                       "Hasilnya kemungkinan keliru. Pakai foto telur yang disinari dari bawah di ruang gelap.",
                       icon=":material/visibility_off:")
        if not hasil.agreed:
            suara = " dan ".join(f"{m} menebak {label}" for m, label in hasil.votes.items())
            st.warning(f"{suara}. Periksa telur ini dengan mata sebelum memutuskan.", icon=":material/call_split:")
        if hasil.confidence < BATAS_YAKIN:
            st.warning(f"Model kurang yakin (peluang tertinggi di bawah {persen(BATAS_YAKIN)}). "
                       "Cek ulang dengan foto yang lebih jelas.", icon=":material/help:")


uji = hasil_uji()
sampel = foto_contoh()
st.session_state.setdefault("contoh", [])

kepala_halaman("Periksa foto telur",
               "Pakai foto candling: telur disinari dari bawah, sekelilingnya gelap, satu telur per foto.")

with st.container(key="periksa", gap="medium"):
    if uji.hilang:
        st.error("Bobot model belum ada: " + ", ".join(uji.hilang) + ". Jalankan notebooks/UAP_Telur.ipynb di Colab, "
                 "lalu ekstrak outputs.zip ke folder outputs/ dan muat ulang halaman.", icon=":material/error:")
        st.stop()
    if uji.info.get("uji_cepat"):
        st.warning("Bobot ini dari mode uji cepat (40 foto per kelas, 1 epoch, tanpa ImageNet), jadi tebakan dan "
                   "angkanya belum bermakna. Ganti isi folder outputs/ dengan isi outputs.zip dari Colab.",
                   icon=":material/science:")
    kiri, kanan = st.columns([0.8, 1.2], gap="large")

    with kiri.container(key="panel_masukan", gap="medium"):
        with st.container(gap="small"):
            st.html('<h2 class="subjudul">Unggah foto sendiri</h2>')
            files = st.file_uploader("JPG atau PNG, maksimal 10 MB per foto, boleh lebih dari satu",
                                     type=["jpg", "jpeg", "png"], accept_multiple_files=True)
            foto_kamera = st.camera_input("Foto dari kamera") if st.toggle("Ambil foto dengan kamera") else None
        if sampel:
            with st.container(key="kelompok_contoh", gap="small"):
                st.html(f"<style>{foto_ubin(sampel)}</style>")
                st.html(f"<style>/* ubin terpilih */ {warna_ubin(st.session_state.contoh)}</style>")
                st.html("""<h2 class="subjudul">Atau pilih telur contoh</h2>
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
        masuk = [(f.name, f.getvalue(), None) for f in files or []]
        if foto_kamera is not None:
            masuk.append(("Foto kamera", foto_kamera.getvalue(), None))
        masuk += [(f"Contoh {nama_contoh(s)}", sampel[s].read_bytes(), s.rsplit("_", 1)[0].capitalize())
                  for s in st.session_state.contoh if s in sampel]
        if masuk:
            st.html(f'<a class="ke-hasil" href="#hasil">Lihat hasil {len(masuk)} foto di bawah</a>')

    with kanan:
        with st.container(gap="small"):
            st.html(f"""<h2 class="subjudul">Model yang memeriksa</h2>
              <p class="antar">{uji.terbaik} jadi bawaan berdasarkan akurasi validasi.</p>""")
            pilihan = st.radio("Model yang memeriksa", PILIHAN, label_visibility="collapsed",
                               index=PILIHAN.index(uji.terbaik), key="pilih_model", persist_state="session",
                               format_func=lambda m: f"{m} :small[{GABUNGAN}]" if m == ENSEMBLE else m,
                               captions=keterangan_model(uji), width="stretch")
        if not masuk:
            st.html(f"""<div class="kosong" id="hasil">
              <img src="{data_uri('telur_infertil.webp')}" width="760" height="597" alt="">
              <h2 class="subjudul">Belum ada foto yang diperiksa</h2>
              <p>Unggah foto candling atau pilih telur contoh. Tebakan, peluang tiap kelas, dan bagian foto yang paling
                berpengaruh muncul di sini.</p></div>""")
        else:
            judul = st.empty()
            judul.html(kepala_hasil(f"Sedang memeriksa {len(masuk)} foto dengan {pilihan}..."))
            geser, unduh = st.columns([1.6, 1], gap="medium", vertical_alignment="center")
            with geser:
                alpha = st.slider("Kepekatan warna Grad-CAM", 0, 100, 40, step=5, format="%d%%", key="kepekatan",
                                  persist_state="session")
                # Urutan warna COLORMAP_JET yang dipakai GradCAM.overlay().
                st.html("""<div class="legenda"><div></div>
                  <p><span>Sedikit berpengaruh</span><span>Paling berpengaruh</span></p></div>""")
            with st.spinner(f"Memuat model {pilihan}..."):
                prediktor = prediktor_bersama()
                for nama_model in prediktor.members(pilihan):
                    prediktor.load(nama_model)
            baris = []
            for nomor, (nama, data, asli) in enumerate(masuk):
                with st.spinner(f"Memeriksa {nama}..."):
                    temuan = periksa_foto(data, pilihan)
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
