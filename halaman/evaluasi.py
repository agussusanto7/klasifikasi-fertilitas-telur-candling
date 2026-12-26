import pandas as pd
import streamlit as st

from src.config import ENSEMBLE
from tampilan import GABUNGAN, PATHS, PILIHAN, grafik, hasil_uji, kepala_halaman, persen, tabel_html

uji = hasil_uji()

# Kunci: (model, jumlah salah). Setelah dilatih ulang angkanya berubah dan kalimatnya tidak lagi ditampilkan.
RINCIAN_SALAH = {
    ("MobileNetV2", 6): "Empat dari enam kesalahan adalah Mati dan Fertil yang tertukar.",
    ("ResNet50", 2): "Satu telur Mati ditebak Fertil dengan keyakinan 77%, dan satu telur Infertil ditebak Mati dengan "
                     "keyakinan 100%. Keduanya lolos dari peringatan aplikasi, yang baru muncul di bawah 70%.",
    (ENSEMBLE, 3): "Dua telur Mati ditebak Fertil dan satu telur Infertil ditebak Mati. Kesalahan Mati ke Fertil sama "
                   "banyaknya dengan MobileNetV2, jadi menggabungkan model tidak menambah akurasi di sini.",
}

BUKTI = {
    "Grad-CAM": ("gradcam.png", "Bagian mana yang dilihat model?",
                 "Pada tebakan benar, area merah umumnya berada di badan telur. Pada beberapa tebakan salah, area merah "
                 "pindah ke tepi foto, latar hitam, atau pantulan lampu.",
                 "Grad-CAM foto uji untuk MobileNetV2 dan ResNet50, enam tebakan benar lalu tebakan salah"),
    "Foto yang salah": ("salah_tebak.png", "Foto seperti apa yang gagal ditebak?",
                        "Telur Mati di kiri ditebak Fertil: difoto sangat dekat sampai memenuhi bingkai, cara foto yang di "
                        "dataset ini umum untuk telur Fertil. Telur Infertil di kanan ditebak Mati: disinari cahaya biru dan "
                        "punya pantulan terang di tepi bawah.",
                        "Foto uji yang salah ditebak model bawaan beserta label asli dan tebakannya"),
    "Tanpa crop": ("ablasi_crop.png", "Apakah memotong telur membantu?",
                   "Tidak pada dataset ini: tanpa crop akurasi uji MobileNetV2 99,5%, dengan crop 99,0%. Crop tetap dipakai "
                   "supaya foto unggahan dengan jarak berbeda-beda diproses dengan cara yang sama.",
                   "Grad-CAM MobileNetV2 pada tiga foto, baris atas dengan crop dan baris bawah tanpa crop"),
    "Hasil crop": ("contoh_setelah_crop.png", "Apa yang diterima model?",
                   "Foto asli diambil dari jarak yang berbeda-beda. Setelah dipotong, telur mengisi bingkai dengan ukuran "
                   "yang mirip di semua kelas.",
                   "Sembilan foto dari tiga kelas, masing-masing sebelum dan sesudah dipotong pada telur"),
}

kepala_halaman("Seberapa sering model benar",
               "Angka di halaman ini disalin dari notebook. Foto uji disisihkan sejak awal dan tidak dipakai saat latihan.",
               "telur_mati.webp")

if uji.tabel is None:
    with st.container(key="metrik"):
        st.html("""<h2 class="judul">Belum ada hasil evaluasi</h2>
          <p class="antar">Jalankan notebooks/UAP_Telur.ipynb lalu ekstrak outputs.zip ke folder outputs/. Isi
            outputs/metrics/hasil.csv akan tampil di sini.</p>""")
    st.stop()

with st.container(key="metrik"):
    metrik = pd.DataFrame({"Model": uji.tabel["Model"]})
    if uji.n_uji:
        metrik["Foto uji benar"] = [uji.skor(m) for m in uji.tabel["Model"]]
    for asal, nama in {"Accuracy": "Akurasi", "Precision (macro)": "Presisi makro", "Recall (macro)": "Recall makro",
                       "F1 (macro)": "F1 makro", "Val accuracy": "Akurasi validasi"}.items():
        if asal in uji.tabel:
            metrik[nama] = uji.tabel[asal].map(lambda v: persen(v, 2))
    st.html(f"""<h2 class="judul">Ketiga pilihan pada foto uji yang sama</h2>
      <p class="antar">{uji.terbaik} dipilih sebagai bawaan dari akurasi validasi, bukan dari data uji. Bila seri, yang
        dipilih model dengan bobot lebih kecil.</p>
      {tabel_html(metrik, lambda r: r["Model"] == uji.terbaik, padat=True)}""")
    audit = uji.audit_ukuran()
    if audit:
        ukuran, acak = map(persen, audit)
        st.html(f"""<div class="audit"><p class="skor">{ukuran}</p>
          <div><h3 class="subjudul">Akurasi tanpa melihat telurnya sama sekali</h3>
          <p>Model sederhana yang hanya tahu lebar, tinggi, dan rasio foto asli sudah mencapai {ukuran}, padahal tebakan acak
            {acak}. Cara foto diambil ikut membocorkan kelas, jadi sebagian akurasi di tabel atas bisa berasal dari sana.</p>
          </div></div>""")

with st.container(key="kelas"):
    if uji.per_kelas(uji.terbaik) is not None:
        st.html('<h2 class="judul">Kelas mana yang tertukar</h2>')
        kiri, kanan = st.columns([1.35, 1], gap="large")
        with kiri:
            model = st.segmented_control("Lihat hasil dari model", PILIHAN, default=uji.terbaik, required=True,
                                         key="model_laporan", size="large",
                                         format_func=lambda m: f"{m} {GABUNGAN}" if m == ENSEMBLE else m)
            kelas = uji.per_kelas(model)
            tabel = pd.DataFrame({"Kelas": kelas["kelas"], "Foto uji": kelas["n"], "Salah": kelas["salah"],
                                  "Presisi": kelas["presisi"].map(lambda v: persen(v, 2)),
                                  "Recall": kelas["recall"].map(lambda v: persen(v, 2)),
                                  "F1": kelas["f1"].map(lambda v: persen(v, 2))})
            rincian = RINCIAN_SALAH.get((model, uji.salah(model)), "")
            st.html(tabel_html(tabel, padat=True) + (f'<p class="antar">{rincian}</p>' if rincian else "")
                    + '<p class="catatan">Presisi: dari semua tebakan kelas itu, berapa yang benar. Recall: dari semua telur '
                      'kelas itu, berapa yang ditemukan. F1 merangkum keduanya.</p>')
        gambar_cm = PATHS.figures / f"cm_{'ensemble' if model == ENSEMBLE else model}.png"
        if gambar_cm.exists():
            grafik(kanan.container(key="panel_cm"), gambar_cm, f"Confusion matrix {model}: {uji.skor(model)} foto uji benar",
                   "Baris adalah label asli, kolom adalah tebakan. Angka di luar diagonal adalah foto yang salah ditebak.")

if (PATHS.figures / "kurva.png").exists():
    with st.container(key="kurva"):
        teks, gambar = st.columns([1, 2.1], gap="large", vertical_alignment="center")
        teks.html("""<section class="marmer"><h2 class="judul">Apakah model menghafal?</h2>
          <p>Celah lebar antara garis latih (biru) dan validasi (jingga) berarti model menghafal data latih. Di sini keduanya
            berimpit sampai epoch terakhir.</p>
          <p>Garis putus-putus menandai awal fine-tuning. Akurasi MobileNetV2 turun sesaat di titik itu lalu pulih, sedangkan
            akurasi validasi ResNet50 tidak ikut turun.</p></section>""")
        grafik(gambar, PATHS.figures / "kurva.png",
               "Akurasi dan loss latih dan validasi berimpit sampai epoch terakhir pada kedua model")

with st.container(key="bukti"):
    ada = {nama: isi for nama, isi in BUKTI.items() if (PATHS.figures / isi[0]).exists()}
    if ada:
        st.html('<h2 class="judul">Bukti dari notebook</h2>')
        pilih = st.segmented_control("Tampilkan gambar", list(ada), default=next(iter(ada)), required=True, key="bukti_pilih",
                                     size="large")
        berkas, judul, teks, alt = ada[pilih]
        st.html(f'<h3 class="subjudul">{judul}</h3><p class="antar">{teks}</p>')
        grafik(st.container(), PATHS.figures / berkas, alt, tanpa_judul=berkas == "salah_tebak.png")
    if uji.laporan:
        with st.expander("Laporan asli dari notebook"):
            st.code(uji.laporan, language=None)
