# Klasifikasi Fertilitas Telur Ayam dari Citra Candling

Transfer learning MobileNetV2 dan ResNet50, ensemble soft voting, dan Grad-CAM, disajikan lewat aplikasi web Streamlit.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3119/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit 1.69](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/agussusanto7/klasifikasi-fertilitas-telur-candling/blob/main/notebooks/UAP_Telur.ipynb)

![Halaman depan aplikasi Cek Telur Tetas](assets/tampilan_beranda.jpg)

| Ringkasan | Nilai |
|---|---|
| Kelas | 3 (Mati, Fertil, Infertil) |
| Foto asli | 4.275 (1.425 per kelas) |
| Total setelah augmentasi | 5.400 (tambahan 1.125 foto, hanya di data latih) |
| Foto uji | 599 |
| Akurasi terbaik | 99,67% (ResNet50, 2 salah dari 599) |
| F1 makro terbaik | 99,66% (ResNet50) |
| Model paling ringan | MobileNetV2, bobot 9,5 MB, akurasi 99,00% |

---

## Daftar Isi
1. [Deskripsi Proyek](#1-deskripsi-proyek)
2. [Dataset](#2-dataset)
3. [Arsitektur Model](#3-arsitektur-model)
4. [Hasil Evaluasi](#4-hasil-evaluasi)
5. [Analisis Kesalahan](#5-analisis-kesalahan)
6. [Perbandingan Model](#6-perbandingan-model)
7. [Fitur Aplikasi](#7-fitur-aplikasi)
8. [Instalasi](#8-instalasi)
9. [Penggunaan](#9-penggunaan)
10. [Live Demo](#10-live-demo)
11. [Struktur Proyek](#11-struktur-proyek)
12. [Teknologi dan Versi](#12-teknologi-dan-versi)
13. [Keterbatasan](#13-keterbatasan)
14. [Referensi](#14-referensi)
15. [Penulis dan Kredit](#15-penulis-dan-kredit)

---

## 1. Deskripsi Proyek

### Latar belakang
Candling adalah cara melihat isi telur dengan menyinarinya memakai lampu atau senter di ruang gelap. Peternak memakainya untuk memisahkan telur yang tidak akan menetas, supaya tempat di mesin tetas tidak terbuang. Membaca hasil candling butuh pengalaman, dan pada jumlah telur yang banyak pekerjaan ini melelahkan.

### Tujuan
Membangun model yang menebak kondisi telur dari foto candling ke salah satu dari tiga kelas, lalu menyajikannya sebagai aplikasi web yang juga menunjukkan bagian foto yang paling memengaruhi tebakan.

| Kelas | Arti |
|---|---|
| **Fertil** | Telur dibuahi dan embrionya berkembang |
| **Infertil** | Telur tidak dibuahi |
| **Mati** | Embrio sempat berkembang lalu mati |

### Konteks akademik
- **Mata kuliah**: Praktikum Pembelajaran Mesin, kelas A, semester 7
- **Jenis tugas**: Ujian Akhir Praktikum (UAP)
- **Pelatihan**: Google Colab dengan GPU T4

---

## 2. Dataset

### Informasi dataset
| Keterangan | Nilai |
|---|---|
| Sumber | [Chicken Egg Analysis Dataset](https://www.kaggle.com/datasets/hlnkmb/chicken-egg-analysis-dataset), Kaggle, pengunggah hlnkmb |
| Jumlah foto | 4.275 |
| Kelas | dead, fertile, infertile (label diambil dari awalan nama berkas) |
| Lisensi | Tertulis "Unknown", jadi dataset tidak diunggah ulang ke repositori ini |

### Distribusi kelas
| Kelas | Jumlah foto | Foto uji |
|---|---|---|
| Mati (dead) | 1.425 | 191 |
| Fertil (fertile) | 1.425 | 196 |
| Infertil (infertile) | 1.425 | 212 |
| **Total** | **4.275** | **599** |

Ketiga kelas seimbang, jadi tidak perlu bobot kelas.

### Pembagian data
| Bagian | Jumlah | Dipakai untuk |
|---|---|---|
| Latih | 3.063 | Melatih model |
| Validasi | 613 | Early stopping dan memilih konfigurasi |
| Uji | 599 | Penilaian akhir, dipakai sekali |

Pembagian memakai `StratifiedGroupKFold`: satu dari 7 lipatan menjadi data uji, lalu satu dari 6 lipatan sisanya menjadi validasi. Sebanyak 324 foto ternyata kembaran dari foto lain (sidik jari dhash sama). Foto kembar selalu masuk bagian yang sama, sehingga foto uji tidak pernah muncul di data latih. Asersi di notebook memeriksa hal ini.

### Augmentasi
Augmentasi hanya diterapkan pada data latih.

| Keterangan | Nilai |
|---|---|
| Foto asli | 4.275 |
| Foto hasil augmentasi | 1.125 |
| Total | 5.400 |
| Rasio asli : augmentasi | 1 : 0,26 (batas modul 1 : 4) |
| Transformasi | Cermin horizontal, putar ±30°, zoom 0,9 sampai 1,1, geser warna lampu, terang-gelap 0,75 sampai 1,25 |

### Prapemrosesan
1. **Crop telur.** Area paling terang dicari dengan ambang Otsu, lalu foto dipotong pada area itu. Bila tidak ada area terang yang cukup besar (minimal 2% foto), foto dipakai utuh.
2. **Letterbox.** Hasil crop diberi bingkai hitam sampai persegi, lalu diubah ke 224 × 224 piksel tanpa memotong isi.
3. **Skala piksel** mengikuti `preprocess_input` masing-masing model.

### Audit jalan pintas: ukuran foto
Regresi logistik yang hanya melihat lebar, tinggi, dan rasio foto asli mencapai **akurasi uji 63,11%**, jauh di atas tebakan acak 33,33%. Artinya ukuran foto ikut membocorkan kelas.

| Kelas | Ukuran foto paling sering |
|---|---|
| Mati | 4000×1800 (369 foto), 416×416 (343 foto) |
| Infertil | 416×416 (451 foto), 4000×1800 (376 foto) |
| Fertil | Beragam; ukuran tersering hanya 5 foto |

Model tidak menerima ukuran asli secara langsung karena semua foto diubah ke 224 × 224, tetapi ciri pengambilan foto tetap bisa terbawa. Hal ini dibahas di [Keterbatasan](#13-keterbatasan).

---

## 3. Arsitektur Model

Kedua model memakai **transfer learning dari bobot ImageNet** dengan kepala klasifikasi yang sama.

```
Foto candling (ukuran bebas)
    ↓
EggCropper: potong pada telur, letterbox ke 224 × 224
    ↓
preprocess_input khusus model
    ↓
Base ImageNet tanpa lapisan atas (MobileNetV2 atau ResNet50)
    ↓
GlobalAveragePooling2D
    ↓
Dropout(0.3)
    ↓
Dense(3) bernama "logit"      ← skor yang dipakai Grad-CAM
    ↓
Softmax → peluang Mati, Fertil, Infertil
```

Logit sengaja dipisah dari softmax. Saat model sangat yakin, gradien softmax mendekati nol sehingga peta Grad-CAM jadi kosong; gradien logit tidak punya masalah itu.

### MobileNetV2
| Keterangan | Nilai |
|---|---|
| Peta fitur terakhir | 7 × 7 × 1280 |
| Parameter total | 2.261.827 |
| Ukuran bobot | 9,5 MB |
| Prapemrosesan | Skala piksel ke rentang -1 sampai 1 |

### ResNet50
| Keterangan | Nilai |
|---|---|
| Peta fitur terakhir | 7 × 7 × 2048 |
| Parameter total | 23.593.859 |
| Ukuran bobot | 94,9 MB |
| Prapemrosesan | Urutan kanal BGR, dikurangi rata-rata piksel ImageNet |

### Ensemble (soft voting)
Peluang tiga kelas dari MobileNetV2 dan ResNet50 dirata-rata, lalu kelas dengan rata-rata tertinggi menjadi tebakan.

### Strategi pelatihan dua fase
| Fase | Yang dilatih | Learning rate | Epoch maksimum |
|---|---|---|---|
| 1 | Kepala baru saja, base dibekukan | 1e-3 | 8 |
| 2 (fine-tuning) | Kepala dan lapisan terakhir base | 1e-5 | 8 |

### Hiperparameter
| Hiperparameter | Nilai |
|---|---|
| Ukuran input | 224 × 224 × 3 |
| Batch size | 32 |
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Early stopping | Pantau `val_loss`, patience 3, bobot terbaik dipulihkan |
| Dropout | 0,3 |
| Lapisan base yang dilepas di fase 2 | 30 terakhir |
| Seed | 42 (pembagian data, augmentasi, dan Keras) |

Semua konfigurasi berjalan penuh 8 + 8 epoch; early stopping tidak pernah menghentikan latihan lebih awal.

### Tuning
Tiga konfigurasi dicoba per model, lalu dipilih dari **akurasi validasi**. Data uji tidak dipakai untuk memilih.

| Konfigurasi | Lapisan dilepas | Dropout | Validasi MobileNetV2 | Validasi ResNet50 |
|---|---|---|---|---|
| **A (dipakai)** | 30 | 0,3 | **99,51%** | **99,84%** |
| B | 60 | 0,3 | 97,88% | 99,84% |
| C | 30 | 0,5 | 99,18% | 99,84% |

Ketiga konfigurasi ResNet50 seri, jadi konfigurasi bawaan A yang dipakai.

---

## 4. Hasil Evaluasi

Semua angka disalin dari `outputs/metrics/hasil.csv` dan `outputs/metrics/laporan_klasifikasi.txt`.

### Perbandingan keseluruhan
| Model | Akurasi | Presisi makro | Recall makro | F1 makro | Salah | Waktu CPU per foto |
|---|---|---|---|---|---|---|
| MobileNetV2 | 99,00% | 98,98% | 98,98% | 98,98% | 6 dari 599 | 120 ms |
| **ResNet50** | **99,67%** | **99,66%** | **99,67%** | **99,66%** | **2 dari 599** | 132 ms |
| Ensemble | 99,50% | 99,49% | 99,49% | 99,49% | 3 dari 599 | 328 ms |

Waktu CPU diukur di CPU Colab, satu foto per panggilan, karena aplikasi berjalan tanpa GPU. **ResNet50 menjadi model bawaan aplikasi**, dipilih dari akurasi validasi (99,84%). Ensemble punya akurasi validasi yang sama, dan bila seri yang dipilih model dengan bobot lebih kecil.

### Performa per kelas

**Mati (191 foto uji)**
| Model | Presisi | Recall | F1 |
|---|---|---|---|
| MobileNetV2 | 98,44% | 98,95% | 98,69% |
| ResNet50 | 99,48% | 99,48% | 99,48% |
| Ensemble | 99,47% | 98,95% | 99,21% |

**Fertil (196 foto uji)**
| Model | Presisi | Recall | F1 |
|---|---|---|---|
| MobileNetV2 | 98,97% | 98,47% | 98,72% |
| ResNet50 | 99,49% | 100,00% | 99,75% |
| Ensemble | 98,99% | 100,00% | 99,49% |

**Infertil (212 foto uji)**
| Model | Presisi | Recall | F1 |
|---|---|---|---|
| MobileNetV2 | 99,53% | 99,53% | 99,53% |
| ResNet50 | 100,00% | 99,53% | 99,76% |
| Ensemble | 100,00% | 99,53% | 99,76% |

Infertil paling mudah dikenali oleh ketiga pilihan, sedangkan kelas Mati punya F1 terendah di ketiga pilihan.

### Kurva latih dan validasi
![Kurva latih dan validasi MobileNetV2 dan ResNet50](outputs/figures/kurva.png)

- **Tidak terlihat overfitting.** Kurva latih dan validasi berimpit sampai epoch terakhir.
- **MobileNetV2 turun sesaat di awal fine-tuning.** Akurasi validasi turun dari 99,5% ke 91,7% di epoch pertama fase 2, lalu pulih dalam tiga epoch. Akurasi validasi akhirnya sama dengan akhir fase 1, jadi fine-tuning tidak menambah akurasi untuk model ini.
- **ResNet50 stabil** di kedua fase.

---

## 5. Analisis Kesalahan

### ResNet50 (model bawaan)
![Confusion matrix ResNet50](outputs/figures/cm_ResNet50.png)

| Foto | Label asli | Tebakan | Keyakinan | Dugaan penyebab |
|---|---|---|---|---|
| `dead-968` | Mati | Fertil | 77% | Difoto sangat dekat sehingga telur memenuhi bingkai, framing yang umum pada foto fertil di dataset |
| `infertile-872` | Infertil | Mati | 100% | Cahaya biru-kuning yang tidak biasa dan pantulan terang di tepi bawah; Grad-CAM menyorot pantulan itu, bukan isi telur |

![Foto uji yang salah ditebak ResNet50](outputs/figures/salah_tebak.png)

Keduanya terjadi dengan keyakinan di atas 70%, jadi peringatan "model kurang yakin" di aplikasi tidak menangkap satu pun dari dua kesalahan ini.

### MobileNetV2
![Confusion matrix MobileNetV2](outputs/figures/cm_MobileNetV2.png)

| Label asli | Tebakan | Jumlah |
|---|---|---|
| Mati | Fertil | 2 |
| Fertil | Mati | 2 |
| Fertil | Infertil | 1 |
| Infertil | Mati | 1 |

Empat dari enam kesalahan adalah pertukaran Mati dan Fertil.

### Ensemble
![Confusion matrix Ensemble](outputs/figures/cm_ensemble.png)

Tiga kesalahan: dua foto Mati ditebak Fertil dan satu Infertil ditebak Mati. Jumlah kesalahan Mati ke Fertil sama dengan MobileNetV2 (dua), sehingga Ensemble tidak lebih akurat daripada ResNet50 sendiri.

### Grad-CAM
![Grad-CAM pada foto uji, benar dan salah](outputs/figures/gradcam.png)

Merah dan kuning menandai area yang paling memengaruhi tebakan. Pada tebakan benar, area panas umumnya berada di badan telur. Pada beberapa tebakan salah, area panas justru berada di tepi foto, latar hitam, atau pantulan lampu.

### Ablasi: apakah crop telur membantu?
MobileNetV2 konfigurasi A dilatih ulang pada foto utuh tanpa crop.

| Varian | Akurasi validasi | Akurasi uji |
|---|---|---|
| Dengan crop | 99,51% | 99,00% |
| Tanpa crop | 100,00% | 99,50% |

![Grad-CAM MobileNetV2 dengan dan tanpa crop](outputs/figures/ablasi_crop.png)

Pada dataset ini crop **tidak menaikkan akurasi**, dan Grad-CAM model tanpa crop tetap menyorot telur. Crop tetap dipakai di aplikasi supaya foto unggahan dengan framing yang beragam diproses dengan cara yang sama. Dampaknya pada foto di luar dataset belum diuji.

---

## 6. Perbandingan Model

| Model | Kelebihan | Kekurangan | Cocok untuk |
|---|---|---|---|
| **MobileNetV2** | Bobot 9,5 MB, sepuluh kali lebih kecil dari ResNet50<br>Akurasi tetap 99,00% | Kesalahan terbanyak (6), sebagian besar Mati dan Fertil tertukar<br>Akurasi turun sesaat saat fine-tuning | Perangkat dengan memori terbatas |
| **ResNet50** | Akurasi tertinggi (99,67%)<br>Recall Fertil 100%<br>Kurva paling stabil | Bobot 94,9 MB, mendekati batas berkas GitHub 100 MB | Model bawaan aplikasi |
| **Ensemble** | Recall Fertil 100%<br>Keputusan dari dua model | Tidak lebih akurat dari ResNet50<br>Waktu 328 ms dan bobot total 104,3 MB | Pembanding, untuk melihat apakah dua model sepakat |

Di CPU Colab, selisih waktu MobileNetV2 dan ResNet50 kecil (120 ms dan 132 ms per foto). Keunggulan utama MobileNetV2 ada pada ukuran bobot.

---

## 7. Fitur Aplikasi

Aplikasi terdiri dari lima halaman. Foto dan model yang dipilih tetap tersimpan saat berpindah halaman.

**Beranda**
- Judul proyek, model yang dipakai, dan fakta singkatnya: tugas, jumlah data, kelas, dan akurasi uji.
- Ciri ketiga kondisi telur dan hasil uji ketiga pilihan model. Satu telur kecil mewakili satu foto uji, yang padam salah ditebak.

**Periksa**
- Unggah beberapa foto sekaligus (JPG atau PNG, maksimal 10 MB per foto) atau ambil foto langsung dengan kamera.
- Sembilan telur contoh dari data uji, tiga per kelas. Label aslinya ditampilkan, jadi benar atau salahnya tebakan langsung terlihat.
- Pilih model: MobileNetV2, ResNet50 (bawaan), atau Ensemble (ResNet50 + MobileNetV2).
- Kartu per foto berisi tebakan, peluang tiap kelas, foto setelah crop, dan peta Grad-CAM dengan kepekatan warna yang bisa diatur.
- Kartu Ensemble juga memuat peluang dari tiap model, rata-ratanya, dan keterangan apakah kedua model sepakat.
- Peringatan bila kedua model berbeda pendapat, keyakinan di bawah 70%, telur tidak terdeteksi, atau foto hampir hitam atau polos.
- Bila foto lebih dari satu, jumlah tebakan per kelas dan jumlah foto yang perlu dicek ulang tampil di atas kartu.
- Semua hasil bisa diunduh sebagai CSV.

**Model**
- Perjalanan satu foto dari aslinya sampai menjadi tebakan Ensemble, dengan gambar dan angka asli.
- Perbandingan kegunaan, ukuran, dan waktu hitung ketiga pilihan, pembagian data, dua fase latihan, dan konfigurasi tuning.

**Evaluasi**
- Metrik pada data uji, laporan per kelas dan confusion matrix untuk model yang dipilih, kurva latih, dan galeri gambar dari notebook.

**Tentang**
- Alasan proyek, kapan hasilnya tidak bisa dipegang, perlakuan data, dan rujukan.

---

## 8. Instalasi

### Prasyarat
- Python 3.11
- Git

### Langkah 1: Clone repositori
```bash
git clone https://github.com/agussusanto7/klasifikasi-fertilitas-telur-candling.git
cd klasifikasi-fertilitas-telur-candling
```

### Langkah 2: Buat lingkungan dan pasang paket
Windows (PowerShell):
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS atau Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Langkah 3: Bobot model
Tidak perlu diunduh terpisah. Bobot hasil latihan sudah ada di `outputs/models/`:
- `MobileNetV2.weights.h5`
- `ResNet50.weights.h5`
- `terbaik.json` (model bawaan dan konfigurasi terpilih)

---

## 9. Penggunaan

### Menjalankan aplikasi
```bash
streamlit run app.py
```
Aplikasi terbuka di `http://localhost:8501`. Hentikan dengan Ctrl+C di terminal.

### Memakai aplikasi
1. Buka halaman **Periksa**, lalu unggah foto candling, ambil foto dengan kamera, atau pilih telur contoh.
2. Pilih model yang memeriksa. ResNet50 sudah terpilih sebagai bawaan. Pilih Ensemble untuk melihat pendapat kedua model sekaligus.
3. Baca kartu hasil di bawah pilihan model. Geser slider untuk mengatur kepekatan warna Grad-CAM.
4. Klik **Unduh hasil (CSV)** untuk menyimpan semua hasil.

### Melatih ulang di Google Colab
Notebook berdiri sendiri: sel `%%writefile` di dalamnya menulis ulang kode `src/`, jadi yang perlu ada di Google Drive hanya dataset.
1. Upload `archive.zip` dari Kaggle ke `My Drive/UAP/dataset/archive.zip`.
2. Buka `notebooks/UAP_Telur.ipynb` di Google Colab (lewat tombol **Buka di Colab** di atas, atau File > Upload notebook).
3. Pilih Runtime > Change runtime type > **T4 GPU**, lalu Runtime > Run all.
4. Di akhir, `outputs.zip` terunduh otomatis. Ekstrak isinya ke folder `outputs/`, lalu simpan notebook yang sudah berisi output sebagai `notebooks/UAP_Telur.ipynb`.
5. Jalankan `python scripts/buat_alur.py` supaya diagram di halaman Model memakai bobot yang baru.

Bila Colab terputus, jalankan Run all lagi: konfigurasi yang sudah selesai dimuat dari checkpoint di Drive. Bila kode di `src/` diubah, ubah juga sel `%%writefile` yang bersangkutan di notebook.

---

## 10. Live Demo

Aplikasi berjalan di Streamlit Community Cloud: **https://klasifikasi-fertilitas-telur-candling.streamlit.app/**

Community Cloud menidurkan aplikasi yang 12 jam tidak dibuka. Workflow [bangunkan.yml](.github/workflows/bangunkan.yml) membuka aplikasi dengan browser tiap 6 jam dan mengklik tombol bangunkan bila perlu. Bila tetap muncul halaman "This app has gone to sleep", klik tombolnya lalu tunggu sekitar satu menit sampai model termuat.

![Hasil pemeriksaan foto contoh di aplikasi](assets/tampilan_hasil.jpg)

---

## 11. Struktur Proyek
```text
klasifikasi-fertilitas-telur-candling/
├── app.py                  pintu masuk Streamlit: navigasi dan kaki halaman
├── tampilan.py             fungsi bersama semua halaman: baca hasil uji, tabel, gambar
├── halaman/                beranda, periksa, model, evaluasi, tentang
├── requirements.txt        versi paket untuk aplikasi
├── README.md
├── .streamlit/
│   └── config.toml         tema dan batas unggahan
├── .github/workflows/
│   └── bangunkan.yml       buka aplikasi tiap 6 jam supaya tidak tertidur
├── src/                    logika, satu kelas per tanggung jawab
│   ├── config.py           kelas, ukuran gambar, konfigurasi tuning, letak folder
│   ├── preprocessing.py    EggCropper: baca foto, potong pada telur, jadikan persegi
│   ├── model.py            EggClassifier: bangun, latih, simpan, prediksi
│   ├── gradcam.py          GradCAM: peta area yang memengaruhi tebakan
│   ├── ensemble.py         SoftVotingEnsemble: rata-rata peluang beberapa model
│   ├── predictor.py        EggPredictor: alur prediksi untuk aplikasi
│   ├── data.py             CandlingDataset: muat, bagi, audit, augmentasi
│   ├── trainer.py          Trainer: latihan dua fase dengan checkpoint
│   ├── evaluator.py        Evaluator: metrik dan waktu CPU
│   └── visualizer.py       Visualizer: grafik laporan
├── notebooks/
│   └── UAP_Telur.ipynb     pelatihan dan evaluasi di Colab, berisi salinan kode src/
├── outputs/                hasil notebook, dibaca aplikasi
│   ├── models/             bobot MobileNetV2 dan ResNet50, terbaik.json
│   ├── figures/            kurva, confusion matrix, Grad-CAM, ablasi
│   ├── metrics/            hasil.csv, tuning.csv, laporan per kelas, versi paket
│   └── samples/            9 foto contoh dari data uji, dengan atribusi
├── scripts/
│   ├── buat_alur.py        buat ulang gambar diagram di halaman Model
│   └── bangunkan.py        buka aplikasi online dan bangunkan bila tertidur
├── static/                 CSS, skrip navbar, dan gambar tampilan
└── assets/                 tangkapan layar untuk README
```

---

## 12. Teknologi dan Versi

| Kebutuhan | Pustaka | Versi aplikasi | Versi saat melatih (Colab) |
|---|---|---|---|
| Bahasa | Python | 3.11 | 3.13 |
| Deep learning | TensorFlow (CPU), Keras | 2.22.1, 3.16.0 | 2.22.0, 3.15.1 |
| Pengolahan citra | OpenCV (headless) | 5.1.0 | 4.14.0 |
| Data | NumPy, pandas | 2.4.6, 3.1.2 | 2.4.6, 2.2.3 |
| Aplikasi web | Streamlit | 1.69.0 | tidak dipakai |
| Evaluasi dan grafik | scikit-learn, Matplotlib | tidak dipakai | bawaan Colab |

Versi di `requirements.txt` sudah diuji memuat bobot hasil Colab: kesembilan foto contoh ditebak benar, dan dua kesalahan ResNet50 dari Colab muncul sama persis. Versi saat melatih tercatat di `outputs/metrics/versi.txt`.

---

## 13. Keterbatasan
- **Ukuran foto ikut membocorkan kelas** (lihat [audit jalan pintas](#audit-jalan-pintas-ukuran-foto)). Sebagian akurasi yang sangat tinggi bisa berasal dari cara foto diambil, bukan hanya dari isi telur.
- **Semua foto berasal dari satu dataset.** Foto dari kamera, lampu, atau tata letak lain bisa menurunkan akurasi.
- **Model hanya mengenal tiga kelas** dan tidak punya jawaban "bukan telur". Foto apa pun tetap diberi salah satu kelas; peringatan di aplikasi membantu, tetapi tidak menjamin.
- **Peta Grad-CAM kasar** karena berasal dari grid 7 × 7 yang diperbesar. Peta menunjukkan di mana model melihat, bukan alasan biologisnya.

---

## 14. Referensi
- hlnkmb. *Chicken Egg Analysis Dataset*. Kaggle. https://www.kaggle.com/datasets/hlnkmb/chicken-egg-analysis-dataset
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.

---

## 15. Penulis dan Kredit
- **Penulis**: pemilik akun GitHub [agussusanto7](https://github.com/agussusanto7), untuk UAP Praktikum Pembelajaran Mesin kelas A, semester 7.
- **Dataset**: hlnkmb di Kaggle. Hanya 9 foto contoh yang disertakan, dengan atribusi di `outputs/samples/SUMBER.md` dan `static/SUMBER.md`.
- **Tampilan**: tata letak, warna, dan tekstur marmer diadaptasi dari file Figma [Chicken Meat Website](https://www.figma.com/community/file/1277399551333222701/chicken-meat-website) karya Hamdi Thalat, lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.id).
- **Lisensi kode**: dibuat untuk tugas kuliah dan belum diberi lisensi terbuka.
