# Klasifikasi Fertilitas Telur Ayam dari Citra Candling

## 1. Deskripsi Proyek
Peternak perlu tahu lebih awal telur mana yang fertil, infertil, atau embrionya mati supaya mesin tetas tidak terisi telur yang tidak akan menetas. Proyek ini mengklasifikasikan foto candling ke tiga kelas tersebut lewat aplikasi web.

Dataset: [Chicken egg quality analysis dataset (Kaggle)](https://www.kaggle.com/datasets/hlnkmb/chicken-egg-analysis-dataset), 4.275 foto, 1.425 per kelas. Lisensi di Kaggle tertulis "Unknown", jadi dataset tidak ikut diunggah ke repositori ini.

## 2. Instalasi
Prasyarat: Python 3.11.

**Menjalankan aplikasi di laptop**
```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Aplikasi membaca bobot model, grafik, dan foto contoh dari folder `outputs/`.

**Melatih ulang di Google Colab**

Notebook berdiri sendiri: sel `%%writefile` di dalamnya menulis ulang kode `src/`, jadi yang perlu ada di Google Drive hanya dataset.
1. Upload `archive.zip` dari Kaggle ke `My Drive/UAP/dataset/archive.zip`.
2. Buka `notebooks/UAP_Telur.ipynb` di Google Colab (File > Upload notebook), pilih runtime T4 GPU, lalu Run all.
3. Di akhir, `outputs.zip` terunduh otomatis. Ekstrak isinya ke folder `outputs/`, lalu simpan notebook yang sudah berisi output sebagai `notebooks/UAP_Telur.ipynb`.

Bila kode di `src/` diubah, ubah juga sel `%%writefile` yang bersangkutan di notebook.

## 3. Model
MobileNetV2 (ringan) dan ResNet50 (lebih besar), keduanya transfer learning dari ImageNet. Fase 1 hanya melatih kepala baru (Adam 1e-3), fase 2 melepas lapisan terakhir base untuk fine-tuning (Adam 1e-5), masing-masing sampai 8 epoch dengan early stopping. Tiga konfigurasi dicoba per model dan dipilih dari akurasi validasi; kedua model memakai konfigurasi A (30 lapisan dilepas, dropout 0,3). Pilihan Ensemble merata-ratakan peluang kedua model.

Prapemrosesan: foto dipotong pada area telur lalu dijadikan persegi 224×224. Data dibagi menjadi 3.063 foto latih, 613 validasi, dan 599 uji; 324 foto yang punya kembaran (sidik jari dhash sama) selalu masuk bagian yang sama. Augmentasi hanya pada data latih, sampai total 5.400 citra.

## 4. Hasil dan Analisis
Diuji pada 599 foto yang tidak dipakai saat latihan maupun saat memilih konfigurasi. Angka disalin dari `outputs/metrics/hasil.csv`.

| Model | Akurasi | F1 makro | Presisi makro | Recall makro | Salah | Parameter | Bobot | Waktu CPU per foto |
|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | 0,9900 | 0,9898 | 0,9898 | 0,9898 | 6 dari 599 | 2,26 juta | 9,5 MB | 120 ms |
| ResNet50 | 0,9967 | 0,9966 | 0,9966 | 0,9967 | 2 dari 599 | 23,6 juta | 94,9 MB | 132 ms |
| Ensemble | 0,9950 | 0,9949 | 0,9949 | 0,9949 | 3 dari 599 | 25,9 juta | 104,3 MB | 328 ms |

Waktu CPU diukur di CPU Colab, satu foto per panggilan.

- **ResNet50 paling akurat** dan menjadi model bawaan aplikasi. Pilihannya diambil dari akurasi validasi (0,9984), bukan dari data uji. Ensemble punya akurasi validasi yang sama, dan aturan seri memilih bobot yang lebih kecil.
- **MobileNetV2 hampir setara dengan bobot sepuluh kali lebih kecil.** Selisihnya 4 foto dari 599.
- **Ensemble tidak menambah akurasi.** Hasilnya berada di antara kedua model, dengan waktu paling lama karena dua model dijalankan.
- **Tidak terlihat overfitting.** Kurva latih dan validasi berimpit sampai epoch terakhir. Akurasi validasi MobileNetV2 turun sesaat di epoch pertama fine-tuning (0,995 ke 0,917) lalu pulih dalam tiga epoch; ResNet50 tetap stabil.
- **Tuning:** melepas 60 lapisan (konfigurasi B) paling buruk untuk MobileNetV2 (0,9788). Pada ResNet50 ketiga konfigurasi sama-sama 0,9984, jadi konfigurasi bawaan A yang dipakai.
- **Ablasi crop:** MobileNetV2 yang dilatih tanpa crop justru sedikit lebih tinggi (akurasi uji 0,9950 dibanding 0,9900). Pada dataset ini crop tidak menaikkan akurasi, dan Grad-CAM model tanpa crop tetap menyorot telur. Crop tetap dipakai di aplikasi untuk menyeragamkan framing foto unggahan; dampaknya pada foto di luar dataset belum diuji.
- **Kesalahan:** ResNet50 salah pada dua foto, satu telur mati ditebak fertil dan satu infertil ditebak mati. Pada beberapa tebakan salah, Grad-CAM menyorot tepi atau latar hitam, bukan isi telur.

![Kurva latih dan validasi](outputs/figures/kurva.png)
![Confusion matrix MobileNetV2](outputs/figures/cm_MobileNetV2.png)
![Confusion matrix ResNet50](outputs/figures/cm_ResNet50.png)
![Confusion matrix Ensemble](outputs/figures/cm_ensemble.png)
![Grad-CAM](outputs/figures/gradcam.png)
![Ablasi crop](outputs/figures/ablasi_crop.png)

**Keterbatasan**
- Ukuran foto ikut membocorkan kelas. Regresi logistik yang hanya melihat lebar, tinggi, dan rasio foto asli mencapai akurasi uji 0,63, jauh di atas tebakan acak 0,33. Foto mati dan infertil banyak berukuran 4000×1800 atau 416×416, sedangkan ukuran foto fertil beragam. Sebagian akurasi yang sangat tinggi bisa berasal dari cara foto diambil, bukan hanya dari isi telur.
- Semua foto berasal dari satu dataset. Foto dari kamera, lampu, atau tata letak lain bisa menurunkan akurasi.
- Model hanya mengenal tiga kelas dan tidak punya jawaban "bukan telur".

## 5. Live Demo
_Isi link Streamlit Community Cloud di sini._

## Kredit Tampilan
Tata letak, warna, dan tekstur marmer aplikasi diadaptasi dari file Figma [Chicken Meat Website](https://www.figma.com/community/file/1277399551333222701/chicken-meat-website) karya Hamdi Thalat, lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.id). Foto telur berasal dari dataset di atas, rinciannya di `static/SUMBER.md`.

## Struktur Proyek
```text
├── app.py                  aplikasi Streamlit (tampilan saja)
├── requirements.txt        versi paket untuk aplikasi
├── .streamlit/config.toml  tema dan batas unggahan
├── static/                 CSS, skrip navbar, dan gambar tampilan (asal gambar di SUMBER.md)
├── notebooks/
│   └── UAP_Telur.ipynb     pelatihan dan evaluasi di Colab, berisi salinan kode src/
├── src/                    semua logika, satu kelas per tanggung jawab
│   ├── config.py           kelas, ukuran gambar, konfigurasi tuning, letak folder (Paths)
│   ├── preprocessing.py    EggCropper: baca foto, potong pada telur, jadikan persegi
│   ├── model.py            EggClassifier: bangun, latih, simpan, dan prediksi
│   ├── gradcam.py          GradCAM: peta area yang memengaruhi tebakan
│   ├── ensemble.py         SoftVotingEnsemble: rata-rata peluang beberapa model
│   ├── predictor.py        EggPredictor: alur prediksi untuk aplikasi
│   ├── data.py             CandlingDataset: muat, bagi, audit, augmentasi (notebook)
│   ├── trainer.py          Trainer: latihan dua fase dengan checkpoint (notebook)
│   ├── evaluator.py        Evaluator: metrik dan waktu CPU (notebook)
│   └── visualizer.py       Visualizer: semua grafik laporan (notebook)
└── outputs/                semua hasil notebook, dibaca aplikasi
    ├── models/             bobot MobileNetV2 dan ResNet50, terbaik.json
    ├── figures/            kurva, confusion matrix, Grad-CAM
    ├── metrics/            hasil.csv, tuning.csv, laporan per kelas, versi paket
    └── samples/            9 foto contoh dari data uji, dengan atribusi
```
