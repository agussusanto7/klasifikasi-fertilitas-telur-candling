# Klasifikasi Fertilitas Telur Ayam dari Citra Candling

## 1. Deskripsi Proyek
Peternak perlu tahu lebih awal telur mana yang fertil, infertil, atau embrionya mati supaya mesin tetas tidak terisi telur yang tidak akan menetas. Proyek ini mengklasifikasikan foto candling ke tiga kelas tersebut lewat aplikasi web.

Dataset: [Chicken egg quality analysis dataset (Kaggle)](https://www.kaggle.com/datasets/hlnkmb/chicken-egg-analysis-dataset), 4.275 foto, 1.425 per kelas. Lisensi di Kaggle tertulis "Unknown".

## 2. Instalasi
1. Latih model: buka `UAP_Telur.ipynb` di Google Colab (GPU T4), taruh `archive.zip` di My Drive, Run all.
2. Ekstrak `hasil_uap.zip` ke folder proyek ini.
3. `pip install -r requirements.txt`
4. `streamlit run app.py`

## 3. Model
MobileNetV2 (ringan) dan ResNet50 (lebih besar), keduanya transfer learning dari ImageNet, lalu fine-tuning 30 lapisan terakhir.

Prapemrosesan: foto dipotong pada area telur (foto fertil di dataset jauh lebih zoom daripada kelas lain), foto kembar dijaga di bagian data yang sama, augmentasi hanya pada data latih.

## 4. Hasil dan Analisis
_Isi tabel ini dari `hasil.csv` setelah training._

| Model | Accuracy | F1 (macro) |
|---|---|---|
| MobileNetV2 | | |
| ResNet50 | | |

![Kurva](kurva.png)
![CM MobileNetV2](cm_MobileNetV2.png)
![CM ResNet50](cm_ResNet50.png)
![Grad-CAM](gradcam.png)

**Keterbatasan:** foto tiap kelas kemungkinan diambil dengan kamera dan tata letak berbeda. Pemotongan area telur mengurangi, tetapi tidak menghilangkan, peluang model menebak dari ciri kamera. Akurasi pada foto baru bisa lebih rendah.

## 5. Live Demo
_Isi link Streamlit Community Cloud di sini._
