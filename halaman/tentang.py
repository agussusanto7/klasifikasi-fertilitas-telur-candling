import streamlit as st

from tampilan import FIGMA, KAGGLE, REPO, foto_contoh, kepala_halaman

LUAR = 'target="_blank" rel="noopener"'

kepala_halaman("Tentang proyek ini",
               "Dibuat untuk Ujian Akhir Praktikum Pembelajaran Mesin, kelas A, semester 7.", "telur_infertil.webp")

with st.container(key="tentang"):
    st.html(f"""
    <section class="marmer uraian">
      <div>
        <h2 class="judul">Kenapa candling</h2>
        <div>
          <p class="besar">Peternak menyinari telur di ruang gelap untuk memisahkan yang tidak akan menetas, supaya tempat di
            mesin tetas tidak terbuang.</p>
          <p>Membaca hasilnya butuh pengalaman, dan melelahkan bila telurnya banyak. Proyek ini mencoba menebak kondisi telur
            dari foto candling, lalu menunjukkan bagian foto yang memengaruhi tebakan itu supaya hasilnya bisa diperiksa
            orang.</p>
        </div>
      </div>
      <div>
        <h2 class="judul">Kapan hasilnya tidak bisa dipegang</h2>
        <dl>
          <dt>Foto dari alat lain</dt>
          <dd>Semua foto latih berasal dari satu dataset. Foto dari kamera, lampu, atau tata letak lain bisa menurunkan
            akurasi.</dd>
          <dt>Foto yang bukan telur</dt>
          <dd>Model hanya mengenal tiga kelas dan tidak punya jawaban "bukan telur". Foto apa pun tetap diberi salah satu
            kelas. Peringatan keyakinan rendah dan deteksi telur membantu, tetapi tidak menjamin.</dd>
          <dt>Peta Grad-CAM</dt>
          <dd>Petanya kasar karena berasal dari grid 7 × 7 yang diperbesar. Peta menunjukkan di mana model melihat, bukan
            alasan biologisnya.</dd>
        </dl>
      </div>
      <div>
        <h2 class="judul">Data dan foto Anda</h2>
        <div>
          <p>Model dilatih dari <a href="{KAGGLE}" {LUAR}>Chicken Egg Analysis Dataset</a> di Kaggle, pengunggah hlnkmb: 4.275
            foto, 1.425 per kelas. Lisensinya tertulis "Unknown", jadi yang disertakan di sini hanya {len(foto_contoh())} foto
            contoh dan 4 potongan telur untuk ilustrasi.</p>
          <p>Foto yang Anda unggah tidak ditulis ke disk. Hasil 64 foto terakhir disimpan sementara di memori server agar tidak
            dihitung ulang, lalu hilang saat aplikasi dimulai ulang.</p>
        </div>
      </div>
      <div>
        <h2 class="judul">Dibuat dengan</h2>
        <dl>
          <dt>Model</dt><dd>TensorFlow dan Keras, dilatih di Google Colab dengan GPU T4</dd>
          <dt>Pengolahan foto</dt><dd>OpenCV dan NumPy</dd>
          <dt>Aplikasi</dt><dd>Streamlit, berjalan di CPU</dd>
          <dt>Kode</dt><dd><a href="{REPO}" {LUAR}>agussusanto7 di GitHub</a>, lengkap dengan notebook pelatihannya</dd>
          <dt>Tampilan</dt><dd>Tata letak, warna, dan marmer diadaptasi dari <a href="{FIGMA}" {LUAR}>Chicken Meat Website</a>
            karya Hamdi Thalat, <a href="https://creativecommons.org/licenses/by/4.0/deed.id" {LUAR}>CC BY 4.0</a></dd>
        </dl>
      </div>
      <div>
        <h2 class="judul">Rujukan</h2>
        <ul>
          <li>He, Zhang, Ren, dan Sun (2016). <cite>Deep Residual Learning for Image Recognition</cite>. CVPR.</li>
          <li>Sandler, Howard, Zhu, Zhmoginov, dan Chen (2018). <cite>MobileNetV2: Inverted Residuals and Linear
            Bottlenecks</cite>. CVPR.</li>
          <li>Selvaraju, Cogswell, Das, Vedantam, Parikh, dan Batra (2017). <cite>Grad-CAM: Visual Explanations from Deep
            Networks via Gradient-based Localization</cite>. ICCV.</li>
        </ul>
      </div>
    </section>""")
