# Sumber gambar di folder ini

| Berkas | Asal | Lisensi |
|---|---|---|
| `marmer.webp` | Marmer putih `3cb23dd9` dari file Figma [Chicken Meat Website](https://www.figma.com/community/file/1277399551333222701/chicken-meat-website) karya Hamdi Thalat, dikompres ulang ke WebP | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.id) |
| `telur_hero.webp` | Potongan telur dari foto dataset `fertile.fertile-179` | Mengikuti dataset, tertulis "Unknown" di Kaggle |
| `telur_fertil.webp` | Potongan telur dari foto dataset `fertile.fertile-542` | Mengikuti dataset |
| `telur_infertil.webp` | Potongan telur dari foto dataset `infertile.infertile-724`, dicerminkan supaya arahnya sama dengan dua telur lain | Mengikuti dataset |
| `telur_mati.webp` | Potongan telur dari foto dataset `dead.dead-878` | Mengikuti dataset |
| `contoh/*.webp` | Potongan 224×224 dari foto di `outputs/samples`, sama dengan yang dilihat model | Mengikuti dataset |
| `alur/*.webp` | Foto contoh `outputs/samples/mati_3.jpg`: utuh, setelah dipotong, dan peta Grad-CAM kedua model. Dibuat `scripts/buat_alur.py` | Mengikuti dataset |

Keempat potongan telur berasal dari folder `training` di dataset dan hanya untuk ilustrasi. Telur contoh yang bisa diperiksa berasal dari
data uji, nama aslinya ada di `outputs/samples/SUMBER.md`.

`data_uri()` di `tampilan.py` menanam semua gambar ini ke halaman sebagai data URI, jadi server tidak perlu menyajikan folder `static/`.

Foto ayam mentah dan poster potongan daging di file Figma itu tidak dipakai. Isinya tidak cocok dengan telur tetas, dan
nama lapisannya menunjuk ke iStock, Pngtree, dan FavPNG, jadi belum tentu ikut lisensi CC BY 4.0.
