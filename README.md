# Pemodelan Topik Ulasan Film menggunakan LDA

Repositori ini menyediakan contoh aplikasi sederhana untuk melakukan pemodelan
Topik pada ulasan film berbahasa Indonesia menggunakan algoritma Latent
Dirichlet Allocation (LDA) dari scikit-learn.

## Struktur Proyek

- `app.py` – skrip utama untuk menjalankan pemodelan topik.
- `src/topic_modeling.py` – fungsi utilitas untuk memuat data, membangun
  pipeline, melatih model, dan menampilkan ringkasan topik.
- `data/movie_reviews.csv` – dataset contoh berisi beberapa ulasan film.
- `requirements.txt` – dependensi Python yang dibutuhkan.

## Menjalankan Aplikasi

1. Buat dan aktifkan lingkungan virtual (opsional namun dianjurkan):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Instal dependensi:

   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi:

   ```bash
   python app.py --n-topics 3 --n-words 6
   ```

   Parameter dapat disesuaikan:

   - `--dataset`: path ke file CSV lain dengan kolom `review`.
   - `--n-topics`: jumlah topik yang ingin diekstraksi.
   - `--n-words`: jumlah kata yang ditampilkan untuk masing-masing topik.
   - `--max-features`: batas jumlah fitur unik yang digunakan CountVectorizer.

Aplikasi akan menampilkan ringkasan kata teratas untuk setiap topik dan distribusi
topik untuk setiap ulasan dalam dataset.
