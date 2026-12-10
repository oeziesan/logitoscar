# Deploy ke Railway

Panduan ini mengasumsikan repositori sudah ada di GitHub dan kode sudah bisa
jalan di lokal.

## Kalau memakai repo yang sudah ada

Repositori ini sudah menyertakan dua berkas yang dibutuhkan Railway:

- `Procfile` menjalankan uvicorn dengan port dari `$PORT` dan host `0.0.0.0`
- `.python-version` mengunci Python 3.12

Langkahnya:

1. Buka https://railway.app dan login dengan akun GitHub.
2. Pilih **New Project** lalu **Deploy from GitHub repo**.
3. Pilih repositori `logitoscar`. Railway akan membaca `Procfile` dan mulai build.
4. Setelah service dibuat, buka tab **Variables** dan tambahkan:

   ```
   TMDB_API_KEY = <api key dari themoviedb.org>
   ```

   Tanpa variabel ini aplikasi tetap jalan, tetapi bagian "Rank a year" akan
   melaporkan bahwa API key tidak tersedia.
5. Buka tab **Settings**, cari **Networking**, lalu klik **Generate Domain**.
   Railway memberi alamat `https://<nama>.up.railway.app`.
6. Buka alamat tersebut. Halaman utama dan pemutaran ulang ceremony seharusnya
   langsung berfungsi.

## Hal yang perlu diketahui

**Port.** Railway memberi port lewat variabel lingkungan `PORT`, bukan angka
tetap 8000. Karena itu perintah di `Procfile` memakai `--port $PORT` dan
`--host 0.0.0.0`. Kalau host dibiarkan `127.0.0.1`, Railway tidak bisa menjangkau
aplikasi dari luar dan halaman akan gagal dimuat.

**Fitur Rank a year lambat.** Endpoint `/api/discover/<tahun>` mengambil detail
setiap film satu per satu dari TMDB, dan untuk 60 film itu memakan sekitar satu
menit. Railway membatasi waktu request pada layanan dengan proxy publik. Kalau
request terputus sebelum selesai, halaman akan menampilkan galat dan data tidak
lengkap.

Ada dua jalan keluar:

- Turunkan jumlah film yang diperiksa dengan mengubah `max_films` pada
  `app/discover.py` dari 60 menjadi 25. Hasil lebih cepat, kandidat lebih sedikit.
- Simpan hasil fetch ke cache berkas supaya klik berikutnya tidak mengambil ulang
  dari TMDB. Ini perlu perubahan kode dan belum dikerjakan.

**Data ikut ter-deploy.** `coef.csv`, `data/data_train.csv`, dan `data/data_meta.csv`
ada di repositori, jadi aplikasi langsung jalan tanpa melatih ulang dan tanpa
dataset Kaggle. `data/raw/` dan `.env` tidak ikut, dan memang tidak diperlukan.

**File sementara.** Railway menghapus berkas di luar repositori setiap kali
redeploy, jadi jangan menyimpan apa pun yang perlu bertahan di disk lokal
container.

**Biaya.** Paket gratis Railway memberi kredit terbatas per bulan. Untuk pemakaian
3 sampai 5 orang, aplikasi ini sangat ringan: uvicorn berjalan dengan sekitar 52 MB
RAM dan repositori tanpa data mentah hanya sekitar 5 MB.
