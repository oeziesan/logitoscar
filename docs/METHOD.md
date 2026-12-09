# Metodologi

Dokumen ini menjelaskan keputusan teknis proyek, metrik evaluasi, dan batasannya.
Ringkasan ada di README; di sini detail dan alasannya.

---

## 1. Masalah

Prediksi pemenang **Best Picture** Oscar sebagai masalah **pilihan diskret**:
setiap ceremony adalah satu *choice set* (5 sampai 10 nomine), dan tepat satu film
terpilih. Yang dimodelkan adalah peluang relatif antar nomine **dalam satu ceremony**,
bukan peluang absolut dari seluruh film dunia.

---

## 2. Data

| Sumber | Isi | Perlakuan |
|---|---|---|
| `full_data.csv` (Kaggle) | label Best Picture + IMDb id | diunduh manual, tidak di-commit |
| TMDB API | metadata film (budget, revenue, runtime, vote, genre, dst.) | diambil lewat IMDb id, hasil di-commit |

- 621 nomine, 98 ceremony (1927 sampai 2025), **tepat satu pemenang per ceremony**.
- Metadata diambil via `/find/{imdb_id}` lalu `/movie/{id}` - memakai IMDb id yang sudah
  ada di dataset, bukan pencarian judul, karena pencarian judul adalah titik paling rawan
  (judul pendek/ambigu, tahun rilis beda antar negara). Hasil: coverage ~100% semua dekade.
- Ceremony 98 (film 2025, dianugerahkan 2026) resmi: One Battle after Another menang, dan
  model menempatkannya di peringkat satu. Ceremony 99 belum punya daftar nomine, jadi satu-satunya
  yang tidak bisa dijawab data.

---

## 3. Fitur

Semua fitur diketahui **sebelum** pemilihan pemenang (tanpa kebocoran informasi hasil).

Dipakai:
- `runtime`, `vote_average`, `vote_count` (log1p), `popularity`
- `roi` = revenue / budget
- `is_english`, `genre_count`
- genre biner: Drama, Comedy, Romance, Crime, Thriller, Action, Adventure, History,
  War, Western, Music, Mystery, Science Fiction, Family

Dilarang (leakage): jumlah nominasi, jumlah kemenangan Oscar, string awards dari API.

**Penanganan nilai kosong:** `budget`/`revenue` bernilai 0 di TMDB berarti *tidak diketahui*
(~20% data, memusat di era lama), bukan nol asli. Nilai 0 diubah menjadi kosong lalu
diimputasi median grup (ceremony).

**Skala (penting):** tiap fitur numerik di-**z-score di dalam grup** (per ceremony), dan
fitur yang konstan dalam satu grup diberi nilai 0. Alasannya: conditional logit membandingkan
alternatif di dalam strata, dan angka absolut bergeser drastis antar dekade (inflasi anggaran,
jumlah voter TMDB naik ~100x dari 1920-an ke 2010-an). Z-score per grup membuat perbandingan
hanya soal posisi relatif antar nomine, bukan skala zaman. Lihat `data/scaler_info.txt`.

---

## 4. Model

Conditional logit (fixed-effects logit, McFadden) lewat `survival::clogit` di R.

- Satu strata = satu ceremony. Tiap strata harus punya tepat satu `winner = 1`.
- Tidak ada intercept global (kondisional pada strata).
- Model **parsimonius**: budget & revenue mentah kolinear, jadi efek finansial diwakili
  `roi`. Fitur biner yang sangat jarang (muncul di <30% strata) dibuang karena memicu
  separasi (koefisien tak hingga).

Koefisien diekspor ke `coef.csv` (`term, estimate, se, z, p`). Jembatan antara R (training)
dan Python (scoring) adalah **koefisien**, bukan model utuh - membuat scoring auditable.

Goodness-of-fit (in-sample, seluruh data): McFadden pseudo-R² **0.30** (adjusted 0.22),
concordance 0.81.

---

## 5. Evaluasi

### Metrik

Karena ini *choice model*, metriknya berbasis ranking, bukan akurasi klasifikasi biasa:

| Metrik | Arti |
|---|---|
| **Top-1** | persentase ceremony di mana pemenang asli jadi peringkat 1 model |
| **Top-3** | persentase ceremony di mana pemenang ada di 3 besar |
| **MRR** | rata-rata 1/rank pemenang (makin tinggi makin baik) |
| **Mean rank** | rata-rata posisi pemenang (makin kecil makin baik) |
| **Log loss** | kualitas probabilitas model |

Precision/recall/F1 tidak dipakai: tiap ceremony tepat satu pemenang, sehingga precision@1
= recall@1 = top-1 (redundan). ROC-AUC tidak dipakai: bukan klasifikasi biner/threshold.

### Metode split: Leave-One-Ceremony-Out (LOCO)

Untuk tiap ceremony k: model dilatih di **semua ceremony kecuali k**, lalu diuji di k.
Tidak ada satu pun film ceremony uji yang pernah dilihat model. Semua 98 ceremony resmi
jadi uji. Ini metrik out-of-sample yang jujur, sesuai prinsip proyek: hasil tidak boleh
sekadar hafalan.

Dua skema pembanding juga tersedia di `scripts/`:
- `07_evaluate.py` - satu temporal split (train <= 2000, test > 2000).
- `07_forward_chain.py` - rolling origin (latih masa lalu, uji jendela berikutnya, geser).

### Hasil (LOCO, 98 ceremony)

| Metrik | Nilai |
|---|---|
| Top-1 | 44.9% |
| Top-3 | 83.7% |
| MRR | 0.654 |
| Mean rank | 2.21 |
| Log loss | 1.402 |
| Baseline vote terbanyak | 34.7% |
| Baseline budget terbesar | 26.5% |

Per dekade tidak stabil: kuat di 1930-2000-an (top-3 80-100%), paling lemah di dekade
2010-an (top-1 sekitar 10%). Detail: `reports/09_loco.txt`, `reports/09_loco_detail.csv`.

---

## 6. Batasan (limitation)

- **Sampel kecil** (~621 film, 98 ceremony). Klaim hanya tentang peringkat antar nomine, bukan
  seluruh film dunia.
- **Akurasi bergantung era** (distribution shift). Era 1980-2010-an (film indie, upset,
  franchise) paling sulit ditebak dari anggaran/popularitas.
- **Menang atas baseline tapi tidak dominan** (44.9% vs 34.7%).
- **`coef.csv` dilatih dari seluruh data** untuk dipakai app. Angka akurasi yang dilaporkan
  selalu dari LOCO, bukan in-sample. Skor in-sample sengaja tidak diklaim sebagai hasil
  (bisa jadi gambaran bahwa model menghafal, bukan memprediksi).
- Ceremony 98 belum diumumkan; bukan bagian evaluasi.

---

## 7. Reproduksi

Semua skrip idempoten dan menulis output ke lokasi tetap. Menjalankan ulang
`scripts/01` -> `04` -> `05_train.R` -> `09_loco.py` mereproduksi `coef.csv` dan angka LOCO.
