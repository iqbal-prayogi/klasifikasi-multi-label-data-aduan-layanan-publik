# Klasifikasi Multi-Label Aduan Layanan Publik Berbasis IndoBERTweet, True Stacking, dan Pseudo-Labeling

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20T4%20GPU-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-IndoBERTweet-FFD21E?logo=huggingface&logoColor=black)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-True%20Stacking-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-2E7D32)
![Competition](https://img.shields.io/badge/ACTION%202026-Tim%20GapengenUAS-6D28D9)

Repositori ini berisi implementasi lengkap *pipeline* pemrosesan bahasa alami (*Natural Language Processing*) dan pembelajaran mesin milik **Tim GapengenUAS** untuk kompetisi **ACTION 2026**. Proyek ini menyelesaikan permasalahan **klasifikasi teks multi-label** aduan masyarakat pada komentar media sosial Indonesia ke dalam **9 pilar layanan publik** melalui integrasi fitur leksikal berdimensi tinggi, *fine-tuning* model Transformer bahasa Indonesia (**IndoBERTweet**), pembelajaran tingkat kedua (**True Stacking Hybrid Meta-Learner**), serta adaptasi domain semi-terawasi (**Pseudo-Labeling**).

---

## Daftar Isi

- [1. Ringkasan Permasalahan & Tantangan Data](#1-ringkasan-permasalahan--tantangan-data)
- [2. Deskripsi Dataset & 9 Pilar Layanan Publik](#2-deskripsi-dataset--9-pilar-layanan-publik)
- [3. Arsitektur Pipeline & Metodologi](#3-arsitektur-pipeline--metodologi)
- [4. Hasil Eksperimen & Evaluasi Model](#4-hasil-eksperimen--evaluasi-model)
- [5. Analisis Distribusi Prediksi Data Uji (`submission.csv`)](#5-analisis-distribusi-prediksi-data-uji-submissioncsv)
- [6. Struktur Direktori Repositori](#6-struktur-direktori-repositori)
- [7. Panduan Reproduksi & Eksekusi](#7-panduan-reproduksi--eksekusi)

---

## 1. Ringkasan Permasalahan & Tantangan Data

Komentar publik pada unggahan berita maupun akun instansi pemerintah di media sosial memiliki empat tantangan teknis utama dalam pemodelan klasifikasi otomatis:

1. **Ketergantungan Konteks Unggahan Induk (*Caption Dependency*):** Banyak komentar masyarakat ditulis sangat singkat atau implisit (contoh: *"Sudah 3 bulan belum diperbaiki juga min"*), sehingga kategori layanannya hanya dapat diidentifikasi secara akurat apabila dipasangkan dengan teks unggahan induk (`judul_bersih`).
2. **Sifat Multi-Label & Irisan Lintas Sektor:** Satu komentar dapat memuat keluhan yang berkaitan dengan lebih dari satu pilar layanan secara bersamaan (misalnya parkir liar yang memicu kemacetan lalu lintas, atau bantuan pendidikan bagi keluarga kurang mampu).
3. **Ragam Bahasa Informal & Singkatan Daerah:** Teks didominasi bahasa percakapan media sosial, ejaan tidak baku, serta singkatan instansi maupun program pemerintah (`BPJS`, `KIP`, `PKH`, `PJU`, `PPDB`, `ETLE`, `Dukcapil`).
4. **Ketidakseimbangan Kelas (*Class Imbalance*):** Proporsi komentar relevan (`1`) pada tiap pilar jauh lebih kecil dibandingkan kelas tidak relevan (`0`), sehingga memerlukan metrik evaluasi komprehensif (`Macro-F1`, `Micro-F1`, `Exact Match Accuracy`, `Hamming Accuracy`) serta kalibrasi ambang batas (*threshold*) spesifik per pilar.

---

## 2. Deskripsi Dataset & 9 Pilar Layanan Publik

| Komponen Dataset | Spesifikasi |
| :--- | :--- |
| **Data Latih (`train.csv`)** | **23.297** komentar berlabel 9 pilar layanan publik |
| **Data Uji (`test.csv`)** | **34.687** komentar tanpa label |
| **Kolom Teks Utama** | `teks_bersih` (teks komentar) dan `judul_bersih` (teks unggahan induk/*caption*) |
| **Format Target** | Multi-label biner (`1` = Relevan, `0` = Tidak Relevan) pada 9 kolom pilar |

### Cakupan 9 Pilar Layanan Publik & Kamus Leksikon Domain (`LEX`)

| No | Nama Pilar | Cakupan Isu & Kata Kunci Domain |
| :---: | :--- | :--- |
| 1 | `Infrastruktur` | Jalan rusak/berlubang, jembatan, drainase, gedung/atap roboh, listrik PLN, air bersih PDAM, irigasi, trotoar, lampu jalan (PJU), longsor, tanggul |
| 2 | `Kesehatan` | Rumah sakit (RSUD), puskesmas, dokter, perawat, pasien, BPJS/JKN, IGD, DBD, vaksin, stunting, gizi, posyandu, ambulans, apotek |
| 3 | `Administrasi_Perizinan` | KTP/e-KTP, Kartu Keluarga, Dukcapil, akta, paspor, layanan MPP/PTSP, antrean berkas, KUA, sertifikat BPN, Samsat, IMB/PBG, NIB/OSS, pajak/PBB, SIM/STNK |
| 4 | `Lingkungan_Kebersihan` | Sampah, TPA/TPS, limbah, polusi udara/asap, banjir, genangan, sungai/kali, got/selokan tersumbat, bau, DLH, daur ulang, kebakaran |
| 5 | `Ketertiban_Umum` | Parkir liar, juru parkir/pak ogah, PKL, Satpol PP, tawuran, razia/penertiban, ormas, preman, pengamen, balap liar, knalpot bising, miras |
| 6 | `Transportasi_LaluLintas` | Transjakarta, halte, KRL, MRT, LRT, angkot, ojol, kemacetan, tilang/ETLE, kecelakaan, lampu merah, tol, terminal, stasiun, Dishub, jalur sepeda |
| 7 | `Sosial_Bantuan` | Bansos, BLT, PKH, sembako, DTKS/DTSEN, subsidi beras, KIP, santunan lansia/disabilitas/yatim, Dinsos/Kemensos, bedah rumah (rutilahu), Prakerja |
| 8 | `Keamanan_Kriminalitas` | Begal, pencurian/curanmor, perampokan, pembunuhan, penipuan, narkoba, jambret/copet, penganiayaan, pelecehan, senjata tajam, Polres/Polsek, judol |
| 9 | `Pendidikan` | Sekolah (SD/SMP/SMA/SMK/Madrasah/Pesantren), guru/honorer, siswa/santri, kampus/mahasiswa, PPDB/SPMB, SPP/UKT, beasiswa, kurikulum, ijazah |

---

## 3. Arsitektur Pipeline & Metodologi

```mermaid
flowchart TD
    A["1. Dataset & Prapemrosesan<br/>Train: 23.297 | Test: 34.687<br/>Pasangan (teks_bersih, judul_bersih)"] --> B["2. Validasi 5-Fold GroupKFold<br/>Grouping berdasarkan judul_bersih<br/>(Anti Data Leakage)"]
    B --> C["3. Rekayasa Fitur Leksikal & Konteks<br/>TF-IDF 210k fitur + Leksikon 9 Pilar + Agregasi Caption"]
    C --> D1["Base Model A<br/>TF-IDF + Logistic Regression<br/>Macro-F1: 0.5450"]
    C --> D2["Base Model B<br/>TF-IDF (SVD 200) + LightGBM<br/>Macro-F1: 0.5926"]
    C --> D3["Base Model C<br/>IndoBERTweet (T4 GPU)<br/>Macro-F1: 0.8202"]
    D1 & D2 & D3 --> E["4. True Stacking Hybrid Meta-Learner (144 Fitur OOF)<br/>Logistic Regression + HistGradientBoosting + LightGBM<br/>Macro-F1: 0.8344 (Single Meta-LR: 0.8368)"]
    E --> F["5. Semi-Supervised Pseudo-Labeling<br/>17.846 sampel uji berkeyakinan tinggi (p >= 0.88 / <= 0.12)<br/>Macro-F1 Final: 0.8448 | Micro-F1: 0.8481"]
    F --> G["6. Kalibrasi Threshold per Pilar & submission.csv<br/>Exact Match Acc: 0.7298 | Hamming Acc: 0.9664"]
```

### A. Validasi Silang Bebas Kebocoran Data (`5-Fold GroupKFold`)
Pembagian data latih menjadi 5 lipatan dilakukan menggunakan **`GroupKFold(n_splits=5)`** dengan `judul_bersih` sebagai kunci pengelompokan (*grouping*). Seluruh komentar pada unggahan induk yang sama ditempatkan dalam satu *fold* yang sama sehingga evaluasi *Out-of-Fold* (OOF) bebas dari *data leakage* dan merepresentasikan performa generalisasi pada unggahan baru.

### B. Rekayasa Fitur Leksikal & Kontekstual (`144` Fitur Meta)
1. **Matriks TF-IDF Berdimensi Tinggi (`210.000` fitur *sparse*):**
   - `teks_bersih` *word n-gram* `(1, 2)` (`max_features=100.000`)
   - `teks_bersih` *character word-boundary n-gram* `char_wb (2, 5)` (`max_features=80.000`)
   - `judul_bersih` *word n-gram* `(1, 2)` berbobot `0.4` (`max_features=30.000`)
2. **Fitur Leksikon & Agregasi Konteks Unggahan (`90` fitur dasar):**
   - Probabilitas prediksi komentar individual, rata-rata probabilitas komentar dalam grup unggahan induk yang sama (`rata_caption`), frekuensi pencocokan *regex* leksikon pada judul (`log1p(Hj)`), proporsi leksikon komentar per unggahan, serta 45 fitur rasio relatif dan peringkat antarpilar.
3. **Integrasi Sinyal Multi-Model (`144` fitur meta total):**
   - Menggabungkan 90 fitur dasar dengan probabilitas individual, rata-rata per *caption*, dan rasio relatif dari **LightGBM** (`27` fitur) serta **IndoBERTweet** (`27` fitur).

### C. Diversitas Model Dasar (Level 0)
- **Base Model 1 — TF-IDF + Logistic Regression:** Pengklasifikasi linear dengan regularisasi $L_2$ (`C=3`, `class_weight='balanced'`, `solver='liblinear'`) yang terkalibrasi baik pada ruang vektor *sparse* 210.000 dimensi.
- **Base Model 2 — TF-IDF + LightGBM:** Memanfaatkan kompresi **`TruncatedSVD(n_components=200)`** untuk menjaga efisiensi memori RAM sekaligus menangkap interaksi non-linear antarfitur laten teks.
- **Base Model 3 — IndoBERTweet (`indolem/indobertweet-base-uncased`):** Model Transformer pra-latih pada korpus media sosial berbahasa Indonesia yang di-*fine-tune* menggunakan **NVIDIA T4 GPU** (`MAX_LEN=128`, `BATCH_SIZE=32`, `EPOCHS=2`, `LR=4e-5`, *mixed precision FP16*, dan *attention-masked mean pooling*) pada pasangan input `(teks_bersih, judul_bersih)`.

### D. True Stacking Hybrid Meta-Learner (Level 1) & Pseudo-Labeling
- **True Stacking Hybrid:** Berbeda dengan *Soft Voting* yang hanya merata-ratakan probabilitas secara statis dengan bobot seragam, *True Stacking* melatih ulang tiga *meta-learner*—**Logistic Regression (`C=0.3`)**, **HistGradientBoosting**, dan **LightGBM**—di atas 144 fitur OOF pada pembagian *fold* yang sama untuk mempelajari bobot kombinasi optimal secara otomatis.
- **Semi-Supervised Pseudo-Labeling & Threshold Tuning:** Sebanyak **17.846** dari **34.687** sampel data uji berkeyakinan sangat tinggi ($p \ge 0,88$ atau $p \le 0,12$) ditambahkan sebagai data latih semi-terawasi untuk mengadaptasikan kosakata distribusi data uji, dilanjutkan pencarian *threshold* optimal spesifik per pilar secara *out-of-fold*.

---

## 4. Hasil Eksperimen & Evaluasi Model

![Perbandingan Model dan Heatmap 8 Metrik Evaluasi](assets/02_perbandingan_model.png)

### Tabel 1. Perbandingan Lengkap 10 Tahapan Pemodelan (5-Fold GroupKFold OOF)

| Model / Tahap | Macro-F1 | Micro-F1 | Macro-Precision | Micro-Precision | Macro-Recall | Micro-Recall | Exact Match Acc | Hamming Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Base Model: TF-IDF + Logistic Regression | 0.5450 | 0.5598 | 0.6137 | 0.6274 | 0.4924 | 0.5053 | 0.3936 | 0.9132 |
| 2. Base Model: TF-IDF + LightGBM | 0.5926 | 0.6086 | 0.6492 | 0.6451 | 0.5575 | 0.5759 | 0.4644 | 0.9191 |
| 3. Base Model: IndoBERTweet (GPU) | 0.8202 | 0.8254 | 0.8056 | 0.8048 | 0.8391 | 0.8470 | 0.6863 | 0.9609 |
| 4. Soft Voting (Rata-rata Base Models) | 0.8072 | 0.8095 | 0.8004 | 0.7921 | 0.8199 | 0.8277 | 0.6587 | 0.9575 |
| 5. Soft Voting + Agregasi Caption | 0.8212 | 0.8282 | 0.8236 | 0.8193 | 0.8321 | 0.8374 | 0.6954 | 0.9621 |
| 6. True Stacking (Meta-Learner: Logistic Regression) | 0.8368 | 0.8417 | 0.8276 | 0.8267 | 0.8503 | 0.8573 | 0.7226 | 0.9648 |
| 7. True Stacking (Meta-Learner: HistGradientBoosting) | 0.8131 | 0.8139 | 0.7975 | 0.7906 | 0.8361 | 0.8385 | 0.6637 | 0.9581 |
| 8. True Stacking (Meta-Learner: LightGBM) | 0.8206 | 0.8228 | 0.7997 | 0.7963 | 0.8468 | 0.8511 | 0.6794 | 0.9600 |
| 9. True Stacking Hybrid (LR + HGB + LGBM) | 0.8344 | 0.8389 | 0.8179 | 0.8183 | 0.8550 | 0.8605 | 0.7073 | 0.9639 |
| **10. True Stacking Hybrid + Pseudo-Labeling (Final)** | **0.8448** | **0.8481** | **0.8349** | **0.8369** | **0.8580** | **0.8595** | **0.7298** | **0.9664** |

#### Ringkasan Temuan Evaluasi:
- **Kontribusi Konteks Semantik IndoBERTweet:** Pemrosesan pasangan `(teks_bersih, judul_bersih)` meningkatkan `Macro-F1` dari `0.5450` (TF-IDF + LR) dan `0.5926` (TF-IDF + LightGBM) menjadi `0.8202`.
- **Keunggulan True Stacking atas Soft Voting:** *Soft Voting* sederhana (Tahap 4) justru menurunkan `Macro-F1` menjadi `0.8072` akibat pembobotan seragam yang menarik turun prediksi IndoBERTweet. *True Stacking* (Tahap 6 & 9) melatih ulang *meta-learner* di atas 144 fitur OOF dan konteks *caption*, sehingga meningkatkan `Macro-F1` ke `0.8368` dan `Exact Match Accuracy` ke `0.7226`.
- **Performa Puncak Model Final:** Tahap akhir **True Stacking Hybrid + Pseudo-Labeling** mencatat skor tertinggi di seluruh metrik dengan **Macro-F1 = 0.8448** (`+0.2998` poin atau `+55,0%` di atas *baseline*), **Micro-F1 = 0.8481**, **Exact Match Accuracy = 0.7298**, dan **Hamming Accuracy = 0.9664**.

---

![Evaluasi Rinci per Pilar dan Kalibrasi Threshold](assets/03_evaluasi_per_pilar.png)

### Tabel 2. Rincian Performa Model Final per Pilar Layanan Publik

| Pilar Layanan Publik | Threshold Optimal | Binary Macro-F1 | F1 (Kelas Relevan) | Precision (Relevan) | Recall (Relevan) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Infrastruktur` | 0.632 | 0.8509 | 0.7358 | 0.7799 | 0.6964 |
| `Kesehatan` | 0.240 | 0.9656 | 0.9387 | 0.9557 | 0.9223 |
| `Administrasi_Perizinan` | 0.320 | 0.9013 | 0.8165 | 0.8370 | 0.7969 |
| `Lingkungan_Kebersihan` | 0.228 | 0.9160 | 0.8481 | 0.7690 | 0.9453 |
| `Ketertiban_Umum` | 0.444 | 0.9468 | 0.9085 | 0.8902 | 0.9276 |
| `Transportasi_LaluLintas` | 0.308 | 0.8878 | 0.7979 | 0.7658 | 0.8329 |
| `Sosial_Bantuan` | 0.352 | 0.9665 | 0.9412 | 0.9414 | 0.9411 |
| `Keamanan_Kriminalitas` | 0.548 | 0.8942 | 0.8135 | 0.8008 | 0.8267 |
| `Pendidikan` | 0.232 | 0.8870 | 0.8025 | 0.7741 | 0.8332 |
| **Rata-rata Seluruh Pilar** | **0.3671** | **0.9129** | **0.8447** | **0.8349** | **0.8580** |

---

## 5. Analisis Distribusi Prediksi Data Uji (`submission.csv`)

![Distribusi Prediksi Data Uji dan Co-Occurrence Pilar](assets/04_distribusi_prediksi_uji%20(1).png)

Hasil inferensi model final pada **34.687 komentar data uji** menunjukkan sebaran label yang proporsional:

- **Volume Prediksi Relevan (`1`) per Pilar:**
  - `Pendidikan`: **4.920** (`14,18%`) | `Ketertiban_Umum`: **4.757** (`13,71%`) | `Kesehatan`: **4.403** (`12,69%`)
  - `Transportasi_LaluLintas`: **4.220** (`12,17%`) | `Sosial_Bantuan`: **4.080** (`11,76%`) | `Keamanan_Kriminalitas`: **3.797** (`10,95%`)
  - `Lingkungan_Kebersihan`: **3.680** (`10,61%`) | `Infrastruktur`: **3.640** (`10,49%`) | `Administrasi_Perizinan`: **2.652** (`7,65%`)
- **Kardinalitas Multi-Label per Komentar:**
  - **1 label relevan:** `31.822` komentar (**91,74%**)
  - **$\ge 2$ label relevan (multi-label):** `2.102` komentar (**6,06%**, terdiri dari `1.980` komentar 2 label, `121` komentar 3 label, dan `1` komentar 4 label)
  - **0 label relevan:** `763` komentar (**2,20%**)
  - **Rata-rata label aktif per komentar:** **1,0421**
- **Pasangan Pilar Paling Sering Muncul Bersamaan (*Co-Occurrence*):**
  1. `Ketertiban_Umum + Transportasi_LaluLintas` (**733 komentar** — keluhan parkir liar & PKL yang memicu kemacetan)
  2. `Sosial_Bantuan + Pendidikan` (**413 komentar** — aduan bantuan KIP, beasiswa, & biaya sekolah)
  3. `Infrastruktur + Transportasi_LaluLintas` (**234 komentar** — jalan berlubang & proyek perbaikan jalan)
  4. `Kesehatan + Sosial_Bantuan` (**169 komentar** — subsidi BPJS PBI & bantuan gizi/stunting)

---

## 6. Struktur Direktori Repositori

```text
├── ACTION2026_DataMining_GapengenUAS_Notebook.ipynb   # Notebook utama end-to-end pipeline
├── laporan_proyek_action2026.pdf                      # Laporan ilmiah proyek
├── assets/
│   ├── 02_perbandingan_model.png                      # Grafik progres & heatmap 8 metrik evaluasi
│   ├── 03_evaluasi_per_pilar.png                      # Performa per pilar & kalibrasi threshold
│   └── 04_distribusi_prediksi_uji.png                 # Distribusi prediksi uji & co-occurrence
├── results/
│   ├── rekap_evaluasi_model.csv                       # Rekap metrik 10 tahapan pemodelan
│   ├── rekap_evaluasi_pilar.csv                       # Rincian threshold & metrik 9 pilar
│   └── submission.csv                                 # Prediksi final 34.687 data uji
└── README.md                                          # Dokumentasi utama repositori
```

---

## 7. Panduan Reproduksi & Eksekusi

1. **Siapkan Lingkungan Google Colab (GPU):**
   - Buka `ACTION2026_DataMining_GapengenUAS_Notebook.ipynb` di Google Colab.
   - Aktifkan akselerator GPU melalui **Runtime > Change runtime type > T4 GPU**.
2. **Instalasi Dependensi (jika dijalankan secara lokal):**
   ```bash
   pip install numpy pandas scikit-learn scipy lightgbm torch transformers matplotlib seaborn
   ```
3. **Urutan Eksekusi Pipeline:**
   - **Tahap 1:** Pemuatan dataset (`train.csv`, `test.csv`, `sample_submission.csv`), pembersihan teks, validasi `5-Fold GroupKFold`, ekstraksi TF-IDF 210.000 fitur, dan pelatihan Base Model 1 (`Logistic Regression`).
   - **Tahap 2:** Ekstraksi kamus leksikon domain (`LEX`) 9 pilar dan agregasi konteks unggahan induk (`fitur_caption`).
   - **Tahap 3:** *Fine-tuning* Base Model 3 (`indolem/indobertweet-base-uncased`) pada GPU T4 dengan penyimpanan otomatis *checkpoint* per *fold*.
   - **Tahap 4:** Reduksi dimensi `TruncatedSVD(200)` untuk pelatihan Base Model 2 (`LightGBM`), pembentukan 144 fitur meta, pelatihan *True Stacking Hybrid Meta-Learner* (`LR + HGB + LGBM`), dan *Pseudo-Labeling*.
   - **Tahap 5:** Evaluasi menyeluruh 8 metrik OOF, kalibrasi *threshold* per pilar, serta ekspor `rekap_evaluasi_model.csv`, `rekap_evaluasi_pilar.csv`, dan `submission.csv`.
