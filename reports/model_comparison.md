# Model Experiment Comparison

| Experiment | Architecture | Image size | Epochs | Augmentation | Learning rate | Batch size | Best validation accuracy | Public score | Private score | Status |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| E1 | ResNet-50 (pretrained ImageNet, conv1 → 1 channel) | 320 | 12 | Affine acak di GPU: rotasi ±3°, skala ±8%, geser ±4% (tanpa flip) | 6e-4 (OneCycleLR) | 64 | 0.8707 | 0.86449 | 0.87167 |
| **E2 (final)** | ResNet-34 (pretrained ImageNet, conv1 → 1 channel) | 288 | 8 | Sama seperti E1 | 8e-4 (OneCycleLR) | 64 | 0.8685 | **0.87285** | **0.87096** | ✅ Submission tepat waktu — **ini yang dipakai sebagai hasil final** |

> **Catatan penting:** Eksperimen pertama (E1, ResNet-50) tidak sempat ter-submit sebelum deadline kompetisi, sehingga statusnya "Complete (after deadline)" di Kaggle dan tidak dihitung dalam leaderboard resmi. Eksperimen kedua (E2, ResNet-34) dibuat lebih ringan dan cepat (lebih sedikit epoch, tanpa tahap EDA berat) agar bisa selesai dan ter-submit tepat waktu, dan **inilah submission final** yang dilaporkan (`submission/submission.csv`). Menariknya, meskipun val accuracy ResNet-34 sedikit lebih rendah (0.8685 vs 0.8707), Public score-nya justru lebih tinggi (0.87285 vs 0.86449) — kemungkinan karena variasi acak pada split data test atau karena model ResNet-50 sedikit overfit terhadap split validasinya sendiri.

## Konfigurasi training (E2 — model final)

- **Device**: Kaggle GPU T4
- **Epoch**: 8 (dengan bobot pretrained ImageNet berhasil dimuat)
- **Optimizer**: AdamW, weight decay 1e-2
- **Scheduler**: OneCycleLR (`pct_start=0.15`)
- **Loss**: CrossEntropyLoss dengan label smoothing 0.1
- **Mixed precision (AMP)**: aktif
- **Split**: stratified 90% train (28.802 gambar) / 10% validasi (3.201 gambar), `random_state=42`
- **Preprocessing**: grayscale 1 channel, resize 288×288, di-cache sebagai array `uint8`; cache & checkpoint disimpan di `/kaggle/temp` (bukan `/kaggle/working`) supaya penyimpanan versi Kaggle tetap ringan. 1 gambar `.tif` training gagal dibaca dan diganti halaman putih.
- Total waktu training: 12.1 menit (lebih cepat dari ResNet-50 yang +30 menit), sehingga lebih aman terhadap keterbatasan waktu/kuota GPU.

## Classification report — E2 ResNet-34 (data validasi, 3.201 gambar, FINAL)

| Kelas | Precision | Recall | F1-score |
|---|---:|---:|---:|
| advertisement | 0.8873 | 0.9005 | 0.8938 |
| budget | 0.8526 | 0.8060 | 0.8286 |
| email | 0.9950 | 0.9900 | 0.9925 |
| file_folder | 0.8711 | 0.9703 | 0.9180 |
| form | 0.6761 | 0.7164 | 0.6957 |
| handwritten | 0.9028 | 0.9606 | 0.9308 |
| invoice | 0.8646 | 0.8384 | 0.8513 |
| letter | 0.8872 | 0.8782 | 0.8827 |
| memo | 0.9479 | 0.9146 | 0.9309 |
| news_article | 0.9101 | 0.8223 | 0.8640 |
| presentation | 0.7850 | 0.8442 | 0.8136 |
| questionnaire | 0.8394 | 0.8308 | 0.8351 |
| resume | 0.9793 | 0.9310 | 0.9545 |
| scientific_publication | 0.8664 | 0.9126 | 0.8889 |
| scientific_report | 0.7637 | 0.6950 | 0.7277 |
| specification | 0.8832 | 0.8788 | 0.8810 |
| **accuracy** | | | **0.8685** |
| macro avg | 0.8695 | 0.8681 | 0.8681 |
| weighted avg | 0.8696 | 0.8685 | 0.8683 |

*(Classification report E1/ResNet-50 — referensi saja, bukan hasil final — ada di riwayat repo / `outputs/figures/confusion_matrix.png`.)*

![Training curves (E1, ResNet-50 — referensi)](../outputs/figures/training_curves.png)
![Confusion matrix (E1, ResNet-50 — referensi)](../outputs/figures/confusion_matrix.png)

> Grafik EDA (`class_distribution.png`, `image_dimension_distribution.png`, `sample_images_per_class.png`) berasal dari notebook eksplorasi awal (notebook 02) dan tetap berlaku untuk kedua eksperimen karena memakai dataset yang sama persis. Grafik *training curve* dan *confusion matrix* di atas khusus untuk E1 (ResNet-50); notebook E2 (ResNet-34) versi cepat tidak membuat plot karena EDA dan visualisasi sengaja dibuang demi mengejar waktu submission.

## Final interpretation

**Mengapa ada dua eksperimen.** Percobaan pertama (ResNet-50, EDA lengkap) ternyata baru selesai setelah deadline kompetisi karena waktu training dan debugging yang lebih panjang. Untuk mengamankan nilai, dibuat percobaan kedua yang lebih ringan (ResNet-34, 288px, 8 epoch, tanpa EDA berat) yang berhasil selesai dan ter-submit tepat waktu. **Submission final yang dilaporkan adalah hasil ResNet-34 (E2)**, bukan ResNet-50.

**Performa model final (ResNet-34).** Val accuracy 0.8685, Public score 0.87285, Private score 0.87096 — tiga angka ini berdekatan, menandakan model generalisasi dengan wajar dan tidak overfit parah terhadap data training maupun split validasinya.

**Kelas terbaik.** `email` (F1 0.9925) dan `resume` (F1 0.9545) paling mudah dikenali model, karena keduanya punya ciri layout yang sangat khas (header `To:`/`From:`/`Subject:` untuk email; struktur riwayat pekerjaan yang seragam untuk resume).

**Kelas tersulit.** `form` (F1 0.6957) dan `scientific_report` (F1 0.7277) paling lemah:
- `form` kemungkinan besar tertukar dengan `questionnaire`, karena keduanya sama-sama berisi kotak isian/checkbox dan tabel.
- `scientific_report` tertukar dengan `scientific_publication`, karena keduanya dokumen teknis padat teks dua kolom dengan struktur mirip (judul, abstrak, bagian bernomor).

**Keterbatasan.**
- Dua arsitektur dibandingkan (ResNet-50 vs ResNet-34), tapi perbandingannya tidak sepenuhnya adil karena beda resolusi input (320 vs 288) dan jumlah epoch (12 vs 8) — perbedaan ini didorong oleh kebutuhan mengejar waktu, bukan murni eksperimen terkontrol.
- Resolusi input (288–320px) cukup untuk menangkap tata letak, tapi kemungkinan tidak cukup untuk membaca teks kecil secara detail, sehingga model lebih mengandalkan struktur visual daripada isi tulisan.
- Tidak ada grafik training curve/confusion matrix khusus untuk model final (ResNet-34) karena notebook versi cepatnya tidak membuat plot.

**Ide pengembangan lanjutan:** menambah epoch pada ResNet-34 dengan resolusi lebih tinggi, ensembling ResNet-34 + ResNet-50, atau menambah OCR sebagai fitur tambahan khusus untuk memisahkan `form` vs `questionnaire` dan `scientific_report` vs `scientific_publication`.
