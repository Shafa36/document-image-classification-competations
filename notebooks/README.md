# Notebook workflow

Kedua notebook di sini adalah **notebook Kaggle asli yang sudah dijalankan** (bukan template kosong), lengkap dengan output.

1. **`01_eda_training_resnet50_reference.ipynb`** — EDA lengkap (distribusi kelas, integritas gambar, dimensi, contoh gambar per kelas) + training ResNet-50 (12 epoch, input 320px). Val accuracy 0.8707.
   ⚠️ **Submission dari notebook ini dikirim setelah deadline kompetisi** (status Kaggle: *"Complete (after deadline)"*), jadi **tidak dihitung** sebagai hasil resmi. Tetap disertakan karena memuat seluruh EDA dan analisis awal yang mendasari preprocessing/model selanjutnya.

2. **`02_final_training_resnet34.ipynb`** — versi cepat: training ResNet-34 (8 epoch, input 288px), tanpa EDA ulang (dataset sama dengan notebook pertama), dibuat untuk mengejar deadline. Val accuracy 0.8685.
   ✅ **Ini submission final** (Public score 0.87285, Private score 0.87096) — hasil yang tercantum di `submission/submission.csv` dan di `reports/model_comparison.md`.

Detail lengkap perbandingan kedua eksperimen ada di `reports/model_comparison.md`.
