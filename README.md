# Prediksi Harga Berlian

Aplikasi web berbasis Streamlit untuk memprediksi harga berlian (USD) dari karakteristiknya. Dibuat untuk Tugas Praktikum Modul 10 Data Mining (Model Deployment dengan Streamlit).

## Dataset
Diamonds (paket ggplot2, koleksi Rdatasets). Setelah pembersihan (hapus baris duplikat dan ukuran fisik tidak valid) tersisa 53,772 data.

Atribut yang digunakan: `carat`, `cut`, `color`, `clarity`, `depth`, `table`. Target: `price`.

## Model
Regresi linear berganda dalam satu pipeline scikit-learn:
- Ordinal encoding untuk `cut`, `color`, `clarity` (urutan dari kualitas terendah ke tertinggi)
- Transformasi logaritma pada `carat`
- StandardScaler
- LinearRegression dengan target `log(price)`, dikembalikan ke USD saat prediksi

Evaluasi pada data uji (20%, random_state=42): R² = 0.930, MAE = 463 USD, RMSE = 1,040 USD.

## Cara Menjalankan
```
pip install -r requirements.txt
streamlit run berlian_app.py
```

## Struktur File
| File | Keterangan |
|---|---|
| `berlian_app.py` | Kode aplikasi Streamlit |
| `model_berlian_pipeline.pkl` | Pipeline hasil serialisasi (joblib) |
| `requirements.txt` | Dependensi beserta versi |
| `README.md` | Deskripsi proyek |

## Catatan
Versi scikit-learn pada `requirements.txt` harus sama dengan versi saat model disimpan (1.6.1). Hasil prediksi merupakan estimasi, bukan harga pasar yang pasti.
