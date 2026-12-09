# Klasifikasi Kematangan Buah (Apel, Pisang, dan Mangga)

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan tingkat kematangan buah **Apel**, **Pisang**, dan **Mangga** ke dalam 9 kelas (`unripe`, `ripe`, `overripe`) menggunakan ekstraksi fitur warna (HSV & RGB), tekstur (GLCM & LBP), reduksi dimensi PCA, serta model Support Vector Machine (SVM).

## Struktur Proyek

```text
.
├── .streamlit/
│   └── config.toml          # Tema visual Streamlit
├── assets/
│   └── hero_fruits.jpg      # Gambar referensi hero banner
├── models/
│   ├── metadata.json        # Daftar 9 kelas dan 25 urutan fitur
│   ├── model_svm.pkl        # Pipeline sklearn (StandardScaler -> PCA -> SVC)
│   ├── pca.pkl              # PCA standalone (referensi)
│   └── scaler.pkl           # StandardScaler standalone (referensi)
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py
│   └── predictor.py
├── app.py                   # Aplikasi utama Streamlit
└── requirements.txt
```

## Menjalankan Secara Lokal

```powershell
# Aktifkan virtual environment
.\.venv\Scripts\Activate.ps1

# Jalankan aplikasi Streamlit
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Unggah seluruh isi folder proyek ini ke repositori GitHub (pastikan folder `models/` dan `assets/` ikut terunggah, sedangkan `.venv/` diabaikan oleh `.gitignore`).
2. Buka [share.streamlit.io](https://share.streamlit.io/), pilih repositori Anda, cabang utama (`main`), dan isi **Main file path** dengan `app.py`.
3. Klik **Deploy** — Streamlit Cloud akan otomatis menginstal dependensi dari `requirements.txt` (termasuk `scikit-learn==1.6.1` dan `opencv-python-headless`).
