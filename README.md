<<<<<<< HEAD
# RailForecast v4 — Rainbow Line Dispatch Console

Paket aplikasi **Streamlit v4** bertema *Ressha Sentai ToQger / Rainbow Line Dispatch Console* beserta konfigurasi proyek dan skrip diagnostik artefak lokal.

> **Penting:** ZIP ini **sengaja tidak menyertakan** folder `models/`, `data/`, atau `assets/` kosong agar **tidak menimpa** model dan CSV hasil training `train.py` yang sudah kamu jalankan di `D:\railforecast`. Skrip referensi training juga dinamai `train_v4_reference.py` supaya `train.py` aslimu tetap aman.

## Isi Paket (8 File)
- `app.py` — Dashboard Streamlit v4 (4 tab: **Prediksi Satuan**, **Prediksi Massal**, **Perbandingan Evaluasi**, **Traffic Analytics**) dengan tema 7 warna ToQger, *Station Departure Board*, *Rainbow Pass*, lampu sinyal SVG, serta *auto-discovery* dinamis terhadap file di `models/`, `data/`, dan `assets/`.
- `check_artifacts.py` — Skrip pengecekan cepat struktur `models/`, `data/`, `assets/`, dan isi kunci `models/meta.json`.
- `train_v4_reference.py` — Skrip referensi pipeline v4 (opsional; tidak menimpa `train.py` aslimu).
- `requirements.txt` — Daftar dependensi Python (selaras Streamlit, Scikit-learn, TensorFlow, Plotly, imbalanced-learn).
- `pyproject.toml` — Metadata proyek `railforecast-uap` v4.0.0.
- `.streamlit/config.toml` — Tema gelap Rainbow Line untuk Streamlit.
- `.gitignore` — Daftar ignore Git (mencegah data mentah `Uts_Data.csv` & cache ikut ter-commit).
- `README.md` — Panduan ini.

## Cara Pakai di Windows (`D:\railforecast`)

1. **Ekstrak seluruh isi ZIP ini** langsung ke root folder proyekmu (`D:\railforecast\`), sejajar dengan folder `models/`, `data/`, dan `assets/` hasil training.
2. **Catatan perintah `train.py`:** Pastikan flag `--output-dir` selalu diberi nilai path folder tujuan (bila sebelumnya terpotong tanpa argumen), contohnya:
   ```powershell
   python train.py --input "D:\railforecast\data\Uts_Data.csv" --output-dir .
   ```
   atau:
   ```powershell
   python train.py --input "D:\railforecast\data\Uts_Data.csv" --output-dir "D:\railforecast"
   ```
3. **Cek artefak hasil training:**
   ```powershell
   python check_artifacts.py
   ```
4. **Install dependensi (jika belum lengkap):**
   ```powershell
   pip install -r requirements.txt
   ```
5. **Jalankan dashboard RailForecast v4:**
   ```powershell
   streamlit run app.py
   ```

## Tips Troubleshooting
- Jika `train.py` baru selesai berjalan saat dashboard sudah terbuka, klik tombol **🔄 Muat Ulang Artefak** di sidebar.
- Jika file model `.keras` menampilkan peringatan TensorFlow belum terinstal, model `.pkl` (RF/HGB) tetap bisa berjalan langsung sambil kamu menginstal `tensorflow`.
- Jika `app.py` menampilkan peringatan bahwa sebagian fitur di `meta.json` tidak ditemukan atau dimensi fitur disesuaikan, jalankan `python check_artifacts.py` dan cocokkan daftar kunci `meta.json` dengan helper `build_feature_dataframe()` di `app.py`.
=======
# RailForecast-Unreserved-Railway-Demand-Traffic-Analytics
RailForecast: Unreserved Railway Demand &amp; Traffic Analytics
>>>>>>> 7f356990ad41940eafbfa5b9d429bddadc538eaf
