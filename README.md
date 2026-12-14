# Mayora | Saham & Prediksi

Dashboard saham Mayora (MYOR) dengan ringkasan harga, kisaran perkiraan, dan gejolak harga.

## Jalankan di komputer lokal

1. Jalankan `Analisis.R` di RStudio untuk memperbarui file hasil analisis.
2. Pasang paket Python dari `requirements.txt`.
3. Jalankan aplikasi:

   ```powershell
   python -m streamlit run app.py
   ```

Dashboard hanya membaca hasil yang diekspor oleh `Analisis.R`; perhitungan analisis tidak dilakukan di `app.py`.

## Deploy ke Streamlit Community Cloud

- Pilih repository ini dan branch `main`.
- Atur main file path ke `app.py`.
- Gunakan `requirements.txt` untuk dependensi Python.

File CSV hasil R disertakan agar dashboard dapat berjalan tanpa memasang R di lingkungan Streamlit.
