# Jenis Permintaan (Demand Class) dan Rumus Restock

## Empat Jenis Permintaan (Syntetos-Boylan)
Setiap produk diklasifikasikan dari jarak antar hari terjual (`ADI`) dan variasi jumlah pembelian (`CV2`):
- **smooth**: sering laku hampir setiap hari dengan jumlah pembelian yang relatif stabil. Kesalahan prediksi model paling rendah pada kelompok ini.
- **erratic**: sering laku, tetapi jumlah pembelian naik-turun tajam (misalnya karena pembeli grosir atau borongan mendadak). Membutuhkan stok pengaman (`safety_stock`) yang lebih tebal.
- **intermittent**: jarak antar hari laku cukup renggang (sering hari kosong), tetapi sekali laku jumlahnya relatif seragam.
- **lumpy**: jarak antar hari laku jarang sekaligus jumlahnya berubah-ubah sangat tajam. Kelompok ini paling sulit diprediksi tepat, sehingga membutuhkan cadangan pengaman yang menyesuaikan kuantil galatnya.

## Cara Membaca Angka dan Parameter Restock
- **Satuan keluaran**: semua angka prediksi dan `suggested_order` dihitung dalam **satuan terkecil** (`QTY x KONVERSI`, misalnya pcs/bungkus/botol). Konversi ke dus/karton disesuaikan oleh toko saat memesan.
- **lead_time_days (default 2 hari)**: asumsi lama waktu tunggu sejak pesan ke supplier sampai barang tiba di toko. Nilai ini bisa diubah di pengaturan aplikasi sesuai kesepakatan PIC Sun Mart.
- **review_period_days (default 7 hari)**: jarak antar jadwal pengecekan dan pemesanan stok (mingguan). Total periode cakupan adalah `lead_time_days + review_period_days` (default 9 hari).
- **daily_rate dan days_left**: `daily_rate = forecast_7d / 7`, dan `days_left = current_stock / daily_rate`.
- **safety_stock**: stok cadangan pengaman. Pada mode default `service_level` (`0.8`, `0.9`, atau `0.95`), cadangan dihitung per `demand_class` menggunakan campuran 50:50 kuantil galat relatif dan absolut dari data validasi. Pada mode `percent`, cadangan dihitung tetap sebesar `safety_percent x forecast_7d` (default 20%).
- **reorder_point dan target_stock**: `reorder_point = daily_rate x lead_time_days + safety_stock`; `target_stock = daily_rate x coverage_days + safety_stock`; dan `suggested_order = max(0, ceil(target_stock - current_stock))`.
