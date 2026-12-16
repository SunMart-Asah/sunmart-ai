# Tier Produk dan Status Forecast 7 Hari

## Pembagian Tier SKU (Jendela 56 Hari)
Sistem mengelompokkan produk berdasarkan jumlah hari di mana produk tersebut laku terjual dalam 56 hari terakhir (`sold_days_56`):
- **Tier A (`>= 10` hari terjual dalam 56 hari)**: produk rutin/laris. Hanya Tier A yang mendapatkan angka prediksi 7 hari (`forecast_7d`) dari model XGBoost Tweedie.
- **Tier B (`4` sampai `9` hari terjual dalam 56 hari)**: produk dengan penjualan jarang-jarang. Tidak memakai angka prediksi ML (`forecast_7d = null`); di tahap restock memakai patokan rata-rata 2 minggu (`ceil(qty_56 / 4)`).
- **Tier C (`< 4` hari terjual dalam 56 hari)**: produk sangat jarang laku atau baru. Tidak diramal (`forecast_7d = null`) dan saran belinya selalu `0` (`Cek manual` jika stok kosong).

## Arti Status Hasil Forecast
- **ok**: produk Tier A yang aktif (masih terjual dalam 30 hari terakhir) dan memiliki nilai `forecast_7d`.
- **tidak_menentu**: produk Tier B yang masih aktif dalam 30 hari terakhir, tetapi terlalu jarang laku untuk diramal presisi (`forecast_7d = null`).
- **tidak_laku_30_hari**: produk Tier A atau B yang tidak mengalami penjualan sama sekali selama `>= 30` hari terakhir. `forecast_7d` diset `null` agar sistem tidak menyarankan belanja barang yang sedang mati penjualannya.
- **riwayat_kurang**: produk Tier C atau kondisi ketika riwayat transaksi toko kurang dari 56 hari (`history_days < 56`).
