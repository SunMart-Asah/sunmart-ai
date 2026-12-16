# Status Restock dan Peringatan (Flags) Sun Mart

## Arti Status Rekomendasi Restock
1. **Kritis**: stok barang saat ini `<= 0`, atau perkiraan sisa hari stok (`days_left`) lebih kecil atau sama dengan `lead_time_days` (default 2 hari). Artinya stok berisiko habis sebelum kiriman supplier berikutnya datang, sehingga harus diprioritaskan paling atas.
2. **Segera restock**: stok barang masih cukup melewati lead time, tetapi sudah berada di bawah atau sama dengan `reorder_point` (atau di bawah stok minimum untuk Tier B). Sebaiknya barang ini masuk daftar belanja periode berikutnya.
3. **Aman**: stok masih berada di atas `reorder_point` (atau masih mencukupi batas minimum Tier B). Untuk barang Tier C atau barang yang tidak laku minimal 30 hari dengan stok > 0, statusnya juga Aman dengan saran beli `0`.
4. **Cek manual**: khusus barang Tier C (riwayat penjualan terlalu sedikit) atau barang tidak laku `>= 30` hari yang stoknya `<= 0`. Sistem tidak menyarankan pembelian otomatis dan meminta admin mengecek fisik rak/gudang secara manual.

## Arti Peringatan (Flags) dan Warning
- **stock_unreliable**: muncul bila `current_stock < 0` (stok minus di sistem) atau status keandalan stok adalah `"Perlu diverifikasi"`. Artinya data stok komputer dan fisik diduga selisih; pengguna disarankan melakukan **stock opname** terlebih dahulu sebelum mengandalkan angka usulan beli.
- **rough_estimate_tier_b**: menandakan produk masuk Tier B sehingga angka `target_stock` memakai patokan kasar rata-rata penjualan 2 minggu (`ceil(qty_56 / 4)`), bukan hasil ramalan model machine learning.
- **manual_check**: menandakan produk Tier C atau tidak laku >= 30 hari yang stoknya habis/minus dan wajib dicek manual.
- **fallback_max_weekly / missing_qty_56 / missing_forecast_7d / missing_demand_class_fallback**: flag cadangan jika ada field input dari backend yang kosong saat pemanggilan `/restock`.
- **is_forecast_outdated & warning (di level atas response)**: muncul jika selisih hari antara tanggal pengecekan stok (`as_of_date`) dan tanggal forecast (`origin_date`) lebih dari 7 hari (`stale_forecast_days`). Artinya data ramalan yang dipakai sudah lama dan sebaiknya jalankan pembaruan forecast bila ada transaksi terbaru.
