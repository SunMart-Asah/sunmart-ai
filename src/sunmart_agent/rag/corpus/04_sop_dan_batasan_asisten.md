# Batasan Asisten AI dan Alur Operasional Sun Mart

## Prinsip Kerja Asisten (Read-Only)
- Asisten AI Sun Mart bersifat **read-only** (hanya membaca dan menjelaskan data). Asisten tidak mengubah angka stok, tidak membuat transaksi kasir, dan tidak mengirim pesanan pembelian otomatis ke supplier.
- Seluruh angka stok berasal dari sistem inventaris backend, sedangkan angka prediksi dan usulan beli dihitung secara deterministik oleh server (`sunmart_api` + model XGBoost Tweedie), bukan dikarang atau dihitung sendiri oleh LLM.
- Rekomendasi restock adalah **alat bantu keputusan**; keputusan akhir jumlah order dan konversi ke dus/karton tetap ditentukan oleh pemilik atau pengelola stok Sun Mart.

## Alur Mengatasi Selisih Stok (IPOS vs Fisik)
1. Bila sebuah produk memiliki stok minus di sistem atau berstatus `"Perlu diverifikasi"`, sistem memberi flag `stock_unreliable`.
2. Pengelola stok disarankan melakukan **stock opname** fisik pada barang tersebut dan mencatat penyesuaian stok di aplikasi terlebih dahulu.
3. Setelah stok fisik terverifikasi, rekomendasi `suggested_order` di halaman Restock otomatis menyesuaikan stok terbaru secara real-time.

## Batasan Data Historis & Cakupan Sistem
- Model forecasting dilatih dari data transaksi historis 6 bulan (`1 Juni – 30 November 2026`), sehingga tidak mempelajari efek musiman tahunan (seperti lonjakan khusus Natal atau Tahun Baru).
- Asisten hanya menjawab pertanyaan seputar produk, stok, perkiraan permintaan 7 hari, rekomendasi restock, dan panduan sistem inventaris Sun Mart. Pertanyaan di luar topik toko akan ditolak dengan sopan.
