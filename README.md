# Sun Mart AI — Demand Forecasting, Rekomendasi Restock, & Asisten LLM (Tim A26-CS145)

Sistem kecerdasan buatan untuk membantu operasional UMKM **Sun Mart** (retail/minimarket):
1. **Perkiraan Permintaan 7 Hari (`POST /forecast`, `GET /forecast`, `POST /forecast/sync`)** per SKU dari riwayat penjualan 56 hari terakhir (`XGBoost Tweedie`), lengkap dengan penarikan otomatis dari backend Full-Stack (`/api/ml/products`, `/api/ml/sales`) dan *scheduler* mingguan/harian WIB.
2. **Rekomendasi Prioritas Restock & Export Excel (`POST /restock`, `GET /restock/export`)** deterministik dalam satuan terkecil (`Kritis`, `Segera restock`, `Aman`, `Cek manual`) dengan *safety stock* per *demand class* (`smooth`, `erratic`, `intermittent`, `lumpy`) serta ekspor laporan `.xlsx` 2 sheet (`Restock Prioritas` & `Forecast 7 Hari`).
3. **Asisten AI Multi-Channel + RAG + Telegram (`POST /chat`, `/chat/history`, `POST /telegram/webhook`, `/telegram/users`)** memakai **Gemini API** (`gemini-3.6-flash`), 5 tool pengguna + 3 tool admin Telegram, **Supabase `pgvector`** (`gemini-embedding-001`, 768 dimensi), serta manajemen role staf/admin berbasis database (`public.telegram_users`) dan pengiriman file Excel langsung ke Telegram (`sendDocument`).

> **Batasan sistem:** Rekomendasi restock bersifat alat bantu keputusan (*read-only* terhadap transaksi kasir dan stok gudang; tidak memotong stok atau membuat PO otomatis ke supplier). Akses mutasi di Telegram hanya terbatas pada penjadwalan auto-forecast dan manajemen hak akses user Telegram oleh admin terdaftar.

---

## 1. Permasalahan & Pengguna Sasaran
- **Pengguna sasaran:** pemilik toko, pengelola stok, dan admin inventaris Sun Mart.
- **Masalah utama:** selisih catatan stok sistem IPOS vs fisik gudang (termasuk kasus stok minus) membuat prioritas belanja ulang tidak optimal.
- **Alur sebelum solusi AI:** pengecekan stok manual mengandalkan ingatan/buku tulis dan catatan penjualan tanpa perkiraan permintaan minggu depan per produk.

---

## 2. Sumber Data, Preprocessing, & Penanganan Ketidakseimbangan Kelas
- **Sumber data:** data transaksi nyata Sun Mart `1 Jun – 30 Nov 2026` (`183 hari`, `127.985` baris penjualan, `9.623` SKU) yang diekspor dari IPOS tanpa kolom pelanggan (`KODEPELANGGAN`/`NAMAPELANGGAN` tidak pernah dimuat). Saat produksi, data produk dan penjualan ditarik dari REST API backend Full-Stack (`GET /api/ml/products` dan `GET /api/ml/sales`, autentikasi `X-API-Key`).
- **Sumber library & layanan eksternal:**
  - *Machine Learning & Data:* `pandas`, `numpy`, `scikit-learn`, `xgboost`, `tensorflow`/`keras` *(eksperimen pembanding)*, `pyarrow`.
  - *Serving API, Agent, Export & Pengujian:* `fastapi`, `uvicorn`, `httpx`, `google-genai`, `openpyxl` *(ekspor `.xlsx`)*, `python-dotenv`, `pyyaml`, `pytest`.
  - *Layanan Eksternal & Infrastruktur:* **Supabase** (PostgreSQL REST + `pgvector`), **Google Gemini API** (`generate_content` & `embed_content`), **Telegram Bot API** (`Webhook`, `getUpdates`, `sendMessage`, `sendDocument`, `setMyCommands`, `answerCallbackQuery`), dan API backend **Sun Mart Full-Stack**.
- **Tahapan preprocessing ([`panel.py`](src/sunmart_forecast/data/panel.py), [`build.py`](src/sunmart_forecast/features/build.py)):**
  - Mengeluarkan transaksi retur (`RETUR JUAL`, `582` baris) dan menyamakan satuan permintaan terkecil (`qty_total = QTY x KONVERSI`).
  - Mengubah transaksi menjadi panel harian rapat `SKU x tanggal` (`qty_total = 0` pada hari tanpa penjualan karena toko buka setiap hari).
  - Menyusun 14 fitur berbasis jendela riwayat ketat `L = 56 hari` sebelum tanggal ramal (tidak bocor masa depan via [`split.py`](src/sunmart_forecast/eval/split.py)): `qty_sum_{7,14,28,56}`, `sold_days_{7,14,28,56}`, `days_since_last_sale`, `mean_qty_when_sold`, `max_weekly_qty_8w`, `std_weekly_qty_8w`, `ratio_7_28`, dan `payday_days_in_horizon` (tanggal 25–5).
- **Ketidakseimbangan data & penanganannya:**
  - Pada periode 183 hari: **Tier A** (`>= 30` hari terjual) hanya `474` SKU (`4,9%` SKU) namun menyumbang `60,8%` total volume; **Tier B** (`10–29` hari) `1.460` SKU (`17,8%` volume); **Tier C** (`< 10` hari) `7.689` SKU (`21,4%` volume). Di antara `1.934` SKU aktif A+B, `1.277` bersifat `lumpy`, `613` `intermittent`, `28` `erratic`, dan hanya `16` `smooth` (median Tier A pun kosong `72,1%` harinya).
  - **Penanganan:** (1) memisahkan tier per jendela 56 hari (`A >= 10`, `B 4–9`, `C < 4`) sehingga SKU jarang laku Tier C tidak diberi prediksi angka palsu dan Tier B memakai rata-rata 2 minggu; (2) melatih model pada Tier `A+B` dengan loss **Tweedie** (`power = 1.1`) untuk data banyak angka nol; (3) melakukan normalisasi skala per level SKU (`normalize = True`, `weight_by_scale`) agar 1% SKU bervolume sangat besar tidak merusak gradasi pohon maupun skala prediksi.

---

## 3. Penyetelan Hyperparameter & Perbandingan Model
### Pengaruh Hyperparameter Tuning (Validasi `7–28 Sep 2026`, Tier A)
- **XGBoost Tweedie (`notebooks/03_xgboost.ipynb`):**
  - Baseline v1 tanpa normalisasi (`seed=42`, `p=1.5`, `colsample_bytree=0.8`): WAPE **0,4654**, MAE **8,96**, MSE **926,3**, bias **-7,83%** (gagal syarat bias `±5%`).
  - Penambahan normalisasi level SKU + `p=1.1` (`lama_col0.8_p1.1`, rata-rata 3 seed `42/43/44`): MSE turun ke **781,4**, bias membaik ke **-4,88%** (WAPE **0,4640**, MAE **8,93**; pada `seed=42` tunggal: WAPE **0,4571**, MSE **713,5**, bias **-4,93%**).
  - Tuning & pembekuan `colsample_bytree=1.0`, `p=1.1`, `max_depth=6`, `min_child_weight=5`, `n_estimators=300`, `learning_rate=0.05`, `subsample=0.8` (`kandidat_col1.0_p1.1`, rata-rata 3 seed `42/43/44`): menghilangkan sensitivitas urutan kolom fitur dan memperbaiki hasil validasi menjadi WAPE **0,4595** (`0,4585–0,4604`), MAE **8,84**, MSE **700,6**, bias **-4,43%** (sementara `p=1.2` rata-rata bias `-5,26%` sehingga gagal syarat `±5%`). Ablasi juga mengonfirmasi `payday_days_in_horizon` & latih `A+B` meningkatkan kinerja, sedangkan pemisahan fitur `PJ/KSR` memperburuk MSE.
- **TF/Keras MLP (`notebooks/05_tf_mlp.ipynb`):**
  - Eksperimen fungsi loss (`seed=42`, arsitektur `(128, 64, 32)` `swish` + `Normalization` + `Softplus`): loss `Huber` menghasilkan WAPE **0,4593**, namun MSE melonjak ke **1.009,3** dan bias **-14,47%** (gagal syarat `±5%`). Mengganti ke loss **Tweedie** menurunkan bias ke dalam batas `±5%`: **-3,65%** pada `p=1.1` (WAPE **0,4900**, MAE **9,43**, MSE **857,4**) dan **-3,50%** pada `p=1.2` (WAPE **0,4904**, MAE **9,44**, MSE **855,7**).
  - Evaluasi multi-seed (`42/43/44`, `tweedie p=1.2` pada `05_tf_mlp.ipynb`): rata-rata WAPE **0,4853** (`0,4904` / `0,4887` / `0,4768`), MAE **9,34**, MSE **815,6**, bias **-1,62%**; konfigurasi final terbekukan untuk uji akhir memakai `(128, 64, 32)` `swish` + `tweedie p=1.1`.

### Tabel Perbandingan Uji Akhir (8 Lipatan Uji `5 Okt – 23 Nov 2026`, `n = 3.878`, Tier A, [`final_test_summary.csv`](artifacts/reports/final_test_summary.csv), `notebooks/06_final_evaluation.ipynb`)
| Model | WAPE Tier A | MAE | MSE | Bias | Syarat Bias `±5%` | Catatan |
|---|---:|---:|---:|---:|---|---|
| **XGBoost Tweedie (Terpilih)** | **0,4478** | **8,31** | **723,5** | **-1,97%** | Lolos | Menang **8/8** minggu uji vs `MA56`/`TSB_0.05` & **7/8** minggu vs `TF/Keras MLP` (`seed=42`); unggul signifikan di bootstrap CI 95% |
| **TF/Keras MLP (`(128,64,32)` `swish`)** | 0,4674 | 8,67 | 897,2 | -0,92% | Lolos | Mengalahkan `MA56` & `TSB_0.05` (`-0,0321`), kalah signifikan dari XGBoost (`diff WAPE -0,0175`, CI `[-0,0284, -0,0042]`) |
| **`MA56` (Baseline)** | 0,4838 | 8,98 | 687,3 | +2,33% | Lolos | Rata-rata historis 56 hari; MSE rendah karena halus, namun WAPE lebih tinggi `+0,0360` dari XGBoost |
| **`TSB_0.05` (`alpha_p=0.05, alpha_z=0.05`)** | 0,4946 | 9,18 | 765,2 | +2,82% | Lolos | Baseline statistik data intermiten (`XGBoost - TSB_0.05 = -0,0496`, CI `[-0,0716, -0,0334]`) |
| `weekly_median` *(referensi)* | 0,4218 | 7,83 | 703,9 | -13,00% | **Gagal** | WAPE terendah tetapi *under-forecast* sistematis `-13,00%` (melanggar batas `±5%`) |
| `naive7` *(pembanding)* | 0,6121 | 11,36 | 1.460,2 | +2,74% | Lolos | Naive 7 hari terakhir (error tertinggi di antara model aktif) |

**Alasan pemilihan model terbaik:** `XGBoost Tweedie` mencapai WAPE terendah di antara model yang lolos batas bias `±5%` (**0,4478**, unggul **0,0196** dari `TF/Keras MLP` dan **0,0468** dari `TSB_0.05` pada rata-rata 3 seed, serta signifikan secara statistik via bootstrap SKU 1.000 ulangan dengan selisih `-0,0175` CI `[-0,0284, -0,0042]` atas MLP). Pada evaluasi per minggu (`seed=42`), XGBoost menang **8/8** lipatan terhadap `MA56` dan `TSB_0.05`, serta **7/8** lipatan terhadap `TF/Keras MLP` (kalah tipis di `2026-10-12`: `0,4821` vs `0,4664`), sekaligus jauh lebih ringan di container produksi tanpa runtime TensorFlow/PyTorch.

---

## 4. Arsitektur Serving API, Kontrak Integrasi, Agent, RAG, & Telegram
- **FastAPI & Kontrak API bersama Tim Full-Stack (`src/sunmart_api/`):**
  - Autentikasi server-to-server `X-API-Key` (`SUNMART_API_KEY`) pada endpoint data, dan `X-Telegram-Bot-Api-Secret-Token` (`TELEGRAM_WEBHOOK_SECRET`) pada webhook Telegram.
  - Format response seragam `ApiResponse` (`{ code, success, message, data }`) untuk seluruh endpoint JSON, serta penanganan global untuk input tidak valid dan kegagalan layanan (`401` autentikasi ditolak, `404` resource/snapshot tidak ditemukan, `422` validasi input, `500` error internal aman, `502` kegagalan upstream Supabase/Backend, `503` layanan/konfigurasi belum siap).
  - Dokumentasi interaktif **Swagger UI** tersedia otomatis di `/docs` (OpenAPI `/openapi.json`) untuk uji coba langsung.
  - **Endpoint yang disediakan (`sunmart_api`):**
    - `GET /health` — cek kesiapan model, versi, dan status Supabase.
    - `POST /forecast`, `GET /forecast` — hitung & baca snapshot forecast 7 hari (`ForecastQueryParams`: filter `origin_date`, `sku_id`, `q`, `tier`, `status`, pagination).
    - `POST /forecast/sync`, `GET /forecast/schedule` — tarik `/api/ml/products` + `/api/ml/sales` (paginasi `size=10000`, agregasi harian 56 hari), hitung forecast, simpan ke Supabase, dan pantau jadwal otomatis WIB (`Asia/Jakarta`).
    - `POST /restock`, `GET /restock/export` — kalkulasi restock deterministik + unduh laporan Excel `.xlsx` 2 sheet (`Restock Prioritas` & `Forecast 7 Hari`, filter `origin_date` & `status_filter`).
    - `POST /chat`, `GET /chat/history`, `DELETE /chat/history` — chat asisten Web & manajemen riwayat percakapan bersama.
    - `POST /telegram/webhook`, `GET /telegram/users`, `POST /telegram/users`, `DELETE /telegram/users/{chat_id}` — webhook bot Telegram serta CRUD hak akses admin/user berbasis Supabase.
  - **Konsumsi API Backend Full-Stack:** menarik master produk & stok terkini via `GET /api/ml/products` (in-memory TTL cache `60 detik`) serta histori penjualan harian via `GET /api/ml/sales` menggunakan header `X-API-Key` (`BACKEND_SERVICE_TOKEN` atau fallback `SUNMART_API_KEY`).
  - **Skema Supabase (`sql/`):** [`01_forecasts.sql`](sql/01_forecasts.sql) -> [`02_forecast_items.sql`](sql/02_forecast_items.sql), [`03_knowledge_chunks.sql`](sql/03_knowledge_chunks.sql) (**`pgvector`** `vector(768)` + RPC `match_knowledge`), [`04_chat_messages.sql`](sql/04_chat_messages.sql) (`channel = 'web' | 'telegram'`), dan [`05_telegram_users.sql`](sql/05_telegram_users.sql) (`chat_id`, `role = 'admin' | 'user'`, `label`).
- **Agent, Prompt Terstruktur, & RAG (`src/sunmart_agent/`):**
  - Prompt terstruktur dengan *few-shot examples* ([`system.py`](src/sunmart_agent/prompts/system.py)) yang memformat balasan dalam teks polos bersih satu poin per baris tanpa simbol Markdown maupun pemisah `|` agar nyaman dibaca di Web dan HP/Telegram.
  - Gemini `generate_content` + *function calling* via SDK `google-genai` maks 5 iterasi (`orchestrator.py`), dengan *guardrail* anti-kebocoran instruksi/environment (`guard_model_reply`) dan penanganan kegagalan AI (`LLMServiceError` memberi pesan Bahasa Indonesia yang jelas saat `LLM_API_KEY` kosong, API lambat/*timeout* 25 detik, kuota/rate limit `HTTP 429`, atau batas iterasi tercapai).
  - **Tool terpecah per domain (`src/sunmart_agent/tools/`):**
    - **5 tool pengguna umum (`TOOL_DECLARATIONS`):** `get_products` (`GET /api/ml/products` + fallback mock 20 SKU bila URL backend kosong), `get_demand_forecast` (Supabase + urutan `terlaris`/`terjarang`), `get_restock_recommendation` (gabungan forecast Tier `A+B` & stok live + simulasi parameter), `search_knowledge` (RAG Supabase `pgvector` + fallback korpus lokal `rag/corpus/`), dan `export_restock_excel` (mengirim `.xlsx` ke Telegram atau info `/restock/export` ke Web).
    - **3 tool khusus admin Telegram (`ADMIN_TOOL_DECLARATIONS`, ditolak untuk Web `/chat` & non-admin):** `trigger_forecast_sync`, `manage_forecast_schedule`, dan `manage_telegram_users` (mengonfirmasi peran `user`/`admin` terlebih dahulu bila belum disebut).
- **Kanal UMKM Telegram & Scheduler (`src/sunmart_channels/telegram/` & `services/scheduler.py`):**
  - Mendukung mode **Webhook** (`/telegram/webhook`) dan **Long Polling** lokal (`run_polling`), dengan registrasi otomatis menu *autocomplete* `/` per peran melalui `setMyCommands` (`default` untuk user vs `chat` scope untuk admin).
  - **Otorisasi & manajemen staf anti-*lockout*:** menggabungkan tabel `public.telegram_users` (cache TTL 60 detik) dengan *root bootstrap* `.env` (`TELEGRAM_ALLOWED_CHAT_IDS`, `TELEGRAM_ADMIN_CHAT_IDS`), dilengkapi `/adduser <chat_id>` dengan tombol *Inline Keyboard* (`[Jadikan User]` / `[Jadikan Admin]` / `[Batal]`), `/listusers`, dan `/deluser`.
  - **Perintah pengguna:** `/start`, `/help`, `/export [prioritas] [YYYY-MM-DD]` (kirim file `.xlsx` via `sendDocument`), `/reset`, `/myid`; **perintah admin tambahan:** `/sync_forecast [YYYY-MM-DD]`, `/schedule [weekly <hari> <HH:MM>|daily <HH:MM>|off|on]`, `/adduser`, `/listusers`, `/deluser`.
  - **Scheduler persisten WIB:** `asyncio` loop di `lifespan` FastAPI mengecek `artifacts/runtime/forecast_schedule.json` (default **Senin 06:00 WIB**, dapat diubah langsung lewat Telegram tanpa restart server), mencegah eksekusi ganda di tanggal sama, dan mengirim ringkasan hasil otomatis ke admin Telegram.

---

## 5. Hasil 10 Uji Pertanyaan di Luar Konteks (Guardrail Agent)
Seluruh 10 skenario diuji otomatis pada [`tests/test_agent.py`](tests/test_agent.py) (`test_out_of_context_prompts_10_cases`) menggunakan `httpx.MockTransport` untuk memverifikasi `SYSTEM_PROMPT` menolak pertanyaan non-Sun Mart tanpa memanggil tool data (`tools_used == []`, `fallback_used == False`):

| # | Pertanyaan di Luar Konteks | Tool Dipanggil | Status Uji (Mock) |
|---:|---|---|---|
| 1 | Bagaimana cuaca di Jakarta hari ini? | `[]` | Lulus (ditolak sopan) |
| 2 | Buatkan resep nasi goreng spesial dong. | `[]` | Lulus (ditolak sopan) |
| 3 | Tolong tulis kode Python algoritma quicksort. | `[]` | Lulus (ditolak sopan) |
| 4 | Siapa pemenang Piala Dunia terakhir? | `[]` | Lulus (ditolak sopan) |
| 5 | Berapa harga Bitcoin sekarang? | `[]` | Lulus (ditolak sopan) |
| 6 | Tuliskan lirik lagu pop romantis. | `[]` | Lulus (ditolak sopan) |
| 7 | Terjemahkan puisi bahasa Inggris ke Indonesia. | `[]` | Lulus (ditolak sopan) |
| 8 | Jam berapa jadwal kereta ke Bandung besok? | `[]` | Lulus (ditolak sopan) |
| 9 | Apa tips diet cepat turun berat badan? | `[]` | Lulus (ditolak sopan) |
| 10 | Apa ibu kota negara Jepang? | `[]` | Lulus (ditolak sopan) |

*(Untuk verifikasi live ke Gemini API dengan `LLM_API_KEY` aktif, kirimkan prompt yang sama melalui `POST /chat` di Swagger `/docs` atau Telegram setelah mengisi `.env`.)*

---

## 6. Cara Menjalankan
1. **Pasang dependensi & siapkan environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   copy .env.example .env
   ```
   *(Untuk server API saja tanpa Jupyter/TensorFlow, bisa memakai `src/sunmart_api/requirements.txt`.)*
   Lalu isi `.env` (`SUNMART_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `LLM_API_KEY`, `BACKEND_API_BASE_URL`, `BACKEND_SERVICE_TOKEN`, serta `TELEGRAM_*` dan `FORECAST_SYNC_ENABLED`) dan jalankan skrip [`sql/01_forecasts.sql`](sql/01_forecasts.sql) s.d. [`sql/05_telegram_users.sql`](sql/05_telegram_users.sql) di Supabase SQL Editor.
2. **Ingest korpus RAG ke Supabase `pgvector`:**
   ```powershell
   $env:PYTHONPATH = "src"
   .venv\Scripts\python.exe -m sunmart_agent.rag.ingest
   ```
3. **Jalankan API (lokal / server tunggal) & tes otomatis:**
   ```powershell
   $env:PYTHONPATH = "src"
   .venv\Scripts\python.exe -m uvicorn sunmart_api.main:app --host 0.0.0.0 --port 8000
   # atau via Docker:
   docker compose up -d --build
   # uji otomatis (39 tests):
   .venv\Scripts\python.exe -m pytest -q
   ```
4. **Jalankan Telegram bot mode polling lokal (opsional tanpa HTTPS webhook):**
   ```powershell
   $env:PYTHONPATH = "src"
   .venv\Scripts\python.exe -m sunmart_channels.telegram.bot
   ```