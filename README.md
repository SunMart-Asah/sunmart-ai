# Sun Mart AI — Demand Forecasting, Rekomendasi Restock, & Asisten LLM (Tim A26-CS145)

Sistem kecerdasan buatan untuk membantu operasional UMKM **Sun Mart** (retail/minimarket):
1. **Perkiraan Permintaan 7 Hari (`POST /forecast`, `GET /forecast`)** per SKU dari riwayat penjualan 56 hari terakhir (`XGBoost Tweedie`).
2. **Rekomendasi Prioritas Restock (`POST /restock`)** deterministik dalam satuan terkecil (`Kritis`, `Segera restock`, `Aman`, `Cek manual`) dengan stok pengaman per sifat permintaan (`smooth`, `erratic`, `intermittent`, `lumpy`).
3. **Asisten LLM Agent + RAG + Telegram (`POST /chat`, `GET /chat/history`, `POST /telegram/webhook`)** memakai **Gemini API** (`gemini-3.6-flash`), 4 tool *read-only*, **Supabase `pgvector`** (`gemini-embedding-001`, 768 dimensi), serta riwayat percakapan bersama Web & Telegram (`public.chat_messages`).

> **Batasan sistem:** Sun Mart tetap memakai IPOS untuk kasir dan aplikasi web POS/inventaris yang dibangun tim Full-Stack. Rekomendasi restock bersifat alat bantu keputusan (*read-only*, bukan pembuatan PO otomatis atau pengganti IPOS).

---

## 1. Permasalahan & Pengguna Sasaran
- **Pengguna sasaran:** pemilik toko, pengelola stok, dan admin inventaris Sun Mart.
- **Masalah utama:** selisih catatan stok sistem IPOS vs fisik gudang (termasuk kasus stok minus) membuat prioritas belanja ulang tidak optimal.
- **Alur sebelum solusi AI:** pengecekan stok manual mengandalkan ingatan/buku tulis dan catatan penjualan tanpa perkiraan permintaan minggu depan per produk.

---

## 2. Sumber Data, Preprocessing, & Penanganan Ketidakseimbangan Kelas
- **Sumber data:** data transaksi nyata Sun Mart `1 Jun – 30 Nov 2026` (`183 hari`, `127.985` baris penjualan, `9.623` SKU) yang diekspor dari IPOS tanpa kolom pelanggan (`KODEPELANGGAN`/`NAMAPELANGGAN` tidak pernah dimuat).
- **Sumber library:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `tensorflow`/`keras` *(pembanding)*, `fastapi`, `uvicorn`, `httpx`, `google-genai`, `python-dotenv`, `pyyaml`, `pytest`; layanan eksternal: **Supabase** (PostgreSQL + `pgvector`) dan **Google Gemini API** (`google-genai`: `generate_content` & `embed_content`).
- **Tahapan preprocessing ([`panel.py`](src/sunmart_forecast/data/panel.py), [`build.py`](src/sunmart_forecast/features/build.py)):**
  - Mengeluarkan transaksi retur (`RETUR JUAL`, `582` baris) dan menyamakan satuan permintaan terkecil (`qty_total = QTY x KONVERSI`).
  - Mengubah transaksi menjadi panel harian rapat `SKU x tanggal` (`qty_total = 0` pada hari tanpa penjualan karena toko buka setiap hari).
  - Menyusun 14 fitur berbasis jendela riwayat ketat `L = 56 hari` sebelum tanggal ramal (anti bocor masa depan via [`split.py`](src/sunmart_forecast/eval/split.py)): `qty_sum_{7,14,28,56}`, `sold_days_{7,14,28,56}`, `days_since_last_sale`, `mean_qty_when_sold`, `max_weekly_qty_8w`, `std_weekly_qty_8w`, `ratio_7_28`, dan `payday_days_in_horizon` (tanggal 25–5).
- **Ketidakseimbangan data & penanganannya:**
  - Pada periode 183 hari: **Tier A** (`>= 30` hari terjual) hanya `474` SKU (`4,9%` SKU) namun menyumbang `60,8%` total volume; **Tier B** (`10–29` hari) `1.460` SKU (`17,8%` volume); **Tier C** (`< 10` hari) `7.689` SKU (`21,4%` volume). Di antara `1.934` SKU aktif A+B, `1.277` bersifat `lumpy`, `613` `intermittent`, `28` `erratic`, dan hanya `16` `smooth` (median Tier A pun kosong `72,1%` harinya).
  - **Penanganan:** (1) memisahkan tier per jendela 56 hari (`A >= 10`, `B 4–9`, `C < 4`) sehingga SKU jarang laku Tier C tidak diberi prediksi angka palsu dan Tier B memakai rata-rata 2 minggu; (2) melatih model pada Tier `A+B` dengan loss **Tweedie** (`power = 1.1`) untuk data banyak angka nol; (3) melakukan normalisasi skala per level SKU (`normalize = True`, `weight_by_scale`) agar 1% SKU bervolume sangat besar tidak merusak gradasi pohon maupun skala prediksi.

---

## 3. Penyetelan Hyperparameter & Perbandingan Model
### Pengaruh Hyperparameter Tuning (Validasi `7–28 Sep 2026`, 3 Seed `42/43/44`, Tier A)
- **XGBoost Tweedie (`notebooks/03_xgboost.ipynb`):**
  - Baseline v1 tanpa normalisasi (`p=1.5`, `colsample_bytree=0.8`): WAPE **0,463**, MSE **921,6**, bias **-8,1%** (gagal syarat bias `±5%`).
  - Penambahan normalisasi level SKU + `p=1.1`: MSE turun ke **781,4**, bias membaik ke **-4,9%** (WAPE **0,464**).
  - Tuning `ParameterGrid` + membekukan `colsample_bytree=1.0`, `max_depth=6`, `min_child_weight=5`, `n_estimators=300`, `learning_rate=0.05`, `subsample=0.8`: menghilangkan sensitivitas urutan kolom fitur dan memperbaiki hasil validasi menjadi **WAPE 0,4595**, MAE **8,84**, MSE **700,6**, bias **-4,43%**. Ablasi juga mengonfirmasi `payday_days_in_horizon` & latih `A+B` meningkatkan kinerja, sedangkan pemisahan fitur `PJ/KSR` memperburuk MSE.
- **TF/Keras MLP (`notebooks/05_tf_mlp.ipynb`):**
  - Arsitektur `(64, 32)` `relu` (`tweedie p=1.1`, 3 seed): WAPE rata-rata **0,4905**, MSE **892,95**, bias **-1,95%**.
  - Meningkatkan kapasitas & aktivasi menjadi `(128, 64, 32)` + `swish` + `Normalization` + `Softplus`: memperbaiki kestabilan dan menurunkan error menjadi **WAPE 0,4841**, MAE **9,32**, MSE **813,3**, bias **-1,88%**.

### Tabel Perbandingan Uji Akhir (8 Lipatan Uji `5 Okt – 23 Nov 2026`, Tier A, `notebooks/06_final_evaluation.ipynb`)
| Model | WAPE Tier A | MAE | MSE | Bias | Catatan |
|---|---:|---:|---:|---:|---|
| **XGBoost Tweedie (Terpilih)** | **0,4478** | **8,31** | **723,5** | **-1,97%** | Menang 8/8 minggu uji & signifikan (bootstrap CI 95%) |
| **TF/Keras MLP (`(128,64,32)` `swish`)** | 0,4674 | — | — | — | Mengalahkan baseline, kalah konsisten vs XGBoost |
| **TSB (`alpha_p=0.05, alpha_z=0.05`)** | 0,4946 | — | — | — | Baseline statistik terbaik |

**Alasan pemilihan model terbaik:** `XGBoost Tweedie` mencapai WAPE terendah (`0,4478`, unggul `0,0196` dari TF/Keras MLP dan `0,0468` dari TSB), menang di seluruh 8 minggu evaluasi dengan bias dalam batas target `±5%` (`-1,97%`), serta ringan di container produksi tanpa membutuhkan runtime TensorFlow/PyTorch.

---

## 4. Arsitektur Serving API, Agent, RAG, & Telegram
- **FastAPI (`src/sunmart_api/`):**
  - Autentikasi server-to-server `X-API-Key` (`SUNMART_API_KEY`) pada endpoint data, dengan response wrapper seragam `ApiResponse` (`{ code, success, message, data }`) dan global exception handler (`401`, `404`, `422`, `500`, `502`, `503`).
  - Dokumentasi interaktif Swagger tersedia otomatis di `/docs` (OpenAPI 3.x).
  - **Endpoint utama:** `GET /health`, `POST /forecast`, `GET /forecast` (`ForecastQueryParams` dengan pagination & filter), `POST /restock` (dengan `summary` Bahasa Indonesia & `is_forecast_outdated`/`warning`), `POST /chat`, `GET /chat/history`, `DELETE /chat/history`, dan `POST /telegram/webhook`.
  - **Penyimpanan Supabase (`sql/`):** [`01_forecasts.sql`](sql/01_forecasts.sql) -> [`02_forecast_items.sql`](sql/02_forecast_items.sql), [`03_knowledge_chunks.sql`](sql/03_knowledge_chunks.sql) (**`pgvector`** `vector(768)` + RPC `match_knowledge`), dan [`04_chat_messages.sql`](sql/04_chat_messages.sql) (`channel = 'web' | 'telegram'`).
- **Agent & RAG (`src/sunmart_agent/` & `src/sunmart_channels/telegram/`):**
  - Prompt terstruktur dengan *few-shot examples* ([`system.py`](src/sunmart_agent/prompts/system.py)), Gemini `generate_content` + *function calling* via SDK `google-genai` maks 5 iterasi ([`gemini.py`](src/sunmart_agent/llm/gemini.py), [`orchestrator.py`](src/sunmart_agent/orchestrator.py)), dan pesan fallback jelas saat `LLM_API_KEY` kosong, timeout, atau terkena batas kuota (`429`).
  - **4 tool read-only** ([`sunmart_tools.py`](src/sunmart_agent/tools/sunmart_tools.py)): `get_products` (backend `/stock` dengan mock sintetis sementara saat env backend kosong), `get_demand_forecast`, `get_restock_recommendation` (agregasi `counts` & Top-15 di Python), dan `search_knowledge` (Supabase `pgvector`).
  - **Telegram** ([`bot.py`](src/sunmart_channels/telegram/bot.py)): memakai `ask_agent` yang sama, mendukung mode Webhook (`/telegram/webhook`) dan Long Polling, serta otorisasi ketat via `TELEGRAM_ALLOWED_CHAT_IDS`.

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
   Lalu isi `.env` (`SUNMART_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `LLM_API_KEY`, dan variabel Telegram bila dipakai) serta jalankan skrip `sql/01_forecasts.sql` s.d. `sql/04_chat_messages.sql` di Supabase SQL Editor.
2. **Ingest korpus RAG ke Supabase `pgvector`:**
   ```powershell
   $env:PYTHONPATH = "src"
   .venv\Scripts\python.exe -m sunmart_agent.rag.ingest
   ```
3. **Jalankan API (lokal atau Docker Compose) & tes otomatis:**
   ```powershell
   $env:PYTHONPATH = "src"
   .venv\Scripts\python.exe -m uvicorn sunmart_api.main:app --host 0.0.0.0 --port 8000
   # atau via Docker:
   docker compose up -d --build
   # uji otomatis (23 tests):
   .venv\Scripts\python.exe -m pytest -q
   ```
4. **Jalankan Telegram bot mode polling lokal (opsional tanpa HTTPS webhook):**
   ```powershell
   $env:PYTHONPATH = "src"
   .venv\Scripts\python.exe -m sunmart_channels.telegram.bot
   ```