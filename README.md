# Qwen3.5-4B Uncensored Local Agent (`Q4_K_M` + `rusdi` CLI)

AI lokal **100% CPU-only** (tanpa GPU terdedikasi, jalan di laptop RAM 8 GB) yang menggabungkan model **`Qwen3.5-4B Uncensored` (`Q4_K_M`, 2.51 GiB)** dengan harness CLI Rust **`rusdi`** (`2.1 MB`) — dilengkapi **Context Window 8192**, **Native Tool Calling** (`read_file`, `list_dir`, `run_python` sandbox), **3 lapis proteksi Anti-Loop**, serta **pembersih LaTeX instan** untuk terminal.

- **Model GGUF (Hugging Face)**: [PeterPetir/Qwen3.5-4B-Local-Q4KM-GGUF](https://huggingface.co/PeterPetir/Qwen3.5-4B-Local-Q4KM-GGUF)
- **Portfolio**: [peterpetir123.github.io](https://peterpetir123.github.io)
- **Proyek 9B Sebelumnya**: [peterpetir123/qwen3.5-local-lab](https://github.com/peterpetir123/qwen3.5-local-lab)

---

## 1. Fitur Utama

1. **Model `Q4_K_M` Presisi Tinggi (`2.51 GiB`, `5.13 BPW`)**
   - Dikuantisasi dari sumber `Q6_K` (`Qwen3.5-4B-Uncensored-HauhauCS-Aggressive`) sambil mempertahankan tensor sensitif (`token_embd`, `attn_v`, `ffn_down`) pada `Q6_K` agar ketelitian matematika, fisika, dan coding tetap tinggi.
   - Arsitektur hybrid Qwen 3.5 (75% *Gated DeltaNet* linear + 25% GQA) + KV-cache `q8_0` memungkinkan **`ctx-size = 8192`** tanpa membengkakkan RAM secara ekstrem.
2. **Native Tool Calling Aman (Tanpa `run_shell`)**
   - `read_file`: membaca file lokal (maks 120 baris / 8 KB).
   - `list_dir`: melihat isi direktori (maks 60 entri).
   - `run_python`: eksekusi kode Python terisolasi (`python3 -I`) untuk verifikasi hitungan eksak & uji kode.
   - *Catatan keamanan*: `run_shell` sengaja tidak dimasukkan ke dalam skema tool model.
3. **Proteksi Anti-Loop 3 Lapis**
   - **Lapis 1 (LLM)**: `enable_thinking: false` (mencegah loop `<think>`), `repeat_penalty = 1.05`, batas `max_tokens = 1024`, dan `trim_repetition_loop` yang memotong pengulangan blok teks ≥ 4×.
   - **Lapis 2 (Tool Loop)**: batas keras `MAX_TOOL_ROUNDS = 4` + detektor pemanggilan `(tool, argumen)` duplikat yang langsung memutus loop.
   - **Lapis 3 (Sandbox Watchdog)**: proses Python yang macet (`while True: pass`) dibunuh paksa oleh OS watchdog setelah timeout (`5.0s`).
4. **Terminal UX Bersih & Cepat (`rusdi`)**
   - Binary Rust tunggal `~2.1 MB` dengan menu interaktif `/` (`plan`, `build`, `orkes`, `/model`), animasi spinner loading, *paste text folding*, preservasi KV-cache, dan pembersih LaTeX deterministik (`0.001 ms`) ke ASCII math.

---

## 2. Spesifikasi Minimum yang Kompatibel

| Komponen | Minimum (Bisa Jalan) | Direkomendasikan (Lancar & Lega) |
|---|---|---|
| **CPU** | x86_64 (AVX2) atau ARM64, **4 core fisik** | Intel Core i5/i7 Gen 10+ (AVX2 / AVX-512), Ryzen 5+, atau Apple Silicon M1+ |
| **GPU** | **Tidak wajib (0 GPU / 100% CPU-only)** | Tidak wajib |
| **RAM** | **8 GB** (`ctx-size 3072–8192` + KV `q8_0`, tutup aplikasi berat saat dipakai) | **12 – 16 GB** (bebas swap walau browser & IDE aktif bersamaan) |
| **Storage** | **4 GB** ruang kosong SSD | **6 GB+** SSD NVMe |
| **OS** | Linux x86_64/ARM64, macOS, Windows | Linux x86_64 (teruji langsung di Debian/Ubuntu) |
| **Software** | `llama.cpp` (`llama-server`) atau `Ollama`, Python 3.10+ (untuk `run_python`), Rust/Cargo (untuk build `rusdi`) | `llama.cpp` terbaru + Rust stable + Python 3.11+ |

---

## 3. Tata Cara Pemasangan

### Opsi A — Menggunakan `llama.cpp` + `rusdi` CLI (Direkomendasikan, Lengkap dengan Tool Calling & Anti-Loop)

**1. Unduh Model GGUF (`2.51 GiB`) dari Hugging Face:**
```bash
wget -c https://huggingface.co/PeterPetir/Qwen3.5-4B-Local-Q4KM-GGUF/resolve/main/Qwen3.5-4B-HauhauCS-Aggressive-Q4_K_M.gguf
```

**2. Jalankan `llama-server` (CPU-only, `ctx-size 8192`, `--jinja` wajib untuk tool calling):**
```bash
llama-server \
  -m Qwen3.5-4B-HauhauCS-Aggressive-Q4_K_M.gguf \
  --alias Qwen3.5-4B \
  --host 127.0.0.1 --port 8081 \
  --threads 4 --parallel 1 \
  --ctx-size 8192 --jinja \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
```
*(Atau gunakan preset [`config/models.ini.example`](config/models.ini.example) dengan `--models-preset` jika ingin menjalankan multi-model bersama `Qwen3.5-9B`.)*

**3. Build & Pasang CLI `rusdi` (butuh Rust/Cargo):**
```bash
git clone https://github.com/peterpetir123/qwen3.5-4b-local-agent.git
cd qwen3.5-4b-local-agent/rusdi
cargo test
cargo build --release
mkdir -p ~/.local/bin
ln -sf "$(pwd)/target/release/rusdi" ~/.local/bin/rusdi
```

**4. Jalankan `rusdi`:**
```bash
rusdi
```
Ketik `/` di dalam `rusdi` untuk membuka menu interaktif (`/plan`, `/build`, `/orkes`, `/model`, `/status`, `/clear`, `/exit`).

---

### Opsi B — Menggunakan Ollama (Paling Cepat Dipasang)

```bash
wget -c https://huggingface.co/PeterPetir/Qwen3.5-4B-Local-Q4KM-GGUF/resolve/main/Qwen3.5-4B-HauhauCS-Aggressive-Q4_K_M.gguf
wget -c https://huggingface.co/PeterPetir/Qwen3.5-4B-Local-Q4KM-GGUF/resolve/main/Modelfile
ollama create qwen3.5-4b-local -f Modelfile
ollama run qwen3.5-4b-local
```

---

## 4. Apa Itu `ctx` (Context Window) & `KV Cache`, Fungsinya, dan Cara Setting-nya

### Apa Itu & Apa Fungsinya untuk AI Kita?
- **`ctx` (*Context Window* / `--ctx-size`)** adalah **kapasitas ingatan jangka pendek** AI dalam satu sesi (total gabungan *system prompt* + skema tool + riwayat chat + jawaban yang sedang ditulis).
  - **Fungsinya**: Makin besar `ctx`, makin panjang percakapan atau file kode yang bisa dibaca AI sekaligus tanpa "lupa" bagian awal.
  - **Trade-off**: `ctx` lebih besar memakai lebih banyak RAM.
- **`KV Cache` (*Key-Value Cache* / `--cache-type-k` & `--cache-type-v`)** adalah **memori sementara** yang menyimpan hasil perhitungan token-token sebelumnya agar AI **tidak perlu menghitung ulang seluruh percakapan dari awal** setiap kali mengetik 1 kata baru.
  - **Fungsinya**: Mempercepat respon secara drastis (terutama di giliran chat ke-2 dst.), sekaligus **menghemat RAM hingga ~50%** bila dikompresi dari `f16` (16-bit) ke **`q8_0` (8-bit)** dengan penurunan kualitas yang nyaris nol.
  - **Keunggulan Qwen 3.5**: 75% layer (24/32) adalah *Gated DeltaNet* (memori konstan), hanya 25% layer (8/32) yang memakai KV Cache — sehingga `ctx = 8192` + `q8_0` tetap ringan di laptop RAM 8 GB.
  - *(Catatan: di `llama.cpp`, mengaktifkan `cache-type-v = q8_0` mewajibkan `flash-attn = on`.)*

### Cara Setting `ctx` & `KV Cache`

**1. Di `llama-server` (CLI):**
```bash
llama-server -m Qwen3.5-4B-HauhauCS-Aggressive-Q4_K_M.gguf \
  --ctx-size 8192 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0
```

**2. Di `models.ini` (Router / Multi-Model):**
```ini
[Qwen3.5-4B]
model = /path/to/Qwen3.5-4B-HauhauCS-Aggressive-Q4_K_M.gguf
ctx-size = 8192
flash-attn = on
cache-type-k = q8_0
cache-type-v = q8_0
```

**3. Di `Ollama`:**
- Atur `ctx` di `Modelfile`: `PARAMETER num_ctx 8192`
- Atur `KV Cache` lewat *environment variable* sebelum menjalankan `ollama serve`:
```bash
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

### Panduan Cepat Memilih `ctx` & `KV Cache` Optimal

#### A. Tanpa GPU (CPU-Only — Berdasarkan RAM Sistem)
| RAM Sistem | Rekomendasi `ctx-size` | `KV Cache` | Catatan |
|---|---|---|---|
| **8 GB (sambil buka browser/IDE)** | `3072 – 4096` | `q8_0` (`flash-attn on`) | Paling cepat (`~7.9–10.5 t/s`), hemat RAM (~4.0 GB) |
| **8 GB (terminal fokus)** | `8192` | `q8_0` (`flash-attn on`) | Default repo ini (~4.9 GB RAM, lega untuk tool calling) |
| **16 GB** | `16384 – 32768` | `q8_0` (`flash-attn on`) | Aman dari swap untuk baca file kode & sesi panjang |
| **32 GB+** | `32768 – 65536` | `q8_0` atau `f16` | Konteks sangat panjang tanpa khawatir memori |

#### B. Dengan GPU (Berdasarkan VRAM — tambahkan `-ngl 99` di `llama-server`)
| VRAM GPU | Rekomendasi `ctx-size` | `KV Cache` | Catatan |
|---|---|---|---|
| **4 GB VRAM** | `4096 – 8192` | `q8_0` (`flash-attn on`) | Bobot model `2.51 GiB` muat penuh di VRAM, sisa ~1.5 GB untuk KV Cache |
| **6 GB VRAM** | `16384` | `q8_0` (`flash-attn on`) | Lega untuk coding & multi-turn agent |
| **8 GB VRAM** | `32768` | `q8_0` (`flash-attn on`) | Sangat nyaman untuk konteks panjang di VRAM penuh |
| **12 GB+ VRAM** | `32768 – 65536` | `f16` atau `q8_0` | Presisi penuh `f16` tanpa kompromi memori |

---

## 5. Hasil Verifikasi & Perbandingan Jujur (Laptop Intel Core i5-1135G7 · RAM 7.6 GiB · 0 GPU)

| Metrik | `Qwen3.5-9B` Shrunk (`IQ2_M`) | **`Qwen3.5-4B` (`Q4_K_M` + `rusdi`)** |
|---|---|---|
| **Ukuran File** | `3.49 GiB` | **`2.51 GiB`** |
| **Context Window** | `4096` | **`8192`** *(KV-cache `q8_0`)* |
| **Kecepatan CPU (`tg`)** | `1.25 – 2.35 t/s` | **`5.7 – 6.7 t/s`** (`ctx=8192` + tools) / **`7.9 – 10.5 t/s`** (`ctx=3072` / tanpa beban browser) |
| **Baca Prompt (`pp`)** | `~15 – 25 t/s` | **`24 – 43.8 t/s`** |
| **Tool Calling & Anti-Loop** | Batch verifier Python | **Native OpenAI `tool_calls` (`read_file`, `list_dir`, `run_python`) + 3 lapis Anti-Loop** |
| **Unit Test `rusdi`** | — | **18/18 PASS** *(termasuk uji `while True: pass` watchdog & deteksi loop repetisi)* |

### Catatan Transparan
- Pada `ctx-size = 8192` dengan skema 3 tool aktif, `llama-server` memakan `~4.9 GB` RAM (`~4.0 GB` di `ctx-size = 3072`). Untuk laptop RAM 8 GB, disarankan menutup tab browser berat saat menjalankan konteks panjang agar tidak masuk swap.
- Pada uji live `rusdi`: perkalian 18 digit (`987654321 * 123456789 = 121932631112635269`) terverifikasi eksak lewat `run_python`, inspeksi direktori berjalan lewat `list_dir`, dan soal nalar koin asimetris + fisika bidang miring lulus di percobaan pertama (`try=1`).

---

## 6. Lisensi & Kredit
- **Lisensi**: `Apache-2.0` (mengikuti lisensi arsitektur Qwen 3.5).
- **Model Dasar**: Qwen Team (`Qwen3.5-4B`) & upstream `Qwen3.5-4B-Uncensored-HauhauCS-Aggressive`.
- **Kuantisasi, Harness `rusdi`, Tool Calling & Anti-Loop**: [PeterPetir](https://github.com/peterpetir123).
