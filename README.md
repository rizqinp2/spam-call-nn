# Deteksi Spam Panggilan Telepon (Jaringan Syaraf Tiruan)

[![CI](https://github.com/rizqinp2/spam-call-nn/actions/workflows/ci.yml/badge.svg)](https://github.com/rizqinp2/spam-call-nn/actions/workflows/ci.yml)

Model MLP (multi-layer perceptron) berbasis TensorFlow/Keras untuk mengklasifikasikan
sebuah panggilan sebagai **spam** atau **sah** berdasarkan fitur metadata panggilan,
bukan isi pembicaraan.

## Prasyarat

- Python 3.9 – 3.12 (proyek ini diuji pada Python 3.9.6)
- TensorFlow 2.16 – 2.18
- Keras 3.10.0 — dipin di `requirements.txt`, lihat catatan berikut

`keras` dipin ke satu versi karena rentang `keras>=3.5.0` dari TensorFlow membuat pip
memilih versi berbeda per interpreter: 3.10 di Python 3.9 (venv), 3.16 di Python 3.11
(image). Format `.keras` tidak kompatibel antar-versi minor — model yang ditulis 3.16
memuat kunci `quantization_config` yang ditolak 3.10. Dengan satu versi untuk keduanya,
model yang dilatih di dalam image bisa dimuat di venv, dan sebaliknya.

## Berkas runtime

```
Dockerfile           # image Python 3.11-slim, user non-root, healthcheck
docker-compose.yml   # service api + profil train untuk pelatihan di container
.dockerignore        # konteks build minimal
.env.example         # templat variabel lingkungan, tanpa rahasia nyata
```

## Setup

```powershell
cd d:\JST
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# opsional, untuk pengembangan: ruff dan pre-commit
python -m pip install -r requirements-dev.txt
pre-commit install
```

### Pre-commit

Hook di `.pre-commit-config.yaml` menjalankan `ruff check --fix` lalu `ruff format` pada
setiap `git commit`, sehingga pelanggaran tertangkap sebelum push, bukan setelah CI merah.

```powershell
pre-commit install           # aktifkan hook pada repo ini
pre-commit run --all-files   # jalankan manual pada seluruh file
pre-commit autoupdate        # naikkan rev ruff, lalu samakan requirements-dev.txt
```

Catatan:

- `pre-commit install` menulis ke `.git/hooks`, jadi perintah ini **butuh repo git**.
  Repo ini sudah diinisialisasi pada branch `main`; pada clone baru cukup jalankan
  `pre-commit install` sekali setelah dependensi pengembangan terpasang.
- Nilai `rev:` harus sama dengan pin `ruff` di `requirements-dev.txt`. Kalau berbeda,
  hook dan CI bisa memberi hasil berbeda pada file yang sama.
- Hook hanya memeriksa file Python yang ikut di-commit, sedangkan job `lint` di CI
  memeriksa seluruh repo — jadi `pre-commit run --all-files` tetap berguna sebelum push.

## Perintah

```powershell
# Latih dengan data sintetis (pipeline langsung bisa dijalankan)
python -m spam_call_nn.train

# Latih dengan dataset berlabel sendiri
python -m spam_call_nn.train --csv data\calls.csv --target-precision 0.97

# Skor kumpulan panggilan
python -m spam_call_nn.predict --csv examples\sample_calls.csv --out artifacts\sample_scoring.csv

# Skor satu panggilan dari file JSON
python -m spam_call_nn.predict --json-file examples\sample_call.json

# Jalankan REST API
python -m uvicorn spam_call_nn.api:app --host 127.0.0.1 --port 8000

# Uji
python -m pytest -q
```

Di PowerShell, tanda kutip ganda pada argumen `--json` inline sering hilang saat
diteruskan ke executable. Gunakan `--json-file` di Windows; `--json` tetap bisa
dipakai dari cmd.exe atau shell Unix.

Panduan pengujian lebih lengkap — peta modul ke test, uji end-to-end API, verifikasi artefak
rilis, dan matriks CI — ada di [TESTING.md](TESTING.md).

## REST API

Server memuat artefak dari `artifacts/` sekali saat startup, lalu melayani skoring.

```powershell
python -m uvicorn spam_call_nn.api:app --host 127.0.0.1 --port 8000
```

| Endpoint | Kegunaan |
| --- | --- |
| `POST /score-call` | skor satu panggilan, balikan keputusan tiga tingkat |
| `POST /score-calls` | skor banyak panggilan sekaligus (maks. 500 per permintaan) |
| `GET /health` | status model dan waktu artefak dibuat |
| `GET /docs` | dokumentasi interaktif (Swagger) |

Kedua endpoint skoring memerlukan header `X-API-Key` bila kunci dikonfigurasi
(lihat bagian Autentikasi dan kuota). `/health` dan `/docs` selalu terbuka.

## Docker

Image tidak membawa model. Direktori `artifacts/` di-mount saat runtime, jadi
artefak harus ada sebelum container dijalankan.

```powershell
# 1) siapkan variabel lingkungan
Copy-Item .env.example .env
# buka .env lalu isi SPAM_CALL_API_KEYS dengan kunci acak

# 2) siapkan artefak model (di host)
.\.venv\Scripts\python.exe -m spam_call_nn.train
#    atau latih di dalam container:
docker compose --profile train run --rm trainer

# 3) jalankan API
docker compose up --build -d
docker compose logs -f api

# 4) hentikan
docker compose down
```

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health | ConvertTo-Json
$body = Get-Content -Raw examples\sample_call.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/score-call -Method Post -Body $body `
  -ContentType 'application/json' -Headers @{ 'X-API-Key' = ($env:SPAM_CALL_API_KEYS -split ',')[0] }
```

| Hal | Detail |
| --- | --- |
| Port | `8000` host ke `8000` container |
| User container | `appuser` (uid 10001), bukan root |
| Worker | 1 proses, karena kuota disimpan di memori proses |
| Artefak model | `./artifacts` di-mount read-only ke `/app/artifacts` |
| Healthcheck | `GET /health` tiap 30 detik, `start-period` 40 detik |
| Rahasia | hanya lewat `.env` (gitignored) atau environment shell |

Bila `artifacts/` belum ada, container gagal saat startup dengan pesan yang
menyuruh menjalankan pelatihan lebih dulu.

## Menjalankan image rilis

Image rilis dibangun job `release` dan diterbitkan ke GHCR. Untuk tag `v0.1.2` tersedia
empat tag: `v0.1.2`, `0.1.2`, `0.1`, dan `latest`. Paketnya publik, jadi image bisa
ditarik tanpa login. Tetap pin versi tertentu — jangan `latest` — di produksi.

```powershell
docker pull ghcr.io/rizqinp2/spam-call-nn:v0.1.2
```

Image tidak membawa model. Bila `artifacts/` belum ada, latih dulu dengan image yang sama:
perintah ini setara dengan service `trainer` di `docker-compose.yml`.

```powershell
docker run --rm `
  -v "${PWD}/artifacts:/app/artifacts" `
  ghcr.io/rizqinp2/spam-call-nn:v0.1.2 `
  python -m spam_call_nn.train
```

Container berjalan sebagai `appuser` (uid 10001), jadi di Linux direktori host perlu bisa
ditulisi. Jalankan dengan uid Anda agar berkas hasil pelatihan tidak dimiliki root:

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/artifacts:/app/artifacts" \
  ghcr.io/rizqinp2/spam-call-nn:v0.1.2 \
  python -m spam_call_nn.train
```

Jalankan API dengan artefak di-mount read-only:

```powershell
docker run -d --name spam-call-api -p 8000:8000 `
  -e SPAM_CALL_API_KEYS="kunci-layanan-a" `
  -v "${PWD}/artifacts:/app/artifacts:ro" `
  ghcr.io/rizqinp2/spam-call-nn:v0.1.2
```

Verifikasi, lalu hentikan:

```powershell
docker logs -f spam-call-api                                   # tunggu "Application startup complete"
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json
python scripts\check_api.py --api-key kunci-layanan-a --wait-seconds 20
docker stop spam-call-api; docker rm spam-call-api
```

| Environment | Default di image | Kegunaan |
| --- | --- | --- |
| `SPAM_CALL_API_KEYS` | kosong | kunci dipisah koma; kosong berarti autentikasi nonaktif |
| `SPAM_CALL_RATE_LIMIT` | `600` | jumlah panggilan per jendela kuota |
| `SPAM_CALL_RATE_WINDOW_SEC` | `60` | panjang jendela kuota, dalam detik |
| `SPAM_CALL_MAX_BATCH_SIZE` | `500` | batas panggilan per `/score-calls` |
| `SPAM_CALL_ARTIFACTS` | `/app/artifacts` | lokasi artefak di dalam container |

Yang perlu diperhatikan saat memakai image rilis:

- Satu proses worker. Kuota disimpan di memori, jadi menambah worker atau replika membuat
  setiap proses punya kuota sendiri.
- Healthcheck memanggil `/health` tiap 30 detik dengan `start-period` 40 detik, sehingga
  container yang gagal memuat model ditandai `unhealthy` lalu di-restart.
- Mount `:ro` mencegah container menulis ulang artefak yang sama.
- Untuk memeriksa daftar tag tanpa menarik image: `docker manifest inspect` atau halaman
  package `ghcr.io/rizqinp2/spam-call-nn` di GitHub.

### Artefak model di rilis

Job `release` juga melampirkan model, sehingga tag bisa dipakai tanpa menunggu pelatihan
sendiri. Setelah image di-push, model dilatih **di dalam image itu** dengan pengaturan
default (80 epoch + early stopping), lalu aset berikut diunggah ke GitHub Release pada tag
tersebut:

| Aset | Isi |
| --- | --- |
| `spam_call_mlp.keras` | bobot model terbaik |
| `preprocessor.joblib` | scaler + one-hot encoder yang sudah di-fit |
| `model_card.json` | threshold keputusan, metrik test, versi Keras, seed, fitur teratas |
| `SHA256SUMS.txt` | checksum ketiga berkas di atas |

Rilis dibuat otomatis bila belum ada (`gh release create --generate-notes`), atau sekadar
menerima aset tambahan bila rilisnya sudah ada (`gh release upload --clobber`). Unduh dan
verifikasi isinya:

```powershell
gh release download v0.1.2 --dir artifacts
Get-Content artifacts\SHA256SUMS.txt
Get-FileHash artifacts\spam_call_mlp.keras -Algorithm SHA256   # hash harus sama
```

Begitu aset ada di `artifacts/`, model rilis langsung dipakai tanpa pelatihan:

```powershell
python -m spam_call_nn.predict --json-file examples\sample_call.json
```

Batasannya: format `.keras` hanya terbaca oleh Keras versi setara. Rilis `v0.1.1` dilatih
dengan Keras 3.16 (Python 3.11) sehingga artefaknya gagal dimuat di venv Python 3.9 yang
memakai Keras 3.10; rilis itu ditandai sebagai pre-release. Sejak `v0.1.2` `keras` dipin di
`requirements.txt` ke 3.10.0, jadi artefak rilis dapat dimuat di venv maupun di image. Bila
pemuatan tetap gagal, `load_artifacts` mencetak peringatan berisi versi pembuat model dan
versi runtime, lalu menyarankan memasang versi yang sesuai atau melatih ulang.

## CI

`.github/workflows/ci.yml` berjalan pada setiap push, pull request, dan manual
(`workflow_dispatch`). Run lama pada ref yang sama dibatalkan otomatis. Status run
terbaru terlihat pada badge di atas.

| Job | Isi |
| --- | --- |
| `lint` | `ruff check` + `ruff format --check` (aturan di `pyproject.toml`, ruff dipin di `requirements-dev.txt`) |
| `test` | matriks Python 3.9 dan 3.11: `compileall` + `pytest` |
| `docker` | build image (BuildKit + cache GitHub Actions), latih model di dalam image, jalankan container, lalu smoke test endpoint |
| `release` | hanya pada tag `v*`: build dan push image ke GHCR, latih artefak model di dalam image, lalu lampirkan artefak beserta checksum ke GitHub Release |

Python 3.9 adalah versi pengembangan lokal, 3.11 adalah versi runtime di image Docker.
Model dibuat di 3.9 dan dimuat di 3.11, jadi keduanya diuji.

Konfigurasi ruff ada di `pyproject.toml`. Dua hal jangan diubah tanpa alasan kuat:

- `target-version = "py39"` bersama `pyupgrade.keep-runtime-typing = true`. Pydantic
  mengevaluasi anotasi saat model dibuat, sehingga `Optional[str]` tidak boleh diubah
  menjadi `str | None`; sintaks itu baru valid di Python 3.10 dan akan membuat
  `spam_call_nn.api` gagal diimpor di 3.9.
- Aturan `B008` diabaikan khusus untuk `spam_call_nn/api.py`, karena FastAPI mewajibkan
  `Depends(...)` sebagai nilai default parameter.

Job `docker` sengaja tidak memakai venv runner untuk melatih model: pelatihan dijalankan
di dalam image (jalur yang sama dengan service `trainer`), lalu container API memakai
artefak tersebut. Satu job itu memverifikasi tiga hal sekaligus — image bisa dibangun,
pelatihan berjalan di dalamnya, dan endpoint benar-benar menjawab. Pemeriksaannya ada di
`scripts/check_api.py` (hanya pustaka standar), sehingga bisa dipakai manual:

```powershell
python scripts\check_api.py --api-key kunci-demo --wait-seconds 20
```

Isi pemeriksaannya: `/health` melaporkan model termuat, `/score-call` memberi keputusan
yang sah dengan probabilitas 0..1, `/score-calls` mengembalikan jumlah dan index yang
cocok, dan permintaan tanpa API key ditolak 401. Bila ada yang gagal, langkah
`Container logs` mencetak `docker logs api`. Model hasil pelatihan CI diunggah sebagai
artefak `model-artifacts` dengan retensi 7 hari.

### Merilis image

Rilis hanya terjadi saat tag `v*` di-push, dan hanya jika job `test` serta `docker` lulus:

```powershell
git tag v0.1.2
git push origin v0.1.2
```

Untuk tag `v0.1.2`, `docker/metadata-action` menghasilkan beberapa tag sekaligus:
`ghcr.io/rizqinp2/spam-call-nn:v0.1.2` (persis nama tag), `:0.1.2`, `:0.1`, dan `:latest`.
Tag yang mengandung tanda hubung seperti `v0.2.0-rc1` tidak mendapat `latest`. Cara
menarik dan menjalankannya ada di bagian
[Menjalankan image rilis](#menjalankan-image-rilis).

Nama image selalu lowercase (`ghcr.io/owner/repo`) karena GHCR menolak nama berhuruf
besar, sementara `github.repository` mempertahankan kapitalisasi. Paket container mewarisi
visibilitas repo saat pertama kali dibuat: karena repo ini publik, paketnya publik dan
bisa ditarik tanpa `docker login`. Bila sebuah paket sudah terlanjur dibuat saat repo
masih privat, visibilitasnya **tidak bisa** diubah lewat REST API — endpoint `PATCH`
mengembalikan 404 untuk tipe `container`. Ubah di halaman package (Danger Zone → Change
visibility), atau hapus paketnya lalu terbitkan ulang dari repo yang sudah publik.

### Proteksi branch `main`

Branch `main` dilindungi dengan tiga required check yang wajib lulus sebelum pull request
bisa digabung: `ruff`, `pytest (Python 3.9)`, dan `pytest (Python 3.11)` — nama-nama ini
harus sama persis dengan `name:` job di `ci.yml`. Aturannya juga menolak `force-push`,
menolak penghapusan branch, dan mewajibkan percakapan review diselesaikan. Karena opsi
*strict* aktif, branch PR harus sudah memuat `main` terbaru sebelum digabung.

Opsi "include administrators" aktif, jadi aturan berlaku juga untuk pemilik repo: push
langsung ke `main` ditolak, dan setiap perubahan harus lewat pull request yang ketiga
check-nya lulus. Penolakan muncul saat push karena required check baru berjalan setelah
commit ter-push ke branch PR. Alur yang dipakai:

```powershell
git switch -c docs/perubahan
# ... commit perubahan ...
git push -u origin docs/perubahan
gh pr create --fill
gh pr merge --squash --delete-branch   # setelah ketiga check hijau
```

GitHub hanya menyediakan proteksi branch untuk repo privat pada paket berbayar, jadi repo
ini dijadikan publik agar aturan tersebut bisa dipakai.

### Dependabot

Pengaturan dependensi ada di `.github/dependabot.yml`, terpisah dari `ci.yml`. Kedua
ekosistem diperiksa mingguan pada Senin dini hari WIB:

| Ekosistem | Jadwal | Perilaku |
| --- | --- | --- |
| `pip` (root) | Senin 02:00 `Asia/Jakarta` | patch dan minor digabung satu grup, maksimum 5 PR terbuka |
| `github-actions` | Senin 02:30 `Asia/Jakarta` | semua action digabung satu grup, maksimum 5 PR terbuka |

Kenaikan major `tensorflow`, `scikit-learn`, dan `pandas` sengaja diabaikan untuk *version
updates*, karena pin di `requirements.txt` memilih versi yang masih menyediakan wheel untuk
Python 3.9. `keras` diperlakukan lebih ketat: minor **dan** major diabaikan, sebab mulai Keras
3.11 interpreter harus Python >=3.10 sehingga job `pytest (Python 3.9)` gagal, dan format
`.keras` tidak kompatibel antar-versi minor. Patch `3.10.x` tetap dibiarkan masuk. Pengabaian
itu hanya berlaku untuk version updates, sehingga advisory keamanan tetap menghasilkan PR. Pengelompokan dan batas 5 PR dipakai karena setiap PR Dependabot
menjalankan CI penuh, termasuk build image Docker. Prefix commit-nya `deps` untuk pip dan
`ci` untuk actions.

Bila konfigurasi salah, GitHub **tidak** menggagalkan CI; kesalahannya muncul di
*Insights → Dependency graph → Dependabot*. Untuk memeriksa lebih awal tanpa menunggu
jadwal, buka halaman itu lalu tekan *Check for updates*.

PR dari Dependabot mengikuti aturan yang sama dengan PR lain: ketiga required check harus
hijau dan penggabungan hanya bisa dengan squash.

Contoh pemanggilan:

```powershell
$body = Get-Content -Raw examples\sample_call.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/score-call -Method Post -Body $body -ContentType 'application/json'
```

```json
{
  "decision": "BLOCK",
  "spam_probability": 0.998,
  "thresholds": { "block": 0.3357, "review": 0.1077 },
  "model_created_at": "2026-12-06T08:18:03+00:00",
  "api_version": "0.1.0"
}
```

Arti keputusan:

| Keputusan | Syarat | Tindakan sistem |
| --- | --- | --- |
| `BLOCK` | probabilitas >= threshold block (target presisi 0.95) | tolak panggilan |
| `REVIEW` | probabilitas >= threshold review (target presisi 0.70) | minta verifikasi: tantangan IVR atau antrean tinjauan |
| `ALLOW` | probabilitas < threshold review | sambungkan seperti biasa |

Kedua threshold diturunkan dari kurva presisi-recall pada set validasi dan disimpan
di `artifacts/model_card.json` pada kunci `thresholds`. Field `decision_threshold`
dipertahankan sebagai alias threshold block agar pembaca model card versi lama tetap jalan.

### Batch

```powershell
$body = Get-Content -Raw examples\sample_calls_batch.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/score-calls -Method Post -Body $body -ContentType 'application/json'
```

```json
{
  "count": 3,
  "counts": { "BLOCK": 1, "REVIEW": 1, "ALLOW": 1 },
  "results": [
    { "index": 0, "decision": "BLOCK", "spam_probability": 0.9991 },
    { "index": 1, "decision": "REVIEW", "spam_probability": 0.2848 },
    { "index": 2, "decision": "ALLOW", "spam_probability": 0.0886 }
  ],
  "thresholds": { "block": 0.3357, "review": 0.1077 },
  "model_created_at": "2026-12-06T08:18:03+00:00",
  "api_version": "0.1.0"
}
```

Batas ukuran default 500 panggilan per permintaan dan bisa diubah lewat environment
`SPAM_CALL_MAX_BATCH_SIZE`. Permintaan kosong, melebihi batas, atau memuat satu record
tidak valid ditolak dengan status 422. Seluruh batch diproses dalam satu forward pass,
jadi biaya per panggilan jauh lebih kecil dibanding memanggil `/score-call` berulang.

### Autentikasi dan kuota

Kunci API diatur lewat environment `SPAM_CALL_API_KEYS` (dipisahkan koma, satu kunci
per klien):

```powershell
$env:SPAM_CALL_API_KEYS = "kunci-layanan-a,kunci-layanan-b"
$env:SPAM_CALL_RATE_LIMIT = "600"        # unit panggilan per jendela
$env:SPAM_CALL_RATE_WINDOW_SEC = "60"
python -m uvicorn spam_call_nn.api:app --host 127.0.0.1 --port 8000
```

```powershell
$body = Get-Content -Raw examples\sample_call.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/score-call -Method Post -Body $body `
  -ContentType 'application/json' -Headers @{ 'X-API-Key' = 'kunci-layanan-a' }
```

| Perilaku | Detail |
| --- | --- |
| Kunci tidak dikirim atau salah | `401` dengan header `WWW-Authenticate: X-API-Key` |
| `SPAM_CALL_API_KEYS` kosong | autentikasi nonaktif, semua pemanggil dianggap `anonymous` (hanya untuk pengembangan lokal) |
| Kuota habis | `429` dengan `Retry-After` dan `X-RateLimit-*` |
| Satuan kuota | jumlah panggilan, bukan jumlah request: batch 300 record memakai 300 unit |
| `/health` | selalu publik dan tidak memakan kuota |

Setiap respons skoring membawa `X-RateLimit-Limit`, `X-RateLimit-Remaining`, dan
`X-RateLimit-Reset` (detik sampai kuota kembali). Kunci tidak pernah ditulis ke log;
yang dicatat hanya fingerprint SHA-256 pendek, dan perbandingan kunci memakai
`secrets.compare_digest`.

Kuota disimpan di memori proses. Bila API dijalankan dengan beberapa worker atau
lebih dari satu instance, hitungan harus dipindah ke Redis agar kuota berlaku global.

Input divalidasi ketat: field tak dikenal, nilai di luar rentang, atau `number_type`
di luar skema ditolak dengan status 422. Bila artefak belum ada, startup gagal dengan
pesan yang menyuruh menjalankan pelatihan lebih dulu.

## Skema kolom dataset

| Kolom | Tipe | Keterangan |
| --- | --- | --- |
| `call_duration_sec` | numerik | durasi panggilan (detik) |
| `calls_last_7d` | numerik | jumlah panggilan dari nomor ini dalam 7 hari |
| `calls_last_30d` | numerik | jumlah panggilan dalam 30 hari |
| `unique_contacts_last_7d` | numerik | banyak nomor tujuan berbeda dalam 7 hari |
| `missed_call_ratio` | numerik 0–1 | proporsi panggilan tidak terjawab |
| `hour_of_day` | numerik 0–23 | jam panggilan dimulai |
| `reports_last_30d` | numerik | jumlah laporan pengguna atas nomor ini |
| `number_type` | kategori | `mobile`, `landline`, `voip`, `international`, `unknown` |
| `is_first_time_caller` | 0/1 | nomor belum pernah dihubungi |
| `caller_id_verified` | 0/1 | identitas pemanggil terverifikasi |
| `ivr_detected` | 0/1 | terdeteksi mesin penjawab otomatis |
| `sequential_number_pattern` | 0/1 | nomor berpola berurutan (indikasi auto-dialer) |
| `sms_followup` | 0/1 | ada SMS susulan setelah panggilan |
| `answered_before` | 0/1 | pengguna pernah mengangkat panggilan dari nomor ini |
| `is_spam` | 0/1 | label target |

## Struktur

```
spam_call_nn/
  schema.py    # daftar kolom + tipe fitur
  config.py    # TrainConfig
  data.py      # data sintetis, loader CSV, split stratified
  features.py  # ColumnTransformer (scaling + one-hot)
  model.py     # arsitektur MLP + class weight
  scoring.py   # probabilitas, permutation importance
  metrics.py   # pemilihan threshold presisi-tinggi + ringkasan metrik
  decision.py  # kebijakan tiga tingkat BLOCK / REVIEW / ALLOW
  security.py  # API key (X-API-Key) + rate limit in-memory per pemanggil
  train.py     # entry point pelatihan
  predict.py   # entry point inferensi
  api.py       # REST API (FastAPI)

examples/
  sample_calls.csv        # 6 panggilan tanpa label untuk demo batch
  sample_call.json        # contoh yang berakhir BLOCK
  sample_call_review.json # contoh yang berakhir REVIEW
  sample_calls_batch.json # tiga panggilan untuk demo /score-calls

tests/
  test_pipeline.py   # smoke test pipeline
  test_decision.py   # batas dan fallback kebijakan tiga tingkat
  test_security.py   # API key dan sliding-window rate limiter
  test_api.py        # endpoint, validasi input, auth, kuota, dan /health

scripts/
  check_api.py       # smoke test HTTP endpoint (dipakai CI dan manual)

.github/
  workflows/ci.yml   # lint + pytest (3.9 & 3.11) + build image + smoke test

.pre-commit-config.yaml  # hook ruff-check dan ruff-format
.gitattributes           # normalisasi line ending (LF)
requirements-dev.txt     # pin ruff dan pre-commit untuk pengembangan
TESTING.md               # panduan menjalankan pengujian
```

## Artefak hasil pelatihan

`artifacts/` berisi:

- `spam_call_mlp.keras` — bobot model terbaik (berdasarkan `val_auc`)
- `preprocessor.joblib` — scaler + one-hot encoder yang sudah di-fit
- `model_card.json` — threshold keputusan, metrik test, versi Keras, seed,
  dan daftar fitur paling berpengaruh

## Konsekuensi metrik

- `false_positive` = panggilan sah diblokir → paling mahal, karena itu threshold
  dipilih dari kurva presisi-recall dengan target presisi (default 0.95), bukan 0.5.
- `false_negative` = spam lolos → ditangani sebagai antrean tinjauan, bukan blokir otomatis.
