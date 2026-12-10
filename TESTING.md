# Pengujian

Panduan menjalankan pengujian untuk proyek deteksi spam panggilan. Semua angka di bawah
diukur di lingkungan pengembangan Python 3.9.6 dengan `pytest` 8.x.

Ringkasan: ada **41 test** yang selesai dalam **±15 detik**, dan suite ini **tidak butuh
artefak terlatih**. Model 1 epoch dibuat di dalam test, sedangkan test API memakai service
palsu melalui `TestClient`.

| Hal | Nilai |
| --- | --- |
| Jumlah test | 41 |
| Durasi suite penuh | ±15 detik |
| Butuh `artifacts/` | tidak |
| Menulis ke disk | hanya `tmp_path` dan `monkeypatch`, tidak menyentuh `artifacts/` |
| Versi Python yang diuji | 3.9 (venv) dan 3.11 (image Docker) |

## Prasyarat

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Contoh perintah di dokumen ini memanggil interpreter venv secara langsung
(`.\.venv\Scripts\python.exe`) agar bisa dijalankan tanpa mengaktifkan venv lebih dulu.
Bila venv sudah aktif, ganti dengan `python`.

Konfigurasi pytest ada di `pyproject.toml`: `testpaths = ["tests"]`, `pythonpath = ["."]`,
dan `addopts = "-ra"`. Karena itu pytest cukup dijalankan dari root repo.

## Peta modul ke test

| File test | Modul yang diuji | Yang dibuktikan | Jumlah |
| --- | --- | --- | --- |
| `tests/test_pipeline.py` | `data`, `features`, `model`, `metrics` | split lengkap dan stratified, probabilitas 0..1, threshold mencapai target presisi, total confusion matrix | 4 |
| `tests/test_pipeline.py` | `predict` | catatan versi Keras kosong saat versi sama, memuat kedua versi saat berbeda, pesan gagal muat menyebut versi pembuat model | 3 |
| `tests/test_decision.py` | `decision` | urutan band dan batas bawah inklusif, `decide_many` + `counts` mencakup semua band, threshold dibaca dari model card, kartu lama tetap jalan, threshold terbalik ditolak | 5 |
| `tests/test_security.py` | `security` | `parse_api_keys` melewati entri kosong, store nonaktif menganggap semua `anonymous`, store aktif hanya menerima kunci terdaftar, limit lalu blokir, satuan kuota = jumlah panggilan, kuota pulih setelah jendela, kuota terpisah per pemanggil, konfigurasi tidak valid ditolak | 8 |
| `tests/test_api.py` | `api` | band keputusan (parametris), urutan kolom payload, validasi 422 (tipe nomor tak dikenal, field hilang, nilai di luar rentang), `count`/`counts`/`index` batch, satu forward pass, list kosong, melebihi batas ukuran, item tidak valid, `/health`, 401 tanpa kunci, batch juga butuh kunci, `/health` tetap publik, header kuota, 429 + `Retry-After`, batch memakai kuota per panggilan | 21 |
| — | `scripts/check_api.py` | smoke test HTTP nyata; dijalankan manual atau oleh CI, bukan bagian dari pytest | — |

Total 4 + 3 + 5 + 8 + 21 = **41**.

## Menjalankan test

```powershell
# seluruh suite
.\.venv\Scripts\python.exe -m pytest -q

# satu modul
.\.venv\Scripts\python.exe -m pytest tests/test_api.py -q

# memilih berdasarkan kata kunci (nama file, kelas, atau nama test)
.\.venv\Scripts\python.exe -m pytest -k "limiter" -q
#   -> 3 passed, 5 deselected in 0.04s

.\.venv\Scripts\python.exe -m pytest -k "keras or threshold" -q

# satu test spesifik
.\.venv\Scripts\python.exe -m pytest tests/test_api.py::test_batch_rejects_payload_over_size_limit -v

# berhenti pada kegagalan pertama, plus 5 test paling lambat
.\.venv\Scripts\python.exe -m pytest -x -q --durations=5
```

Angka yang bisa dipakai sebagai pembanding:

```text
41 tests collected in 30.40s      # --collect-only, import TensorFlow ikut terhitung
41 passed in 14.59s               # suite penuh
```

## Uji end-to-end API (tanpa Docker)

Unit test memakai service palsu, jadi langkah ini yang membuktikan model betulan menyatu
dengan FastAPI.

```powershell
# 1) artefak. --epochs kecil cukup untuk pengujian; default 80 epoch.
.\.venv\Scripts\python.exe -m spam_call_nn.train --epochs 5

# 2) jalankan server dengan auth dan kuota kecil agar 429 mudah dipicu
$env:SPAM_CALL_API_KEYS = "kunci-demo"
$env:SPAM_CALL_RATE_LIMIT = "10"
$env:SPAM_CALL_RATE_WINDOW_SEC = "60"
.\.venv\Scripts\python.exe -m uvicorn spam_call_nn.api:app --host 127.0.0.1 --port 8000
```

Di terminal lain:

```powershell
.\.venv\Scripts\python.exe scripts\check_api.py --api-key kunci-demo --wait-seconds 20
```

Urutan pemeriksaan skrip tersebut:

1. `/health` mengembalikan `status = ok` dan `model_loaded = true`.
2. `/score-call` memberi keputusan sah, probabilitas 0..1, dan `review <= block`.
3. `/score-calls` mengembalikan `count`, `counts`, dan `index` yang berurutan.
4. Tanpa `X-API-Key`, `/score-call` ditolak 401.

Opsi yang tersedia: `--base-url`, `--api-key`, `--wait-seconds`, `--skip-auth-check`
(lewati pemeriksaan 401 bila server sengaja dijalankan tanpa kunci).

Panggilan manual:

```powershell
$body = Get-Content -Raw examples\sample_call.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/score-call -Method Post -Body $body `
  -ContentType 'application/json' -Headers @{ 'X-API-Key' = 'kunci-demo' }

$batch = Get-Content -Raw examples\sample_calls_batch.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/score-calls -Method Post -Body $batch `
  -ContentType 'application/json' -Headers @{ 'X-API-Key' = 'kunci-demo' }
```

Memicu 429: ulangi `/score-call` 11 kali dengan `SPAM_CALL_RATE_LIMIT = 10`, lalu periksa
`Retry-After` serta `X-RateLimit-Remaining` pada respons.

Variabel lingkungan yang memengaruhi hasil pengujian:

| Variabel | Default | Pengaruh saat menguji |
| --- | --- | --- |
| `SPAM_CALL_API_KEYS` | kosong | kosong berarti auth nonaktif, semua pemanggil `anonymous` |
| `SPAM_CALL_RATE_LIMIT` | `600` | kecilkan untuk menguji 429 dengan cepat |
| `SPAM_CALL_RATE_WINDOW_SEC` | `60` | pendekkan untuk melihat kuota pulih |
| `SPAM_CALL_MAX_BATCH_SIZE` | `500` | kecilkan untuk menguji 422 tanpa mengirim 501 record |
| `SPAM_CALL_ARTIFACTS` | `artifacts` | arahkan ke direktori artefak lain |

## Uji artefak dan inferensi

```powershell
.\.venv\Scripts\python.exe -m spam_call_nn.predict --json-file examples\sample_call.json
.\.venv\Scripts\python.exe -m spam_call_nn.predict --json-file examples\sample_call_review.json
.\.venv\Scripts\python.exe -m spam_call_nn.predict --csv examples\sample_calls.csv --out artifacts\scored.csv
```

Pembanding kebenaran hasil ada di `artifacts/model_card.json`: kunci `thresholds` (block dan
review), `test_metrics`, `keras_version`, dan `epochs_run`. Bila probabilitas bergeser jauh
dari nilai di model card, curigai data atau versi Keras, bukan kode keputusan.

Menguji artefak dari GitHub Release:

```powershell
gh release download v0.1.2 --dir artifacts
Get-Content artifacts\SHA256SUMS.txt
Get-FileHash artifacts\spam_call_mlp.keras -Algorithm SHA256   # bandingkan dengan isi SHA256SUMS.txt
.\.venv\Scripts\python.exe -m spam_call_nn.predict --json-file examples\sample_call.json
```

## Lint dan format

Lint bukan bagian dari pytest, tetapi wajib hijau di CI:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
pre-commit run --all-files
```

`pre-commit` butuh repo git. Nilai `rev` di `.pre-commit-config.yaml` harus sama dengan pin
`ruff` di `requirements-dev.txt`, kalau tidak hasil hook dan CI bisa berbeda.

## Menguji image Docker

Cara ini butuh engine Docker yang sehat:

```powershell
docker build -t spam-call-api:local .

# latih di dalam image (uid host agar artifacts/ bisa ditulisi)
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp `
  -v "${PWD}/artifacts:/app/artifacts" spam-call-api:local `
  python -m spam_call_nn.train --epochs 10

# jalankan API, lalu smoke test
docker run -d --name spam-call-api -p 8000:8000 -e SPAM_CALL_API_KEYS=kunci-demo `
  -v "${PWD}/artifacts:/app/artifacts:ro" spam-call-api:local
.\.venv\Scripts\python.exe scripts\check_api.py --api-key kunci-demo --wait-seconds 60
docker logs spam-call-api; docker rm -f spam-call-api
```

Alternatif lewat compose:

```powershell
docker compose --profile train run --rm trainer
docker compose up --build -d
```

Bila engine Docker lokal bermasalah, lompati bagian ini dan andalkan job `docker` di CI —
job itu menjalankan urutan yang sama (build, latih di dalam image, jalankan container,
smoke test).

## Apa yang dijalankan CI

| Job | Isi | Kapan |
| --- | --- | --- |
| `lint` | `ruff check .` dan `ruff format --check .` | setiap push dan PR |
| `test` | matriks Python 3.9 (ubuntu-22.04) dan 3.11: `compileall`, lalu `pytest -q` | setiap push dan PR |
| `docker` | build image, latih `--epochs 10` di dalam image, jalankan container, `check_api.py` | setelah `test` dan `lint` lulus |
| `release` | hanya tag `v*`: build dan push image ke GHCR, latih artefak dengan pengaturan default, lampirkan ke GitHub Release | push tag |

Memantau hasil:

```powershell
gh run list --limit 5
gh run watch <run-id> --exit-status
gh run view <run-id> --log-failed
```

Uji di **dua versi Python** bukan formalitas. Artefak `.keras` tidak kompatibel antar-versi
minor Keras, dan masalah itu dulu hanya muncul di kombinasi venv 3.9 (Keras 3.10) versus image
3.11 (Keras 3.16). Karena `keras` dipin di `requirements.txt`, kedua sisi memakai versi yang
sama.

## Cakupan (coverage)

`pytest-cov` belum terpasang dan tidak ada di `requirements-dev.txt`. Bila perlu:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest-cov
.\.venv\Scripts\python.exe -m pytest --cov=spam_call_nn --cov-report=term-missing -q
```

## Catatan dan masalah yang sering muncul

| Gejala | Sebab dan solusi |
| --- | --- |
| `Artefak belum ada di artifacts. Jalankan pelatihan lebih dulu.` | Jalankan `python -m spam_call_nn.train`, atau arahkan `SPAM_CALL_ARTIFACTS` ke direktori yang benar |
| `Model ... gagal dimuat ... Pasang keras==...` | Versi Keras pembuat model berbeda dari runtime. Pasang versi yang disebut, atau latih ulang model |
| Argumen `--json` kehilangan tanda kutip | Perilaku PowerShell. Pakai `--json-file`, atau jalankan dari cmd.exe |
| `pre-commit` gagal karena `.git` tidak ada | Hook butuh repo git; jalankan `pre-commit install` di dalam clone |
| Test memakan waktu lama saat collect | Import TensorFlow ikut terhitung. Ini normal; durasi sebenarnya terlihat pada `41 passed in ...` |

Pemeriksaan sintaks cepat tanpa menjalankan test:

```powershell
.\.venv\Scripts\python.exe -m compileall -q spam_call_nn tests scripts
```
