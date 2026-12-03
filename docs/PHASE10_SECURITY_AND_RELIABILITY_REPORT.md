# Phase 10H: Security and Reliability Review

Scope: a local, single-user research application (Streamlit on localhost) that reads project files and
accepts audio uploads. There is no authentication or network service beyond localhost, by design.

## 1. Findings and fixes

| # | Area | Finding | Severity | Status |
|---|---|---|---|---|
| 1 | Upload file names (`dashboard/services.py: store_upload`) | The sanitiser kept dots, so `".."`, `"..."` resolved to directories and `"nul"` wrote to the Windows NUL device. Names over about 250 characters crashed the write. In the app, Streamlit's uploader restricts extensions and `validate_upload` runs first, so exploitation needed a crafted request; still a real defect | medium | **fixed**: `safe_upload_name` keeps only `[A-Za-z0-9_-]` from the stem (max 80 characters), requires a supported audio extension, prefixes `upload_` (never a device name, never dots only), and `store_upload` refuses any path whose resolved parent is not the upload subfolder. Tests: `test_upload_names_cannot_escape_or_hit_devices` (CON, NUL, 300-character names, `..\..\`, absolute Windows and POSIX paths, `.wav`) |
| 2 | Audio segment cache (`dashboard/state.py`) | Up to 16 cached segments of up to 120 s. At 250 kHz (one sperm-whale file) that is about 120 MB each, about 1.9 GB worst case | low | **fixed**: `max_entries=6` |
| 3 | Phase 10 test harness | Writing an OGG file in one `soundfile.write` call overflowed the stack (Windows libsndfile/Vorbis) and killed the audit process | audit tooling only | fixed in `phase10_audit.py` (block writes). The dashboard never writes OGG, and reading OGG uploads was tested end to end |

## 2. Verified behaviour

| Check | Result | Evidence |
|---|---|---|
| Upload validation: unsupported type, empty, corrupt, under 5 s, under 16 kHz, digital silence, NaN samples | rejected with a readable reason | unit tests; Phase 10 pipeline case 7 |
| Upload size | Streamlit `maxUploadSize = 200` MB plus `validate_upload` limit of 200 MB; duration limit 3 h | config + code |
| Large files | decoded in 300 s segments by the worker; the 47 min file peaked at 320 MB in the dashboard process | pipeline case 5 |
| Upload isolation | stored under `outputs/dashboard_uploads/<sha256 prefix>/`; never under `data/` | test |
| Cleanup safety | `clear_uploads` deletes only a folder named `dashboard_uploads` that is not inside `data/`; a test checks a file in `data/` survives | test |
| Subprocess | fixed argument list (no shell), 1800 s timeout, stderr summarised in the UI | `services.TFBridge.run` |
| Missing TensorFlow env or checkpoint | `TFBridge.available()` reports it; uploads and on-demand XAI show "Not available: ..."; other pages work | test; case 7 |
| Missing or malformed artefacts | `DataUnavailable` with the file name (missing file, invalid JSON, missing columns); pages show `st.error`, not a traceback | tests |
| Caches | on-demand XAI cache pruned to 200 files; XAI arrays (32) and segments (6) bounded | code |
| Export paths | PDFs go to `outputs/dashboard_exports/oceansentinel_report_<timestamp>.pdf`; names contain no user input | code |
| HTML injection | custom HTML components escape their text (`html.escape`); user file names are shown via Streamlit markdown, which does not render raw HTML | code review |
| Temporary files | Phase 10 temporary audio in `outputs/phase10_tmp/` (removable); the worker writes only its `--out` file | code |

## 3. Remaining risks (accepted for a local research tool)

* No authentication: do not expose the server on a network (`streamlit run` binds to localhost).
* Uploaded audio stays on disk until "Delete all dashboard uploads" is used.
* Concurrent uploads of the same content share a folder (same hash); results are deterministic, so this is
  harmless.
* A decoder bug in libsndfile for a crafted file could crash the worker. It runs as a separate process, so
  the dashboard reports the failure and stays up.
