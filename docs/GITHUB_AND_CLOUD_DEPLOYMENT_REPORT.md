# GitHub and cloud deployment report

Date: 2026-12-03. Companion audit: `docs/DEPLOYMENT_REPOSITORY_AUDIT.md`.

## 1. Summary

| Item | Value |
|---|---|
| GitHub repository | https://github.com/udant47/oceansentinel-underwater-acoustic-intelligence (public) |
| Release commit | `7821d7fcff662b5e1755a2f76489d9c46012b730` "Prepare OceanSentinel for public release and cloud deployment" (this report follows in a second commit) |
| Branch | `main` (GitHub default branch). The local branch was renamed from `master` before the first commit; nothing was rewritten and nothing was force-pushed. |
| Files committed | 543 |
| Repository size | 138.4 MB of files; 114.3 MiB as compressed git objects. Largest file 19.9 MB (`data/embeddings/perch/train.h5`); no file over 50 MB; no Git LFS. |
| Deployment platform | Streamlit Community Cloud |
| Live URL | https://oceansentinel.streamlit.app |
| Deployment status | **deployed and verified live** (section 4), in precomputed-results mode |

## 2. Excluded from git

Details, sizes and how to rebuild each item: `docs/DEPLOYMENT_REPOSITORY_AUDIT.md`, section 3.
* `.venv/` (5.42 GB) and `.venv-tf/` (2.00 GB).
* `checkpoints/`: Perch 410 MB, AST 346 MB, PANNs 327 MB.
* `data/raw/` except six demo clips: 2.06 GB.
* AST, PANNs and other Perch embedding stores and intermediate experiment stores: about 114 MB.
* `data/synthetic/`.
* Logs, experiment run records, dashboard runtime folders, `outputs/phase10_tmp/`.
* Machine-specific reports and download ledgers.
* Caches and any secrets files (none exist).

## 3. Dependency configuration

| File | Use |
|---|---|
| `deploy/streamlit_app.py` | Cloud main file. It adds `src/` to `sys.path` and runs `src/oceansentinel/dashboard/app.py` unchanged. |
| `deploy/requirements.txt` = `requirements-cloud.txt` | 15 pinned packages: streamlit 1.52.2, plotly 6.5.0, pandas 2.3.3, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, joblib 1.6.0, threadpoolctl 3.8.0, h5py 3.16.0, soundfile 0.14.0, matplotlib 3.11.2, pillow 12.3.0, pyarrow 26.0.1, PyYAML 6.0.4, psutil 7.2.2. No TensorFlow or PyTorch. |
| Python | 3.11 (selected in the Cloud advanced settings) |
| Secrets | none needed, none configured |
| Local installation | unchanged: `requirements.txt` + `requirements/torch.txt` + `requirements/dashboard.txt` in `.venv`; `requirements/perch-tf.txt` in `.venv-tf` |

The cloud file sits in `deploy/` because Community Cloud uses the requirements file next to the entrypoint
before the root one. The root `requirements.txt` is the local framework-free base and lacks the dashboard
packages. `tests/test_cloud_deployment.py` keeps the two cloud files identical.

## 4. Live verification (https://oceansentinel.streamlit.app, 2026-12-03 ~11:45-11:50 UTC)

| Page | Checked | Result |
|---|---|---|
| Overview | KPI cards, charts, system cards | 113 recordings, 8.44 h; 59 scored (15,155 windows); 112 SRKW events; 6,169 unfamiliar windows; 8,290 anomalous windows. These match the local app. The Perch card reads "unavailable" with the local-installation note. |
| Recordings | search filter, row selection, audio, waveform, spectrogram, upload tab | Search `1562337136_0005` → 1 of 113. Selecting it shows metadata (val, CC BY-NC-SA 4.0, 20 kHz), a 30 s audio player, waveform and spectrogram with annotations. The upload tab shows "Not available in this installation: TensorFlow environment not found..." and no uploader. |
| Acoustic Timeline | default val recording, score tracks, filters | p(SRKW), unfamiliarity and anomaly tracks with thresholds; event-type and score filters shown |
| Event Explorer | default event | `val-srkw-0002` (6.0-19.0 s, score 0.998, annotation toothed_whale), audio player and spectrogram |
| Anomaly Detection | charts, ranking, row selection | Score distribution and flag rates shown. Selecting a ranked event computes 20 nearest background windows live ("20th-neighbour distance = 81.60 (equals the stored score 81.60...)"). Audio for that non-demo recording is reported as not in this installation. |
| Explainable AI | saved explanations | 74 saved windows; `test-hb_fp_call-046` shows p 0.800 → 0.001 after deletion, spectrogram with top cells and occlusion map. On-demand tab shows the local-installation note. |
| Analytics | model outputs tab | window states, p(SRKW) distribution, events per split and per date render |
| Reports | event table, CSV, PDF | 112 SRKW events selected. **Build PDF report** produced a 556 kB PDF and a Download PDF button. The CSV and PDF media requests returned HTTP 200. |

* **Navigation:** all 8 sidebar pages opened by URL and by sidebar.
* **Browser console:** the only errors were HTTP 404s for `/<page>/_stcore/health` and `/<page>/_stcore/host-config`.
  The Streamlit frontend probes those when a page is opened by deep link, then succeeds at `/_stcore/...` (200).
  There were no application errors or exceptions on any page.
* **Cloud logs:** only the app owner can open them (share.streamlit.io → Manage app). I could not inspect
  them. The app built and served every page without an error message.
* **Uploads:** not supported in the cloud, by design. The page says so before any file is accepted, so
  nothing is written on the server.

Before deployment the same publish set was checked in a clean folder with a fresh Python 3.11 venv holding
only the cloud requirements:
* AppTest of all 8 pages through the wrapper: 0 exceptions, 0 errors.
* Peak server memory after visiting every page: about 284 MB.

## 5. Features in the cloud demo

* All eight pages on the saved held-out outputs: 59 recordings, 15,155 windows, Phase 6 events, Phase 7
  anomaly scores and events, and 74 saved Phase 8 explanation windows with the evaluation tab.
* Live kNN neighbour lookup for anomalies, using the published Perch train embeddings and the frozen detector.
* Audio playback and spectrograms for six published Orcasound Pod.Cast clips: 3 validation and 3 test,
  including the default timeline recording and the default event.
* Filters, the timeline, the event explorer, analytics, and CSV/PDF reports.

## 6. Features that need the full local installation

* **New-upload analysis.** It needs Perch 2.0: TensorFlow 2.22 in `.venv-tf` plus the 407 MB checkpoint.
* **On-demand explanations**, about 20 s per window with Perch.
* **Audio and spectrograms for the other 107 recordings.** The full dataset is 2.06 GB and is fetched by
  `scripts/dataset_acquire.py`.
* **Re-running any phase:** embedding extraction, training, evaluation, or the Phase 10 audit pipeline stage.

The cloud app never substitutes another model. These features show "Not available in this installation"
with a pointer to the README.

## 7. Cloud resource limitations

* Perch cannot be deployed on Community Cloud:
  * the checkpoint is over GitHub's 100 MB file limit;
  * TensorFlow adds about 1.6 GB to the environment;
  * Perch inference would need about 2 GB of RAM next to the app, against the platform's shared limit of a few GB.
* Community Cloud apps sleep after a period without traffic. The first visit after sleeping wakes the app
  and takes longer; the first full render took about 19 s in the clean-environment test.
* Reports built in the cloud are written to the container's temporary `outputs/dashboard_exports/`. They
  are lost on restart, which is fine because they are offered as downloads.

## 8. Remaining issues and decisions

* **Code licence:** none chosen yet, so default copyright applies to the code. The demo recordings keep
  CC BY-NC-SA 4.0. Add a `LICENSE` file once you decide.
* **Cloud logs:** please check them once in Manage app. I could not access them.
* **Deep-link 404 probes:** harmless console messages, described in section 4.
* **The commit author e-mail** is the local git identity configured on this machine. You can turn on GitHub's
  "keep my email private" setting for future commits if you prefer.
* **Repository settings:** the GitHub description and topics are empty; add them under the repository's
  "About" settings.
* Local cleanup candidates from Phase 10 (pip cache 3.5 GB, `outputs/phase10_tmp/`, the PANNs checkpoint)
  are still waiting for your approval. Nothing was deleted.
