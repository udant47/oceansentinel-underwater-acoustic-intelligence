# OceanSentinel demo guide (5-7 minutes)

Uses only real project data. Before you start:
* Check that `.venv` and `.venv-tf` exist.
* Optional: warm the XAI cache by computing the example in step 9 once beforehand.

**Say this once at the start:**
* "Predictions" are model outputs.
* "Annotations" are human labels; green bars in charts.
* Training recordings are deliberately not scored.

| # | Time | Do | Show / say |
|---|---|---|---|
| 1 | 0:00 | `.venv\Scripts\python -m streamlit run src/oceansentinel/dashboard/app.py`, open http://localhost:8501 | starts in about 4 s; a local research tool analysing archived recordings, not live monitoring |
| 2 | 0:20 | **Overview** | 113 recordings, 8.44 h; 59 scored recordings (15,155 windows); 112 SRKW events (predictions); 6,169 unfamiliar windows; 8,290 anomalous windows. The System cards show the frozen model and Perch availability |
| 3 | 1:00 | **Recordings** → search `1562337136_0005` → select the row | Pod.Cast validation recording: metadata, QC, audio player, waveform and spectrogram; green bars = verified SRKW call annotations |
| 4 | 1:40 | **Acoustic Timeline** (opens on this val recording by default) | top: p(SRKW), unfamiliarity and anomaly score with dashed thresholds; bottom tracks: verified annotations (green, human), SRKW events (cyan, model), unfamiliar (purple), anomaly (orange). Zoom with the range slider; filter the event score |
| 5 | 2:30 | Select the SRKW event `val-srkw-0002` in the table → *Open in the Event Explorer* | event 6-19 s, event score 0.998 (a model score, not a probability), overlapping annotation `toothed_whale` |
| 6 | 2:50 | Event Explorer: play the audio; point at the spectrogram | dashed lines = refined boundaries, dotted = raw window span; state strip below; "why these boundaries" table (what stopped the start and end) |
| 7 | 3:30 | **Acoustic Timeline** → test humpback recording `211026-133018-OS-humpback-47min-clip` | many purple unfamiliar segments: humpback calls the SRKW classifier would accept are rejected as unfamiliar. Cyan events here are presumed false alarms; humpback is shown as annotation only (no humpback detector) |
| 8 | 4:10 | **Anomaly Detection** → rank by anomaly events → select a row (e.g. `val-anom-0011`) | score vs threshold 53.16; the 20 nearest background windows with recordings and labels; anomaly ≠ species. Test background flags 12 % vs 2.6 % on validation, so thresholds need recalibration |
| 9 | 5:00 | **Explainable AI** → saved window `test-hb_fp_call-046` (humpback, p = 0.80) | cyan boxes = the 12.5 % of cells whose removal changes the score most; removing them gives p 0.001. Model influence, not biology. Optional: *Explain a window on demand*, about 20 s on CPU, cached after |
| 10 | 5:40 | XAI → *Evaluation and sanity checks* | deletion: top cells → median p 0.019 vs random 0.97 (48 windows, 18 recordings); the noise-floor masking that was found faulty is shown as superseded |
| 11 | 6:00 | **Analytics** → *Measured performance* | validation and test side by side, e.g. classifier test PR-AUC 0.918, event F1 0.426 at IoU 0.3 |
| 12 | 6:30 | **Reports** → choose the val recording → Build PDF → Download | CSV and PDF labelled as model predictions, with a limitations section (about 4 s) |

**If something fails during the demo:**
* "Perch inference unavailable" means `.venv-tf` or `checkpoints/perch` is missing; every other page still
  works.
* For an upload demo, use a short WAV or FLAC excerpt of a project recording; about 10 s for 30 s of audio.
