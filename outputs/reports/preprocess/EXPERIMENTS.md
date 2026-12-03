# Preprocessing experiments (train/val and non-supervised data only; test untouched)

## A. Channel handling

Humpback: median event-band SNR per method (dB). Vessels: passage contrast, p95-p10 of 1 s RMS in 10-1000 Hz (dB).

| recording | split | corr | level diff dB | chosen | per-method result |
|---|---|---|---|---|---|
| OS_10_03_2021_19_34_00_ | val | 1.0 | 0.35 | mean | {'left': 6.38, 'right': 6.38, 'mean': 6.38, 'energy_select': 6.38} |
| OS_10_28_2021_18_54_00_ | train | 1.0 | 0.34 | mean | {'left': 8.14, 'right': 8.14, 'mean': 8.14, 'energy_select': 8.14} |
| OS_10_28_2021_19_24_00_ | train | 1.0 | 0.35 | mean | {'left': 7.27, 'right': 7.27, 'mean': 7.27, 'energy_select': 7.27} |
| OS_10_28_2021_19_55_00_ | train | 1.0 | 0.35 | mean | {'left': 6.63, 'right': 6.63, 'mean': 6.63, 'energy_select': 6.63} |
| OS_10_28_2021_20_25_00_HB | train | 1.0 | 0.35 | mean | {'left': 5.44, 'right': 5.44, 'mean': 5.44, 'energy_select': 5.44} |
| Boat_10/OS_8_31_2017_09_51_00_ | train | 0.006 | 5.1 | energy_select | {'left': 8.65, 'right': 5.32, 'mean': 5.3, 'energy_select': 5.32} |
| Boat_11/OS_8_31_2017_10_12_00_ | train | 0.0 | 2.66 | energy_select | {'left': 3.26, 'right': 3.5, 'mean': 3.32, 'energy_select': 3.5} |
| Boat_12/OS_8_31_2017_10_44_00_ | train | 0.01 | 1.36 | energy_select | {'left': 6.24, 'right': 6.64, 'mean': 6.38, 'energy_select': 6.64} |
| Boat_13/OS_8_31_2017_11_26_00_ | train | 0.007 | 0.95 | energy_select | {'left': 4.24, 'right': 8.49, 'mean': 6.43, 'energy_select': 8.49} |
| Boat_19/OS_8_29_2017_10_33_00_ | train | 0.0 | 5.24 | energy_select | {'left': 3.61, 'right': 4.23, 'mean': 4.11, 'energy_select': 4.23} |
| Boat_2/OS_8_30_2017_09_46_00_ | train | 0.008 | 4.88 | energy_select | {'left': 7.84, 'right': 7.96, 'mean': 7.33, 'energy_select': 7.96} |
| Boat_3/OS_8_30_2017_09_56_00_ | train | 0.001 | 1.62 | energy_select | {'left': 3.4, 'right': 6.37, 'mean': 5.08, 'energy_select': 6.37} |
| Boat_4/OS_8_30_2017_17_23_00_ | train | 0.008 | 0.51 | energy_select | {'left': 5.53, 'right': 5.81, 'mean': 5.96, 'energy_select': 5.81} |
| Boat_5/OS_8_31_2017_07_30_00_ | val | -0.001 | 5.56 | energy_select | {'left': 13.1, 'right': 20.82, 'mean': 18.09, 'energy_select': 20.82} |
| Boat_6/OS_8_31_2017_07_35_00_ | val | 0.005 | 2.74 | energy_select | {'left': 5.92, 'right': 11.67, 'mean': 8.14, 'energy_select': 11.67} |
| Boat_7/OS_8_31_2017_07_41_00_ | train | 0.0 | 0.79 | energy_select | {'left': 6.16, 'right': 12.54, 'mean': 9.94, 'energy_select': 12.54} |
| Boat_8/OS_8_31_2017_09_01_00_ | train | 0.015 | 0.85 | energy_select | {'left': 5.49, 'right': 5.61, 'mean': 5.08, 'energy_select': 5.49} |
| Boats_15_16/OS_8_31_2017_12_03_00_ | train | 0.004 | 1.74 | energy_select | {'left': 3.15, 'right': 4.56, 'mean': 4.2, 'energy_select': 4.56} |
| Ship_1/OS_8_31_2017_08_12_00_ | val | 0.091 | 9.58 | energy_select | {'left': 8.85, 'right': 13.3, 'mean': 13.06, 'energy_select': 13.3} |
| Ship_2_3/OS_8_29_2017_10_28_00_ | train | -0.014 | 6.72 | energy_select | {'left': 5.1, 'right': 7.46, 'mean': 7.33, 'energy_select': 7.46} |

## B. Resampling (synthetic tones)

| rates | method | max err <=80% Nyq dB | err @90% Nyq dB | alias atten. dB | edge leak | s / audio h |
|---|---|---|---|---|---|---|
| 16000->16000 | polyphase_kaiser5 | 0.0 | 0.0 | None | 0.0 | 0.02 |
| 16000->16000 | polyphase_kaiser10 | 0.0 | 0.0 | None | 0.0 | 0.01 |
| 16000->16000 | fft | 0.0 | 0.0 | None | 0.0 | 0.88 |
| 16000->16000 | torchaudio_sinc | 0.0 | 0.0 | None | 0.0 | 0.0 |
| 16000->32000 | polyphase_kaiser5 | 0.018 | -0.67 | None | 0.0 | 1.3 |
| 16000->32000 | polyphase_kaiser10 | 0.165 | -1.52 | None | 0.0 | 1.32 |
| 16000->32000 | fft | 0.0 | 0.0 | None | 0.0046 | 1.31 |
| 16000->32000 | torchaudio_sinc | 0.526 | -2.43 | None | 0.0 | 0.68 |
| 20000->16000 | polyphase_kaiser5 | 0.018 | -0.66 | None | 0.0 | 1.0 |
| 20000->16000 | polyphase_kaiser10 | 0.165 | -1.52 | None | 0.0 | 1.15 |
| 20000->16000 | fft | 0.0 | 0.0 | None | 0.0039 | 0.99 |
| 20000->16000 | torchaudio_sinc | 0.526 | -2.43 | None | 0.0 | 0.32 |
| 20000->32000 | polyphase_kaiser5 | 0.017 | -0.66 | None | 0.0 | 2.03 |
| 20000->32000 | polyphase_kaiser10 | 0.165 | -1.52 | None | 0.0 | 2.09 |
| 20000->32000 | fft | 0.0 | 0.0 | None | 0.004 | 1.78 |
| 20000->32000 | torchaudio_sinc | 0.526 | -2.43 | None | 0.0 | 0.37 |
| 44100->16000 | polyphase_kaiser5 | 0.018 | -0.66 | 57.3 | 0.0 | 3.27 |
| 44100->16000 | polyphase_kaiser10 | 0.165 | -1.52 | 49.7 | 0.0 | 3.09 |
| 44100->16000 | fft | 0.0 | 0.0 | 170.8 | 0.0119 | 1.64 |
| 44100->16000 | torchaudio_sinc | 0.526 | -2.43 | 45.3 | 0.0 | 0.45 |
| 44100->32000 | polyphase_kaiser5 | 0.018 | -0.66 | 57.3 | 0.0 | 2.32 |
| 44100->32000 | polyphase_kaiser10 | 0.165 | -1.52 | 49.7 | 0.0 | 3.23 |
| 44100->32000 | fft | 0.0 | 0.0 | 170.7 | 0.0037 | 2.01 |
| 44100->32000 | torchaudio_sinc | 0.527 | -2.43 | 45.3 | 0.0 | 0.63 |
| 250000->16000 | polyphase_kaiser5 | 0.018 | -0.66 | 57.3 | 0.0 | 12.68 |
| 250000->16000 | polyphase_kaiser10 | 0.165 | -1.52 | 49.7 | 0.0 | 12.64 |
| 250000->16000 | fft | 0.0 | 0.0 | 171.2 | 0.0171 | 9.97 |
| 250000->16000 | torchaudio_sinc | 0.526 | -2.43 | 45.3 | 0.0 | 1.46 |
| 250000->32000 | polyphase_kaiser5 | 0.018 | -0.66 | 57.3 | 0.0 | 12.53 |
| 250000->32000 | polyphase_kaiser10 | 0.165 | -1.52 | 49.7 | 0.0 | 12.65 |
| 250000->32000 | fft | 0.0 | 0.0 | 171.1 | 0.0113 | 9.52 |
| 250000->32000 | torchaudio_sinc | 0.526 | -2.43 | 45.3 | 0.0 | 1.45 |

Energy above target Nyquist in real recordings (fraction): {"orcasound_podcast@20000": {">8kHz": 0.01029, "example": "orcasound_podcast:OrcasoundLab09272017_Test/OS_9_27_2017_08_14_00__0001"}, "orcasound_humpback@44100": {">8kHz": 0.0918, ">16kHz": 0.01582, "example": "orcasound_humpback:OS_10_03_2021_19_34_00_"}, "orcasound_vessels@44100": {">8kHz": 0.00855, ">16kHz": 0.00233, "example": "orcasound_vessels:Boat_10/OS_8_31_2017_09_51_00_"}, "orcasound_sperm_whale@250000": {">8kHz": 0.00079, ">16kHz": 0.00023, "example": "orcasound_sperm_whale:lime_kiln/LK_20180401_065700_000"}, "orcasound_sperm_whale@44100": {">8kHz": 0.03854, ">16kHz": 0.01327, "example": "orcasound_sperm_whale:orcasound_lab/OS_3_31_2018_20_20_00_"}, "mbari_pacific_sound@16000": {"example": "mbari_pacific_sound:MARS_20160115T020000Z_10min"}}

## C. Normalisation

```json
{
 "median_window_rms_dbfs_by_label": {
  "negative(srkw-scope)": -36.89,
  "toothed_whale": -36.09,
  "baleen_whale": -34.5,
  "vessel": -30.48
 },
 "iqr_window_rms_db_by_label": {
  "negative(srkw-scope)": 10.92,
  "toothed_whale": 4.93,
  "baleen_whale": 8.13,
  "vessel": 8.95
 },
 "between_label_median_range_db": 6.41,
 "mean_within_recording_std_db_by_source": {
  "orcasound_podcast": 1.19,
  "orcasound_humpback": 3.01,
  "orcasound_vessels": 3.12
 },
 "effect": {
  "none": "keeps all level differences",
  "peak/rms per window": "sets every window to the same level: removes the between-label and within-recording differences above",
  "recording_rms": "keeps within-recording differences, removes between-recording gain"
 }
}
```

## D. Window size

```json
{
 "event_duration_s": {
  "toothed_whale": {
   "p5": 0.81,
   "p50": 1.56,
   "p95": 2.97,
   "max": 14.01,
   "n": 819
  },
  "baleen_whale": {
   "p5": 0.15,
   "p50": 0.75,
   "p95": 3.05,
   "max": 5.54,
   "n": 1132
  }
 },
 "2.0s/hop1.0s": {
  "events_fully_inside_some_window": 0.5925,
  "median_event_fraction_of_window": 0.653
 },
 "3.0s/hop1.5s": {
  "events_fully_inside_some_window": 0.8293,
  "median_event_fraction_of_window": 0.435
 },
 "5.0s/hop2.5s": {
  "events_fully_inside_some_window": 0.9713,
  "median_event_fraction_of_window": 0.261
 },
 "10.24s/hop5.12s": {
  "events_fully_inside_some_window": 0.9979,
  "median_event_fraction_of_window": 0.127
 }
}
```

## E. QC thresholds

```json
{
 "recording_metric_ranges": {
  "orcasound_podcast": {
   "rms_dbfs_min_med_max": [
    -40.79,
    -36.78,
    -16.51
   ],
   "peak_dbfs": [
    -12.91,
    -4.3,
    1.57
   ],
   "silence_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "clip_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "max_rms_jump_db": [
    2.78,
    7.89,
    20.44
   ],
   "dyn_range_db": [
    2.17,
    3.72,
    17.73
   ]
  },
  "orcasound_humpback": {
   "rms_dbfs_min_med_max": [
    -36.07,
    -34.08,
    -25.83
   ],
   "peak_dbfs": [
    -1.47,
    -1.47,
    -0.4
   ],
   "silence_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "clip_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "max_rms_jump_db": [
    11.93,
    16.46,
    24.48
   ],
   "dyn_range_db": [
    5.01,
    11.855,
    15.98
   ]
  },
  "orcasound_vessels": {
   "rms_dbfs_min_med_max": [
    -37.64,
    -28.61,
    -21.74
   ],
   "peak_dbfs": [
    -2.19,
    -0.02,
    0.0
   ],
   "silence_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "clip_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "max_rms_jump_db": [
    4.48,
    13.9,
    23.08
   ],
   "dyn_range_db": [
    4.5,
    7.98,
    21.64
   ]
  },
  "orcasound_sperm_whale": {
   "rms_dbfs_min_med_max": [
    -33.9,
    -29.42,
    -24.94
   ],
   "peak_dbfs": [
    -11.12,
    -5.56,
    0.0
   ],
   "silence_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "clip_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "max_rms_jump_db": [
    6.31,
    15.005,
    23.7
   ],
   "dyn_range_db": [
    4.83,
    7.035,
    9.24
   ]
  },
  "mbari_pacific_sound": {
   "rms_dbfs_min_med_max": [
    -49.44,
    -49.1,
    -48.7
   ],
   "peak_dbfs": [
    -48.64,
    -46.32,
    -45.04
   ],
   "silence_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "clip_ratio": [
    0.0,
    0.0,
    0.0
   ],
   "max_rms_jump_db": [
    0.1,
    0.31,
    1.11
   ],
   "dyn_range_db": [
    0.19,
    0.745,
    0.95
   ]
  }
 },
 "positive_windows_lost_by_amplitude_rule": {
  "reject_windows_below_-60dBFS": 0.0,
  "reject_windows_below_-50dBFS": 0.0,
  "reject_windows_below_-40dBFS": 0.1056
 },
 "n_positive_windows": 2424
}
```

## F. Annotation alignment

```json
{
 "usable_events": 1951,
 "events_with_positive_window": 1951,
 "events_missed": 0,
 "events_at_file_boundary": 24,
 "boundary_events_with_positive_window": 24,
 "negative_windows_overlapping_uncertain_annotations": 0,
 "dev_window_label_status": {
  "negative": 902,
  "positive": 2424,
  "partial": 145,
  "uncertain": 60,
  "unannotated": 2275,
  "weak": 1799
 }
}
```
