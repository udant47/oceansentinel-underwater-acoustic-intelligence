# Audio QC report (measured)

Recordings: 113 (8.444 h). Recording QC: {'valid': 113}. Reasons: none.

| source | n | status | RMS dBFS min/med/max | max peak dBFS | max clip ratio | max silence ratio | max dropout frames | max 100 ms jump dB | channel method |
|---|---|---|---|---|---|---|---|---|---|
| mbari_pacific_sound | 8 | {'valid': 8} | -49.4 / -48.8 / -48.7 | -45.04 | 0.00e+00 | 0.000 | 0 | 1.1 | {'first': 8} |
| orcasound_humpback | 7 | {'valid': 7} | -44.8 / -34.2 / -25.8 | 0.00 | 1.61e-08 | 0.000 | 0 | 24.5 | {'mean': 6, 'first': 1} |
| orcasound_podcast | 79 | {'valid': 79} | -40.8 / -34.5 / -16.5 | 1.57 | 8.16e-06 | 0.000 | 0 | 20.4 | {'first': 79} |
| orcasound_sperm_whale | 2 | {'valid': 2} | -33.9 / -24.9 / -24.9 | -0.00 | 1.39e-07 | 0.000 | 0 | 23.7 | {'first': 2} |
| orcasound_vessels | 17 | {'valid': 17} | -37.6 / -28.6 / -21.7 | -0.00 | 9.06e-07 | 0.000 | 0 | 23.1 | {'energy_select': 17} |

## Window QC

| window config | windows | qc status |
|---|---|---|
| train_5s | 12107 | {'valid': 11863, 'uncertain': 244} |
| infer_5s | 30025 | {'valid': 29417, 'uncertain': 608} |
| train_ast | 5844 | {'valid': 5663, 'uncertain': 181} |
| infer_ast | 29444 | {'valid': 28514, 'uncertain': 930} |

`uncertain` = window overlaps an uncertain/excluded annotation (label uncertainty, not a signal fault).

## Threshold check (Experiment E, train/val only)

Positive windows that an amplitude-based rejection rule would discard: {'reject_windows_below_-60dBFS': 0.0, 'reject_windows_below_-50dBFS': 0.0, 'reject_windows_below_-40dBFS': 0.1056} (n = 2424). Hence no amplitude rule is used; MBARI audio at about -49 dBFS stays valid.
