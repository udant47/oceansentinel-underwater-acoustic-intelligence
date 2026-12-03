# Backbone input specification (verified 2026-12-01)

Each value was read from official source code or model files fetched on that date; nothing here comes
from memory. No model weights were downloaded.

## Perch 2.0

| Item | Value | Source |
|---|---|---|
| Model / version | Perch 2.0, Kaggle `google/bird-vocalization-classifier/tensorFlow2/perch_v2`, version 2 (`perch_v2_cpu` v1 for CPU) | perch-hoplite `zoo/model_configs.py`, `zoo/kaggle_hub.py`; Kaggle API |
| Licence | Apache 2.0 (model, Kaggle) ; perch-hoplite code Apache-2.0 | Kaggle API `licenseName`; GitHub API |
| Sample rate | 32,000 Hz | `model_configs.py` (`sample_rate = 32000`); Kaggle card "5-second segments of audio sampled at 32kHz" |
| Input | mono float waveform, shape (batch, 160000) | Kaggle card ("an array of 160,000 values") |
| Window / hop | 5.0 s / 5.0 s (hoplite default) | `model_configs.py` |
| Normalisation | per frame: subtract mean, divide by peak, multiply by `target_peak` = 0.25 | `zoo_interface.normalize_audio`, `taxonomy_model_tf.py` (`target_peak: 0.25`) |
| Short audio | centre-padded to 5 s (`librosa.util.pad_center`); trailing partial frames are dropped by `librosa.util.frame` | `zoo_interface.frame_audio` |
| Front end | spectrogram computed **inside** the SavedModel (also returned as an output); parameters not published in the wrapper | Kaggle card |
| Outputs | 1536-d `embedding`, `spatial_embedding` (16, 4, 1536), logits (~15k classes) | Kaggle card; `embedding_dim = 1536` |
| Runtime | `perch_v2` needs TensorFlow >= 2.20 **and a GPU**; `perch_v2_cpu` runs on CPU | Kaggle card |

Our adapter reproduces the hoplite framing + normalisation exactly and leaves the spectrogram to the model.
Difference from hoplite: our windows include a final end-aligned window instead of dropping the tail.

## PANNs CNN14

| Item | Value | Source |
|---|---|---|
| Checkpoint | `Cnn14_mAP=0.431.pth` (327.4 MB), Zenodo record 3987831; 16 kHz variant `Cnn14_16k_mAP=0.438.pth` exists | README, Zenodo API |
| Licence | code MIT; checkpoints CC BY 4.0 | `LICENSE.MIT`, Zenodo API |
| Sample rate | 32,000 Hz | `pytorch/inference.py` defaults, `utils/config.py` |
| Input | (batch, data_length) waveform, mono, float (librosa.load, no normalisation) | `models.py` docstring, `inference.py` |
| Front end (inside model) | STFT n_fft 1024, hop 320, Hann, center=True, reflect pad; power spectrogram; 64 mel bands 50-14000 Hz (librosa/Slaney); 10*log10 with ref 1.0, amin 1e-10, no top_db; BatchNorm over mel bins | `models.py` `Cnn14.__init__/forward` |
| Length | any length (fully convolutional + global pooling); trained on 10 s clips | `utils/config.py` (`clip_samples = sample_rate * 10`) |
| Embedding | 2048-d (`fc1` output) | `models.py` |

Our `PannsAdapter.features()` reproduces the front end for inspection; the mel filterbank matches the
librosa-equivalent filterbank to 2.4e-8 (checked against `transformers.audio_utils.mel_filter_bank`).

## Audio Spectrogram Transformer (AST)

| Item | Value | Source |
|---|---|---|
| Checkpoint | `MIT/ast-finetuned-audioset-10-10-0.4593` (model.safetensors 346 MB) | Hugging Face |
| Licence | BSD-3-Clause | Hugging Face model tags |
| Sample rate | 16,000 Hz | `preprocessor_config.json` |
| Features | torchaudio Kaldi fbank: 25 ms frames, 10 ms shift, Hanning window, 128 mel bins, dither 0 (torchaudio default) | HF `feature_extraction_audio_spectrogram_transformer.py` |
| Input shape | (batch, 1024, 128): pad with zeros or truncate to 1024 frames (~10.24 s) | `max_length: 1024`; `_extract_fbank_features` |
| Normalisation | (fbank - (-4.2677393)) / (4.5689974 * 2) | `preprocessor_config.json`, `normalize()` |
| Patching | 16x16 patches, frequency/time stride 10 | `config.json` |
| Embedding | 768-d | `config.json` `hidden_size` |

Our `ASTAdapter` output equals Hugging Face `ASTFeatureExtractor` output exactly (max abs diff 0.0).
Note: the original AST repository subtracts the waveform mean before fbank; the HF extractor does not
(per-frame DC removal in Kaldi fbank makes the difference negligible). We follow HF.

## Implications for underwater audio

* AST (16 kHz) discards everything above 8 kHz: measured 9.2 % of humpback-recording energy and 1 % of
  Pod.Cast energy lies above 8 kHz (Experiment B).
* Pod.Cast audio is 20 kHz: resampling to 32 kHz for Perch/PANNs adds no content above 10 kHz.
* PANNs ignores energy below 50 Hz (mel fmin), relevant for very low baleen calls (not in our humpback set).
