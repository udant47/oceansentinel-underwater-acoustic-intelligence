# Performance benchmark (measured on the MSI laptop, CPU)

Full run: 113 recordings, 8.444 h audio, 4 workers: 30.68 s (3.63 s per audio hour), peak RSS 1075.6 MB.

| benchmark | result |
|---|---|
| pipeline_workers_1 | {'recordings': 15, 'audio_h': 1.087, 'elapsed_s': 9.65, 's_per_audio_hour': 8.88, 'peak_rss_mb': 886.2} |
| pipeline_workers_4 | {'recordings': 15, 'audio_h': 1.087, 'elapsed_s': 6.63, 's_per_audio_hour': 6.1, 'peak_rss_mb': 1137.2} |
| adapter_perch | {'input_shape': [23, 160000], 's_per_audio_minute_44k': 0.051, 'dtype': 'float32', 'mb_per_window': 0.64} |
| adapter_panns_cnn14 | {'input_shape': [23, 160000], 's_per_audio_minute_44k': 0.062, 'dtype': 'float32', 'mb_per_window': 0.64} |
| adapter_ast | {'input_shape': [10, 1024, 128], 's_per_audio_minute_44k': 0.067, 'dtype': 'float32', 'mb_per_window': 0.524} |
