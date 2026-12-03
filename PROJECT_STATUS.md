# PROJECT STATUS

- Current phase: Phase 8 complete
- Tests: all required unit/gradient/data/learning checks passed; see `results/metrics/test_results.txt`
- Experiments: E0-E7 complete with three seeds for controlled validation comparisons
- Selected configuration: `{"experiment_id": "E7_final", "seed": 42, "activation": "tanh", "hidden_width": 64, "total_hidden_layers": 1, "learning_rate": 0.01, "batch_size": 32, "epochs": 600, "pca_components": null, "initialization": "xavier", "schedule": false}`
- Official test accuracy: mean 0.8733, SD 0.0306 across three seeds
- Reference official test accuracy: 0.9000
- Assignment audit: rendered and read the single-page handout using Windows.Data.Pdf. The listed landmark file is absent, and the provided training loader uses attributes.
- Benchmark: 0.29 s for 100 epochs of the width-64 reference. One BLAS thread avoids overhead on the width-256 starter runs.
- Validation training time: 520.8 seconds, with epoch checkpoints counted only once.
- Final retraining time: 80.3 seconds across the selected and reference runs.
- Final PDF report and final 学号+姓名.zip intentionally not created.
- Reproduce: `.\.venv\Scripts\python.exe experiments\run_all.py`
