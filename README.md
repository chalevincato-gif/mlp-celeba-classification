# Project 3: NumPy MLP for CelebA identity classification

This repository completes the supplied MLP starter using only NumPy for the
model and gradients. The official test set is isolated until final evaluation.

```powershell
# Quick smoke test
.\.venv\Scripts\python.exe experiments\smoke_test.py

# Verification suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Complete audit, experiments, figures, reports, and handoff bundle
.\.venv\Scripts\python.exe experiments\run_all.py
```

Outputs are organized under `results/`; Chinese report evidence is in
`report/`; the source-only staging directory and report handoff ZIP are under
`submission/`. The dataset and virtual environment are never packaged.
