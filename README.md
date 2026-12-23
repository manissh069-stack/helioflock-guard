# helioflock-guard

Public verification mirror for **HelioFlock**'s client-side GPU safety and CLI tooling.

ML engineers should never have to run opaque shutdown scripts on paid GPU instances. This repository mirrors only the local safety/trust files so you can inspect every line before running them.

## What's Inside
* **`guard.py`** — Local idle-protection watcher (`shell=False`, no `sudo shutdown`). Checks process exit status, active checkpoint locks, and an explicit `training.done` flag before triggering a stop so in-flight checkpoints aren't corrupted.
* **`cli.py`** — Lightweight CLI helper for deployment checks and safe local credential permissions (`0600`).
* **`sample_train.py`** — Minimal example showing how a training loop integrates with `training.done` and `guard.py`.

## Quick Start
```bash
# 1. Inspect the script before running
cat guard.py

# 2. Run the sample integration locally
python3 sample_train.py
