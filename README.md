# UniGuard

Unified Explainable Framework for Multi-Category Abnormal Behaviour Detection in Surveillance Video.

## Repository Layout

- `configs/default.yaml`: Paths, read-only drive flag, sliding-window settings, and seed.
- `data/`: Symlink to the read-only NTFS external drive (`uniguard_data`), never written to by code.
- `cache/`: Cached sampled frames, motion energy, and frozen backbone features (Mac internal disk).
- `weights/`: Local model weights (e.g., `yolov8n.pt`, `yolov8n-pose.pt`).
- `src/`: Modular packages (`common`, `ingest`, `frontend`, `features`, `models`, `experts`, `fusion`, `xai`, `app`).
- `scripts/`: CLI entrypoints (`check_env.py`, `verify_dataset.py`, etc.).
- `tests/`: Pytest suite using `tmp_path` and synthetic data only.
- `outputs/`: Generated `alerts/`, `demos/`, and `results/` (Mac internal disk).

## Quick Bootstrap

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
yolo settings sync=False
pytest -q
python scripts/check_env.py
```

See [OFFLINE_RULES.md](OFFLINE_RULES.md) and [PLAN.md](PLAN.md) for operating constraints and schedule.

