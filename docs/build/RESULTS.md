# Measured results of the live build

## Stage 0: regression after the five bug fixes
- Command: `python scripts/regression.py run --out cache/build/after_stage0` then
  `python scripts/regression.py compare docs/build/baseline cache/build/after_stage0`.
- Six demo clips, configs `demo_new.yaml` and `demo.yaml`: 0 differences (scores within 0.005, same levels and alerts).
- Tests: 186 passed (`pytest -q`); new ones in `tests/test_stage0_bugs.py`.
- Visual check: clip 2 annotated and evidence video, banner neutral until the alerted track is down (event 6.48 s, alert 7.24 s).
