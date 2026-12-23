# Measured results of the live build

## Stage 0: regression after the five bug fixes
- Command: `python scripts/regression.py run --out cache/build/after_stage0` then
  `python scripts/regression.py compare docs/build/baseline cache/build/after_stage0`.
- Six demo clips, configs `demo_new.yaml` and `demo.yaml`: 0 differences (scores within 0.005, same levels and alerts).
- Tests: 186 passed (`pytest -q`); new ones in `tests/test_stage0_bugs.py`.
- Visual check: clip 2 annotated and evidence video, banner neutral until the alerted track is down (event 6.48 s, alert 7.24 s).

## Stage 1: live engine
- Command: `python scripts/live_parity.py` -> `docs/build/live_parity.json` (each demo clip replayed at real speed).
- 12 of 12 runs (6 clips x demo_new and demo configs) give the same alert category and level as file analysis.
  Largest score difference 0.012 (fall, clip 2, one frame not tracked); violence scores identical.
- Failure tests (`tests/test_live.py`, fake camera and models): dead camera, frozen, black, changing frame rate, empty
  scene, crashed scorer, slow scorer, stop with evidence pending. `pytest -q`: 199 passed.
- Still-picture check: longest unchanged stretch in 40 min of MEVA footage 1.5 s (FROZEN needs 5 s).
- RTSP: only a refused address was tried (OFFLINE, password masked, clean stop). No real camera or webcam yet.
