# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Sprint 0: DONE (25 Dec 12:20)
243 tests pass. 12 demo runs identical to docs/build/baseline. Weights/configs backed up to
~/uniguard_backup/2026-12-25 (54 files, sha256 verified). FUNCTIONS.md built. F2 decided: FAIL, not adopted.
Blender 5.3.1 present. Kaggle GPU 11.3 h left, refreshes 26 Dec 00:00 UTC (keep 3 h).

## Sprint 1: DONE (25 Dec)
LOCKED.md, DATA_SOURCES.csv, COVERAGE.md committed. CAVIAR downloading to cache/mission/caviar
(cache/mission/get_caviar.py). MEVA annotations in cache/mission/meva-anno.

## Running
- Kaggle CPU kernel uniguard-m-fall-win (fall training windows); log cache/mission/kg_fall_win.log.

## Next
1. Sprint 2: behaviour rules (src/rules/). 2. When the kernel ends: write and launch the GPU training job (Sprint 4).

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q
