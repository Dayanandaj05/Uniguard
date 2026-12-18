# Continuing on the Windows laptop

1. `git clone https://github.com/Dayanandaj05/Uniguard.git` then `cd Uniguard`.
2. On the Mac: `python scripts/pack_private.py`. Copy `uniguard_private.zip` privately and unzip it into the
   cloned folder. It holds what is not on public GitHub: `CONTEXT.md`, `train.npz`, `test.npz`, test
   predictions, weights, the distress clips and the RWF sample clips.
3. Python 3.11:
   ```
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   pytest -q
   ```
4. Check the install: `python scripts/verify_install.py` (use `--quick` to skip the pipeline run). It lists any
   missing package or weight file and runs one synthetic clip end to end. `weights/person_crime.pt` carries the
   suspicious-activity threshold and is not in git; it comes with the private pack (the pack includes all of `weights/`).
5. With an NVIDIA GPU, install the CUDA build of torch from pytorch.org before step 3's `pip install`; for the exact versions used on the Mac see `requirements-lock.txt`.

Notes: the Mac used MPS; Windows uses CUDA or CPU, so numbers may differ slightly. Do not rerun
`scripts/eval_test.py`: the test set has already been used once.

Public data credits: UR Fall Detection (Kwolek and Kepski, 2014; CC BY-NC-SA 4.0) and GMDCSA24
(Alam et al., 2024; MIT / CC BY 4.0). RWF-2000 is not redistributed here.
