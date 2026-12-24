# Locked evaluation sets, night of 24-25 Dec 2026

Declared before anything was scored or even opened. None of them was used by this project before.
They are used for NO training, threshold, model choice or debugging. Each is scored ONCE, after every choice is
frozen and the "frozen system" section below is filled in and committed. Results are reported whatever they are.

| Category | Set | Why | Licence |
|---|---|---|---|
| Falls | OOPS-Fall (OmniFall `of-itw`): 818 videos of genuine accidents | real, unstaged falls | CC BY-NC-SA 4.0 |
| Violence | Surveillance Camera Fight Dataset (Akti et al., 2019): 150 fight + 150 non-fight, 2 s | CCTV, another source | MIT |
| Suspicious | MNNIT Shoplifting Dataset 2022 (Mendeley r3yjf35hzr v1): staged in a shop | another lab and shop | CC BY 4.0 |
| False alarms | MEVA cameras G505, G506, G509, G326, G299, G340 (2018-03-07), up to 4 x 5 min each | never-used cameras | CC BY 4.0 |

Known weaknesses, stated in advance: OOPS is handheld home video, not a fixed camera. The fight set and RWF-2000
both come from YouTube, so duplicates are checked against RWF train (dHash + feature cosine) and reported.
The shop set is staged and clip-labelled. MEVA footage holds scripted everyday activity and is not hand-checked.

## Frozen system and scoring protocol
Written 25 Dec 03:10, before any locked set was opened for scoring. Scorer: `scripts/night_locked.py`.

| Module | Model (sha256, first 16) | Threshold |
|---|---|---|
| Violence | VideoMAE, `weights/overnight/violence/final.pt` (279a332d072fb2cf) | Potential 0.4900, Critical 0.9464 |
| Violence fallback | CATA, `weights/cata_rwf.pt` (c8c0bc42868f8d43) | 0.6910 / 0.9936 |
| Suspicious (default) | per-person, `weights/person_crime.pt` (7816dfcbae6f9766) | 0.9653 |
| Suspicious (optional) | scene, `both_topk.pt` (9066f92c0162c833) | 0.3369 |
| Falls (live) | forest, `cache/demo_models/fall_classifier.joblib` (c7992a8c699bfc33) | 0.6500 |
| Falls (new) | temporal net, `cache/night/fall_tcn.joblib` (65a65aa723a28325) | 0.7905 |

Protocol: each clip or video is flagged when any of its 5 s windows reaches the threshold. Recall, false-alarm rate
and accuracy with bootstrap 95% intervals over clips. Both fall models are scored on OOPS and on the MEVA lock
footage whatever F2 decides; F2 is decided before those two are scored, so they cannot influence it. Whatever comes
out, no model or threshold is changed afterwards. Violence and suspicious have no choice pending.
