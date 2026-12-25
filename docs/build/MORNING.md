# Morning summary, 25 Dec

## Show this
Branch `night`, tag `night-best`. The models that raise alerts are **the same as yesterday** (`configs/demo_new.yaml`).
The six demo clips give the same scores and alerts as before (12 of 12 runs).

    cd ~/unigaurd && git checkout night && source .venv/bin/activate
    scripts/live.sh --source file:demo/clips/2_fall_in_a_coffee_room.mp4 --loop      # open http://127.0.0.1:8700

Optional, off by default (add `--models FILE` to the command above):
- `configs/demo_falls.yaml`: the new fall model. Catches more falls wherever it was measured; see "Your one decision".
- `configs/demo_scene.yaml`: whole-view scene model for suspicious activity. Catches far more on UCF-Crime, more false
  alarms, names nobody.

Fallback: `git checkout night-base` (tonight's starting point) or the old dashboard,
`git checkout demo-today && UNIGUARD_DEMO=configs/demo_new.yaml scripts/demo.sh`.

## The honest headline: footage the project had never seen
Each set was locked before use and scored once, after models and thresholds were fixed.

| What | Dataset, clips | Accuracy | Caught (95% CI) | False alarms (95% CI) |
|---|---|---|---|---|
| Violence (live model) | Surveillance Camera Fight Dataset, 300 | 93.0% | **88.0%** (83-93) | **2.0%** (0-4.5) |
| Violence, CATA fallback | same | 72.3% | 87.3% | 42.7% |
| Falls, live model | OOPS-Fall real accidents, 818 | 65.0% | **64.0%** (60-68) | **24.7%** (16-34) |
| Falls, new model | same | 67.6% | 66.5% (63-70) | 22.1% (13-32) |
| Suspicious, live model | staged shoplifting, another shop, 182 | 49.5% | **0%** | 0% |
| Suspicious, scene model | same | 49.5% | **0%** | 0% |

Suspicious activity **does not work** on that shop: neither model caught one theft. Say so if asked.
38 of the 300 fight clips look like RWF training footage by image features; without them the result is the same
(87.0% caught, 1.4% false alarms).

## Old against new (development data, looked at before)

| What | Dataset, clips | Old: caught / false alarms | New: caught / false alarms | In the app? |
|---|---|---|---|---|
| Falls, 5 s windows | CAUCAFall, 100 | 66% (52-78) / 28% (18-42) | **86%** (74-93) / **0%** (0-7) | switch |
| Suspicious, 5 s windows | UCF-Crime training videos, 111 | 55% (43-66) / 2.5% | **92%** (83-96) / 2.5% | switch |
| Violence | RWF-2000 test, 400 | 96.0% accuracy, unchanged | not retrained | yes |

## False alarms per hour on cameras never used before (MEVA, not hand-checked)
- Fall model alone, 2.0 h, 6 cameras: live 3 (1.5 an hour), new 2 (1.0 an hour).
- Whole live system, 1.1 h unique, 4 cameras: violence 0, fall 1 (0.9 an hour), posture 3 (2.7), suspicious 1 (0.9).

## Your one decision: switch the fall model?
It was not adopted under the rules I set beforehand:
1. First rule: it raised 1 incident on 0.25 h of held-out camera footage, the live model raised none. Fail.
2. That was too little footage, so I declared a second rule (at most 1 false alarm an hour on about 1.6 h). Its
   footage job had not finished when I had to move on, so I recorded "not completed, no change".
3. The job finished later, but its output would not download, so there is still no result. The commands to get it
   are at the end of `docs/build/EXPERIMENTS.md`; it passes if the new model raises no incident there.
On the never-used sets it is as good or better than the live model. Against it: on 60 staged stress clips it raised
more false alarms undamaged (13% against 3%); on real accidents the gain is small
(64% to 67%), and it learned from staged rooms. To use it: `--models configs/demo_falls.yaml`, or set `models:` in
`configs/live.yaml`.

## What worked and why
- **Falls:** the old model learned from whole clips but the app judges 5 s windows. Training on windows labelled from
  published frame annotations (OmniFall), with a small network that sees the movement over time, fixed much of that
  on CAUCAFall. A new room with 8 cameras (MCFD) and more normal footage helped.
- **Robustness:** violence holds up in dark, noise, blur, compression, small people, shake and 5 fps (93-97% caught,
  at most 10% false alarms, 60 clips). The live fall model does not (compression 7%, 5 fps 13%, against 50% clean); the
  new one holds far better except under heavy compression (37%).
- **Violence reliability:** an incident page now says how often a score like this was right in validation.
- **Stability:** 1.5 h on mains: no crash, 17 of 17 staged events caught, 5 of 5 faults recovered, memory flat,
  decision 0.43 s after each window. Then a 30-minute replay on the final code: no crash,
  5 of 5 events, 4 of 4 faults, 2 posture alerts on 0.44 h of normal footage (`docs/build/soak_night_final.json`).
  Memory grew from 2.6 to 3.5 GB in that half hour; in the 1.5 h run it rose early and then stayed flat.

## What failed
- Synthetic fall clips made the temporal model worse (mean recall over places 0.62 against 0.74).
- Suspicious activity does not transfer to another shop (table above).
- Critical violence alerts catch only 36% on the new fight set (no false ones). Scores bunch between 0.89 and 0.96 and
  the threshold sits at 0.946. I did not lower it: that would be choosing on the locked set.
- The big fall gain on CAUCAFall mostly did not carry over to real accidents.

## Numbers you may quote
The "never seen" table and the false-alarm lines above, with dataset and clip count. 96.0% on RWF-2000 (400 clips,
test set used before). Exact wording: `docs/viva/NUMBERS.md`.

## Do not quote
- 86% / 0% for falls as what the app does (it is the optional model, on data looked at before).
- 92% for suspicious activity without saying it is UCF-Crime training videos and the optional model, and that both
  models scored 0% on the other shop.
- 6 hour or overnight stability. "State of the art". Anything from a synthetic clip as accuracy.

## Only you can do
`docs/build/HUMAN_TODO.md`: try your webcam, film your own falls and normal movement (this matters most now), run the
6-hour test with the charger in. Also: the report and slides.

## Also
- Branch `night` was pushed to the public repository (Kaggle jobs clone it): code and result numbers only, no video,
  weights or data.
- The new fall model is `weights/night/fall_tcn.joblib`, not in git. Back it up.
- Downloaded for tonight (in `cache/locked/`, `cache/kaggle_runs/night-*`): research-licence data, not to be shared.
  OOPS is CC BY-NC-SA 4.0 (non-commercial).
- Kaggle GPU used tonight: about 8 h; about 11 h were left.
