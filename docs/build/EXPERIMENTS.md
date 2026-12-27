# Experiments, night of 24-25 Dec. Rules are committed before their results.

## S1. Scene model on segments, against the live per-person model (ran first; no rule, exploratory)
`scripts/night_scene_live.py` -> `outputs/experiments/2026-12-24_scene_live/oof.json`. 40 normal and 71 suspicious UCF
training videos that neither model trained on. At 2.5% of normal videos flagged: scene 88.7% recall, per-person 54.9%.
But these are 32-per-video segments, not live windows. Hence S2.

## S2. Scene model on real 5 s windows (rule written before the window features exist)
Change: a live window's 16 frames go through CLIP + VideoMAE and the out-of-fold segment head (15 models).
Threshold: the one that flags at most 2.5% of the 40 normal videos, each video counting by its highest window.
Adopt as the live suspicious model (level Watch) only if ALL hold:
1. recall on the 71 suspicious videos is at least 10 points above the per-person model at the same budget;
2. on MEVA normal footage (8 videos, 0.67 h) it raises no more incidents than the per-person model (2);
3. it costs at most 1.0 s per window (p95) on this Mac and drops no window in a replay;
4. the normal demo clips stay silent.
The per-person model stays available as a switch (it also gives the person box; the scene model cannot).

## F1. Falls: train and judge on 5 s windows; a temporal keypoint model (rule written before any result)
Cause being tested: the live forest learned from whole clips but the app judges 5 s windows (66% caught, 28% false
alarms on CAUCAFall). Hypothesis: window labels from OmniFall segments, and/or a small temporal network, do better.
Wrong if no candidate passes. The rule is the docstring of `scripts/night_falls.py`. First run: local data only.
Second run (same rule): adds MCFD, synthetic videos and more MEVA negatives. The second run's choice is the one that
counts. CAUCAFall is looked at twice by this experiment; it is development data, not a test.

Intermediate, with MCFD added (`summary_mcfd.json`): temporal model CAUCAFall 84% / 2% false alarms (live 66% / 28%),
mean recall over places 0.65, but 1 incident on the held-out MEVA cameras (live 0), so this run FAILS the rule. (A
first MCFD attempt used the header's 120 fps and had no fall windows; fixed to 30.)

**S2 result: NOT adopted as the default** (`outputs/experiments/2026-12-24_scene_live/s2.json`). Threshold 0.337.
Recall on 71 suspicious videos 91.5% against 54.9% for the per-person model (check 1 pass); 0.52 s per window (check 3
pass); MEVA 0.67 h: **3 incidents against a limit of 2** (check 2 FAIL). Offered as an optional mode, off by default.
The threshold was not raised to make it pass. Caveats: 111 videos; a video is flagged by its highest window, so the
normal videos' length matters; 0.2% of normal windows are over the threshold.

After S2: the switch exists (`configs/demo_scene.yaml`, off by default). On the demo clips it also raises a suspicious
alert on the normal clip 5 (score 0.70), so check 4 fails too. It names no person and draws no heatmap. The 0.52 s cost
above was an average inside batches of 32; a single window on its own takes 0.27 s (p95, M4 GPU).

**F1 result (full run, `summary.json`): keep the live model.** Chosen: temporal model trained on real data + MCFD +
MEVA negatives (synthetic clips made it worse: mean recall over places 0.62 against 0.74). CAUCAFall 86% / 0% false
alarms (live 66% / 28%), but 1 incident on 0.25 h of held-out MEVA cameras (live 0), so check failed.

## F2. Is one incident in 0.25 h a real false-alarm problem? (written before the new footage is extracted)
This is a second chance for the same frozen model and threshold, declared as such. F1's footage gate was too small to
measure a rate. Criterion: Daya's own for stage 6 (docs/build/PROMPTS.md): replace the live model only if it catches
more falls AND gives no more than 1 false alarm per hour on held-out normal footage.
Footage: MEVA 2018-03-07, cameras G423, G330, G436, G508, four 5-minute clips each (not used for training or
thresholds, not in the locked set), pooled with F1's 0.25 h. With about 1.6 h, this allows 1 incident in total, so the
new footage must raise none. Model and threshold are not changed, whatever comes out.

**F2 NOT COMPLETED by 06:38** (its Kaggle footage job ran over 3 h without finishing). No result, so no change: the
live fall model stays the default and the new one is a switch (`configs/demo_falls.yaml`). Recorded before the locked
fall sets were opened.

Later (07:00-07:30): the F2 job did finish on Kaggle, but its 7 MB output would not download (stalled at 0%, three
tries). So F2 still has no result. To get it: `kaggle kernels output dayanandaj/uniguard-night-kp-meva-dev2 -p
cache/kaggle_runs/night-kp-meva-dev2`, unzip to `.../out`, then `python scripts/night_locked.py fall-alarms --data
.../out --fall-model weights/night/fall_tcn.joblib --out outputs/experiments/2026-12-24_fall_windows/f2_late.json`.
Pass = the new model raises no incident there. Note that the locked sets were open by then.

**F2 RESULT (25 Dec, Sprint 0): FAIL, new fall model not adopted.** Output downloaded; written rule applied
unchanged (`outputs/experiments/2026-12-24_fall_windows/f2_late.json`). New MEVA footage, 16 videos, 1.33 h (cameras
G423, G330, G436, G508): new model 2 incidents, live model 3. The rule allowed the new model none. Pooled with F1's
0.25 h it is 3 in 1.58 h (1.9 per hour, limit 1). The live fall model stays; the new one stays a switch.

# Mission (25 Dec on)

## S3-V. Violence Critical level (rule written before the retraining)
Cause, checked on the out-of-fold scores: training used label smoothing 0.1; fight scores sit at 0.88 to 0.97 and the
highest non-fights reach 0.97, so at 1% false alarms only 53% of fights pass (threshold 0.9464). A calibration cannot
change that ranking, and RWF clips are one window each, so a duration rule cannot be tested on them.
Change: the same grouped 5-fold training (VideoMAE-Base, mean pooling, 1,600 official-train clips) without smoothing.
Adopt as the live violence model only if ALL hold on out-of-fold scores:
1. at most 1% of non-fights flagged, at least 70% of fights caught (the Critical target);
2. recall at 6.5% false alarms (the old Potential operating point) is not lower than the old model's;
3. AUC is at least 0.972 (old: 0.975).
Potential and Critical thresholds are then set by scripts/overnight/calibrate_videomae.py's rule, unchanged.

## S2-Z. Zone entry and loitering (tuning: CAVIAR lobby clips without bags, 22 clips, 13 minutes)
`outputs/experiments/2026-12-25_zone_rules/tune_inria.json`. Looked at the mistakes first: the person detector finds
only 7% of the annotated people here (overhead, 34 px). COCO detectors up to YOLOv8m at 1280 px find 22% at most.
- Change 1: moving regions against a learned background count as people (opt-in per camera, `movers`). People found
  59%; entries caught 25% -> 85%. Kept.
- Change 2: require a region to travel before it counts (against ghosts). Fewer false alerts (22 -> 8) but fewer
  entries caught (88% -> 78%); the best F1 setting does not use it, so it is off.
Settings were chosen by F1 on these clips, so the figures are optimistic. Neither target (>= 90% caught, <= 1 false
alert per hour) is met even here: the rules are PARTIAL. The locked Lisbon clips are untouched.

## S2-O. Object left / removed (tuning: MEVA normal footage, 8 videos, objects composited: SEMI-SYNTHETIC)
`outputs/experiments/2026-12-25_object_rules/tune.json` (person-check runs; earlier runs without it in the same series
gave 33 to 78 false alerts an hour). Changes tried: difference and size thresholds, shape filter, "nobody within N object
sizes", a closer person look. Chosen: diff 32, min area 0.0004, clear 2.5: 50% of composited objects found (left 10/24,
removed 14/24) at 30 false alerts an hour. The target (>= 90%, <= 1 an hour) is far off in busy halls: doors, moved
chairs and people standing still all look like objects. Both rules stay OFF unless the operator sets a time.

**S3-V result: ADOPTED.** Out-of-fold, 1,600 clips: at <= 1% false alarms 77.1% of fights caught (old 53.1%); at 6.5%
95.8% (old 95.5%); AUC 0.981 (old 0.975). Thresholds by the unchanged rule (`outputs/mission/violence_calibration.json`):
Potential 0.500, Critical 0.99947. 9.4% of 85 normal tuning clips reach Potential; MEVA 1 of 955 windows at Potential, 0
at Critical. Same decisions as before on the six demo clips. Live default is now `configs/demo_mission.yaml`; the old
model and config are untouched. The Critical threshold sits close to 1, so it is sensitive: re-check it if the model
or the video preparation changes. Not scored on any RWF test clip.

## S3-U. Does the violence model already cover assault, fighting and robbery? (UCF-Crime TRAINING videos)
Jobs m-ucf-vio and m-ucf-vio-n; 5 s windows, at most 40 per video; per-video labels, so "any window" is judged.
| class (videos) | any window >= Potential | any window >= Critical |
|---|---|---|
| Fighting (45) | 98% | 91% |
| Assault (47) | 98% | 77% |
| Robbery (145) | 77% | 59% |
| Normal (100) | 4% | 0% |
**Decision:** these show as Violence. The suspicious module keeps its score and threshold but no longer names those
three classes (it says "Unusual behaviour"). The old violence model gave nearly the same rates (Critical 87/75/51%).

## S2-O2. Object rules compare colour, not brightness (found by the SIMULATED logic test)
A yellow bag on a blue floor is as bright as the floor, so the greyscale rule never saw it. Change: largest difference
over the three colours. Same MEVA tuning set (`outputs/experiments/2026-12-25_object_rules/tune_colour.json`): best
setting (difference 45, area 0.0004) finds 79% of composited objects at 22 false alerts an hour, against 50% at 30
before. Adopted. Still far from the target; the rules stay off unless the operator sets a time.

## S6-P. Theft by "unusual for this camera" (rule written before any score)
Method: each tracked person's pose over 2 s (24 samples at 12 a second), centred on the hips and divided by torso
length; PCA to 32 numbers fitted on NORMAL footage of the same camera; score = mean distance to the 5 nearest normal
windows; a clip's score is its highest window. No theft footage is used for training.
Development: MNNIT shop (seen before), 5-fold over its normal clips. It goes into the app as experimental "Watch",
off by default, whatever the number; it may be called "Possible theft" only if a later, unseen shop gives >= 70% caught
at <= 5% false alarms. PoseLift test is read once, in Sprint 8, with these settings.

## S5-A. Logic test on SIMULATED clips (80 Blender clips, exact truth; not an accuracy figure)
`outputs/experiments/2026-12-25_sim_logic/logic.json`: the app's detector, tracker and rules. Zone entry 80/80 (1
extra), loitering 11/11 (0), object left 11/12 (5), removed 10/10 (2), crouching cue 6/10 (0), hands over face 4/10 (3).
It found two real defects: the greyscale object rule (fixed, S2-O2) and two generator bugs (a hidden bag, a sliding
bag). The truth for "left" was redefined after the first scoring, to what the rule means (bag down, nobody within 2.5
bag-sizes for 15 s) instead of "owner out of the picture for 15 s".

**S6-P result (attempt 1 of the theft sprint): weak.** MNNIT, 90 normal and 92 theft clips: AUC 0.61, 3% of thefts
caught at 5% false alarms (`outputs/mission/pose_anomaly_mnnit.json`). The same level as the supervised per-person
model. Body pose alone does not show hiding an item in these clips.

## S5-B. Do Blender falls help on real footage? (rule written before any score)
Keypoint random forest: real training clips (A) against the same plus simulated falls, slow lie-downs, pick-ups and
loitering (B); 3 seeds; threshold at 5% false alarms on real held-out clips; judged on CAUCAFall (development).
Adopt B only if mean recall rises by 10 points or more and false alarms do not rise. The result is reported either way.

## S7-F. Violence heatmap faithfulness (retrained model)
`outputs/mission/faithfulness_violence.json`: hide the hottest fifth of every frame against a random rectangle of the
same size, 144 flagged fight clips: median fall in log-odds 0.94 vs 0.40, mean difference 1.53 (95% CI 0.94 to 2.17),
larger on 69% of clips. A first run of 40 clips gave the same direction but an interval including zero
(`faithfulness_violence_40.json`); the sample was then extended to all clips. The clips are from the training folder,
so this describes what the model uses, not how it does on new footage. So on about 3 clips in 10 the highlighted area
matters no more than a random one.

**S5-B result: keep real only.** 84 simulated clips (mostly falls and slow lie-downs). CAUCAFall, mean of 3 seeds, 5%
budget: recall 0.24 real only vs 0.23 with Blender, false alarms 0% both, AUC 0.93 vs 0.89
(`outputs/mission/blender_falls.json`). Blender falls did not help and lowered ranking quality: a body tipped about the
feet is not how people fall.

**Sprint 5 outcome.** Blender is used for logic tests only (S5-A) and for the crouching cue, which is labelled SIMULATED
ONLY. Theft and fights were not generated: CMU has no motions of hiding goods, and no simulated clip would count as
proof.

## S7-S. Live speed with the default model set (25 Dec)
`scripts/live.py --source file:… --no-ui` on the café violence clip and the shop clip, each looped 6 times
(`cache/mission/speed_*.json`). Decision delay after a window closes, 95th percentile: 0.51 s (11 windows) and 0.65 s
(47 windows); target under 2.0 s. No window was dropped; the tracker skipped 144 frames on the shop clip. From files on
this Mac, a few minutes each: not a camera and not a long hot run.

## S4-V. Video fall model (rule written before any score was seen)
`scripts/mission_fall_eval.py`: each of Le2i, MCFD, UR+GMDCSA scored by a model trained without it; threshold from the
other two datasets' normal videos (10%). Variants: full frame, person crop, mean of both. Pick the variant with the
highest mean recall (then AUC). OF-Syn helps if the mean recall with it is higher than without by more than 2 points,
over the same datasets. The picked variant's final model replaces the live keypoint forest only if, judged in 5 s windows
on CAUCAFall and GMDCSA24 subjects 1 and 4 (development) at the threshold from all three datasets' normals, it catches
10 points more with no more false alarms (or 10 points fewer false alarms and no fewer caught), and flags no more MEVA
check-camera videos than the live model. A run the time limit cuts off is left out and said so.

## S6-C. Theft by zero-shot CLIP (rule written before any score)
No training. Frozen CLIP ViT-B/16, 8 frames a clip; a clip's score is the highest frame probability of the theft
sentences against the ordinary-shopping sentences (both fixed in `scripts/mission_clip_theft.py` before the run).
MNNIT, development. Worth building only if AUC >= 0.75; otherwise recorded and dropped.

**S6-C result: below the bar, not adopted.** MNNIT (90 normal, 92 theft): AUC 0.73, 46% of thefts caught at 5% false
alarms (`outputs/mission/clip_theft_mnnit.json`). Better than the pose anomaly (0.61) and the supervised person model,
and it used no training and one fixed set of sentences. The sentences were not tuned afterwards. One staged lab shop, so
even this figure says little about another shop.

**S4-V part 1 result (leave one dataset out, `outputs/mission/fall_video_lodo.json`).** All 14 runs finished. Le2i is
missing from the training and the comparison: its windows process died with a decoder crash (exit -6) and this was only
noticed after training. So two held-out groups (MCFD; UR+GMDCSA), and the `lodo_*_le2i` runs equal the final models.
Mean recall / false alarms: full frame 0.81 / 0.06, person crop 0.84 / 0.11, both 0.87 / 0.10. Picked: both.
Without OF-Syn: 0.80 / 0.45. OF-Syn helps clearly (mostly by cutting false alarms).

**S4-V part 2 result: NOT adopted as the default** (`outputs/mission/fall_verdict.json`). 5 s windows, threshold 0.840
from the leave-one-dataset-out normals. Video model (both views) against the live forest:
CAUCAFall 82% caught / 0% false alarms against 66% / 28%; GMDCSA24 subjects 1 and 4 79% / 0% against 97% / 11%.
Mean of the two sets: 80.4% / 0% against 81.5% / 20%. The rule needed "no fewer falls caught", and it catches 1.1 points
fewer, so the forest stays. Pooling all 169 clips instead would give 81% / 0% against 78% / 21% and pass; the script
averaged by dataset before any result existed, so that reading is not used. No MEVA check video flagged. Offered as an
optional mode, off by default. Neither meets the target (85% caught, 10% false) on both sets.

**Optional mode built.** `scripts/live.sh --models configs/demo_falls_video.yaml`. The app's scorer agrees with the
judging job on all 69 GMDCSA clips (`outputs/mission/fall_parity.json`); decision delay up to 1.5 s with it on. The
classifier still names the person; if nobody is tracked the fall is reported with "?".

## S4-U. Show an unclear fall as "uncertain" (rule written before the count)
A fall score from 0.5 up to the alert threshold becomes a silent Watch entry, "possible fall, uncertain". Add it if on
CAUCAFall it covers at least a quarter of the falls the alert misses and appears on at most 20% of normal clips.

## S4-R. Robustness of both fall models (`outputs/mission/fall_robust.json`; measurement, nothing tuned)
GMDCSA24 subjects 1 and 4, 69 clips, 5 s windows, tracking redone on each damaged copy. Caught / false alarms:
| picture | live forest | video model |
|---|---|---|
| as recorded | 91% / 14% | 79% / 0% |
| JPEG quality 15 | 73% / 17% | 76% / 0% |
| 5 frames a second | **36%** / 6% | 76% / 0% |
| people three times smaller | 73% / 17% | **55%** / 0% |
| darkened to under a third | 70% / 14% | 82% / 0% |
The live forest should not be used on a camera below about 10 frames a second (not measured in between). "as recorded"
differs from S4-V (97% / 11%) because tracking was redone from re-encoded files: on 33 falls two clips are 6 points.

## S4 outcome
Live model unchanged (forest) with the silent "uncertain" entry; video model optional. Confirmation over time (upright,
fast drop, stays low) was tried as candidates in F1 and lowered recall, so it is not added. Cues: crouching SIMULATED
ONLY, hands over face partial, arm motion partial (S5-A and `posture_cues.json`); facial emotion stays unused.
Target (85% caught, 10% false alarms, new places; 1 false alarm an hour) is not met. Locked HARE score: Sprint 8.

## S6-V. A video model on person crops, judged across shops (rule written before any score)
VideoMAE-Base fine-tuned on 16 frames of a wide person crop. Direction 1: train on MNNIT, score unseen shops
(UCF-Crime TRAINING shoplifting against training normal videos; a video's score is its highest 5 s window). Direction 2:
train on UCF training videos (weak labels: the highest window of each shoplifting video is taken as theft), score
MNNIT. Within MNNIT 5-fold is reported only to show whether it learns at all. Counts as working if AUC >= 0.75 on the
unseen shop in either direction, and even then it ships as experimental: no unused real theft video set exists to lock.

**S6-V result: does not transfer, not used** (`outputs/mission/theft_video.json`). Trained on MNNIT, scored on UCF shops:
AUC 0.63, 3% caught at 5% false alarms (88 videos, 29 thefts). Trained on UCF, scored on MNNIT: AUC 0.67, 26% caught.
Bar 0.75: missed both ways. Within MNNIT (5-fold, same shop and actors) AUC is 0.93, 78% caught: it learns the shop, not
theft. This is the main finding of the sprint: a same-shop test would have looked like success.

## S6-N. Fifth attempt: "unusual for this shop" by appearance and motion (rule written before any score)
Question from SPRINTS 6.2: does the new shop's own normal footage fix the transfer? S6-P tried it on body pose only.
Method (`scripts/mission_theft_normal.py`): frozen VideoMAE (Kinetics) features of 16 frames of the wide person crop, 5 s
windows; score = mean cosine distance to the 5 nearest windows of the shop's NORMAL clips (5-fold: a clip is never
compared with its own fold; theft clips are compared with every fold's normals and averaged). Combined score = mean of the
ranks, against the shop's normal clips, of this distance and of the unchanged S6-C sentence score. MNNIT, development.
Pass: combined AUC >= 0.75. Pass or fail, theft ships as experimental "Watch" at most, off by default, because there is no
unused theft video set to prove it on. After this the sprint stops trying (5 attempts).

## S7-D. Demo mode shows false alarms (found 26 Dec, nothing tuned)
First run of demo mode. On the CAVIAR lobby clips (people about 34 px tall, seen from above) ordinary walking raised a
false Distress alert and a false suspicious Watch in every clip; a GMDCSA home clip raised a false violence Potential
(0.86). The scenes stay in the playlist and say so on screen. One other lobby clip was replaced. The live fall model
should not be trusted on small people seen from above (S4-R shows the same for small people).

**S6-N result: passes its AUC bar by a hair, useless as an alarm** (`outputs/mission/theft_normal_mnnit.json`). Combined
AUC 0.763 (distance alone 0.69, sentences alone 0.72 on the 178 clips with a person), but only 20% of thefts caught at 5%
false alarms, against 45% for the sentences alone. The shop's own normal footage does not fix the transfer.

## S6 outcome (5 attempts: S6-P, S6-C, S6-V twice, S6-N)
Target (70% caught, 5% false alarms, unseen shop) not met by anything. Decision: suspicious activity is EXPERIMENTAL and
**off by default** from now on, per camera, always at the silent level Watch. Two options in Camera setup: each person's
behaviour (paper 3; 0% caught in the unseen shop) and "hiding goods in a shop" (the S6-C sentences, `src/experts/
shop_words.py`; 51% caught at 4% false alarms in 5 s windows, threshold set on the same 182 clips). SPRINTS 6.3 (till, shelf
context) and 6.4 (a language model that checks flagged clips) were not built: no footage with timed labels to test
either, and nothing reliable to check. No crime is named: the words are "Behaviour to watch".

## S10-F. The video fall model becomes the default: Daya's decision, made after seeing the test results (27 Dec)
**This is not a result of the rules above.** Rule S4-V did not adopt this model, and PREREG_FINAL.md said it would not
become the default whatever the locked sets showed. On 27 December, after reading the final results (HARE: 51% caught / 5%
false alarms against 58% / 21%; OOPS: 84% / 27% against 64% / 25%), Daya chose it. So the choice was made on test results:
HARE and OOPS figures can still be quoted for this model (it was frozen before they were scored), but not as proof that
it was the right choice; that needs new footage. Weights and threshold (0.840) are unchanged; nothing was retrained or tuned.
The old model stays available as a switch.

False alerts an hour (method written before any score was seen, `scripts/fall_switch_meva.py`): the 10.81 h of MEVA used
once before with the old model. Every window is scored offline; then the real live app plays, at real speed, every video
with a window at 0.5 or more, every video in which the old run raised an alert, and four others (seed 42) as a check.
Every alert counts as false. The result is reported whatever it is and changes nothing.

**S10-F, false alerts an hour** (`outputs/mission/meva_video_fall.json`, finished 28 Dec 03:03; second use of the footage).
Falls: 0 alerts in 10.81 h (95% interval 0 to 0.34 an hour) against 20 (1.85 an hour) with the earlier model. The highest of
15,510 window scores is 0.44, threshold 0.84. The same scoring code gives 0.99 on two known falls, so the zero is not a fault
of the code. All kinds: 2 alerts, 0.19 an hour [0.02, 0.67], both at camera G639 and both "Potential": violence 0.55 (people on
the stairs, the same as before) and "hands covering face" (one person on the stairs).
**Limit found afterwards:** the hands alert came in a video where the earlier run had none. The method assumed that this cannot
happen in the 109 videos not played, so for alerts other than falls the count is a lower bound. The four check videos gave none.
1,235 frames skipped tracking; slowest decision 2.03 s. This changes no setting. It is no proof that the choice was right: the
model was chosen on other results, and it still misses half of the falls on CCTV.

**S10-F, demo clips** (`docs/build/fall_switch/`, both model sets). The six clips give the same alerts with either fall model,
and identical violence scores. In demo mode the video model misses the acted fall at home (highest score 0.19; the lying-down
rule still speaks) and raises a fall alert in the fight scene; both scenes now say so, and a fall it catches was added.

**S10-F, found while switching.** (1) Reviewing a recording always used the earlier fall model, whatever the model file said;
it now uses the configured one. (2) The optional file had theft detection on for recordings; it is off in the new default.
(3) The alert's threshold on screen was the other model's. (4) The video model held the GPU for half a second, so 15% of
frames skipped tracking in the fight clip (227 of 1,549); with the lock taken per view and a queue of 16 frames it is 3,
with the same scores. Decision delay there: median 0.90 s, at most 1.06 s (0.45 s and 0.49 s with the earlier model).
(5) CAUCAFall in 5 s windows is 80% / 0%, not the 82% of S4-V, which joined the two views' best windows after the fact.

## D1. Calling for help: plain rule against a small temporal model (rule written before any score, 27 Dec 18:10)
Tuning clips only (MCAD, 10 people, 3 cameras; MEVA 2.7 h of normal tracks). The model is a small 1D convolution over 2 s of
hand, elbow and shoulder positions, trained without the person being scored (5 groups of 2 people). Its threshold and the
plain rule's thresholds are both set so that at most 5% of the non-waving clips fire. The plain rule stays unless the model
catches at least 10 points more waving clips AND raises no more events an hour on MEVA.
Clips last 3 to 8 s, so both are judged with a 2 s hold.

**D1 result: the plain rule stays** (`outputs/distress/temporal_help.json`, 865 clips, 120 of them waving). At 5% false clips the
small temporal model catches 70% of MCAD's waves, but it fires in 60 windows an hour on normal MEVA footage: the second
condition fails. The plain rule catches 15% with a 2 s hold, at 1.3% false clips. The reason is in the clips: these waves are
greetings of about 2 s, often with the hand beside the chest (looked at in tuning clips). A rule that ignores short greetings
has to miss most of them. The sprint asks for exactly that, so the 80% target cannot be met on MCAD waves.

## D2. Calling for help, third form: arms raised and lowered again and again (added after seeing KTH tuning clips)
KTH people 1 to 8 wave by lifting both arms and dropping them, the usual signal at a distance; the first rule wanted a hand
that stays up and caught 8% of them. `scripts/distress_lifts_grid.py` chose the size and number of swings by the rule at the
top of that file (`outputs/distress/lifts_grid.json`).

## D3. Crouching and hands at the face on 2.7 h of normal MEVA tracks (tuning)
Crouching held 5 s: 26 to 111 events by threshold (10 to 42 an hour), nearly all people sitting. Not usable alone. One hand
at the face for 5 s: 2; both hands: 0. The protective sign is therefore both hands at the face or head, or a hand there while
crouched low. No real labelled clips of it exist, so how many it catches is unknown.

**D2 result** (31 KTH waving clips of people 1 to 8, `outputs/distress/lifts_grid.json`): swing 0.9 torso lengths, 5 swings, top 0.15
above the shoulder: 94% caught, 0% of the other KTH and MCAD clips, 0.4 events an hour on MEVA tuning tracks.

## D4. Sudden running of several people: off by default
`outputs/distress/running_grid.json`, 60 settings: none catches either run in UMN place 1 (tuning), at any false alarm rate.
Cause: the video is 320x240 and people are small. The tracker holds 1 to 5 people while they walk and 0 to 2 once they run, and
the rule needs at least 3. MEVA tuning tracks: 0 events for the settings printed. The sign stays in the app as an experimental switch, off.
The locked UMN places (2 and 3) are NOT scored, so they stay unused. Staggering: no open labelled clips found, not built.

**Final settings of calling for help** (full tuning set: 1,191 MCAD and 128 KTH clips; `outputs/distress/help_whole.json`). The rule of
`distress_help_grid.py` was applied to the whole sign, because its two forms share the limit of one event an hour. The grid's first
row goes over it (1.1); the second passes: `turns` changes from 1.0 to 0.5, everything else stays. Tuning figures: KTH waving 94%,
MCAD short waves 18%, other clips 0% and 1%, 0.75 events an hour on MEVA. Arm raising keeps its setting on all 32 KTH clips.

## D5. How close is "a hand at the face"? (rule written 27 Dec 20:30, after the first simulated check, before any locked scoring)
At the untuned limit of 0.8 shoulder widths the sign caught 2 of 10 simulated clips: the wrists are visible but further from the
nose. `scripts/distress_face_grid.py` tries 0.8, 1.0, 1.2, 1.4. **Rule:** at the 5 s hold, at most 1% of the MCAD and KTH tuning
clips and at most 1 event an hour on MEVA tuning tracks for this sign, and 0 of the 30 simulated look-alikes; among those the most
simulated clips caught; on a tie the smaller limit. The simulated figure is then a tuning figure and is reported as such.

**D5 result: 0.8 stays** (`outputs/distress/face_grid.json`). Simulated clips caught: 2, 2, 2, 4 of 10; events an hour on MEVA: 0.7, 1.9,
6.4, 17.6. Only 0.8 passes. Hands over the face is therefore a weak sign: 2 of 10 simulated clips, no real recall known, Watch level.

## D6. Arm raising must be done with both arms (rule written 27 Dec 20:36, after one live round of demo mode, before any locked scoring)
In the live round, "arms raised and lowered" was reported wrongly in the CAVIAR scene (seen from above) and in the fight scene: one
wrist at a time. The signal it stands for uses both arms. **Rule:** adopt "both arms" if KTH waving caught on tuning people drops
by at most 5 points and events on MEVA do not rise.

**D6 result: adopted** (`outputs/distress/help_whole.json`). KTH waving 94% to 91%, MEVA 0.75 to 0.37 events an hour, MCAD unchanged. Of the two
wrong reports, the fight scene is clean; the scene from above still gives one Watch entry (one hand raised) in 36 s.

## D7. Distress signs on the locked sets, scored once (27 Dec 20:39, commit 1b33b88, `outputs/distress/final.json`)
| Sign | Caught (95% interval) | False on clips |
|---|---|---|
| Calling for help, both arms (KTH, 17 new people) | 66 of 68, 97% (90 to 99%) | 0 of 203 |
| Calling for help, short greeting waves (MCAD, 10 new people, 2 new cameras) | 3 of 80, 4% (1 to 10%) | 3 of 672, 0.4% |
| Down, not moving (HuMoLs videos of 12 s or longer) | 3 of 8, 38% (14 to 69%); all 15 videos: 3 | 2 of 86 sitting or standing, 2.3%; 0 of 1,023 MCAD and KTH clips |
| Protective posture | no real clips; simulated 2 of 10 (tuning figure) | 2 of 752 MCAD, 0 of 271 KTH, 2 of 101 HuMoLs |

KTH is an easy set: one person, plain background, arms facing the camera. **Why "down" misses** (looked at after scoring, nothing
changed): of the 8 long lying videos, 3 of the 4 filmed from the side are caught and 0 of the 4 filmed from above or end-on. There
the line from shoulders to hips points up in the picture, so the rule takes the body for upright.

**Normal footage, 2.0 h of MEVA** (its second use). First count, everybody taken as motionless: 5 alerts, all "down", 2.5 an hour, plus 2
Watch entries. With the movement measured from the picture (`scripts/distress_final_movement.py`, decision rule committed before
measuring): **1 alert, 0.5 an hour**, and 2 Watch entries. So by that rule the sign keeps raising alerts.

## D8. Late decisions in a crowd (found in the 30-minute stability test, 27 Dec)
With 15 to 20 people in view (MEVA G421, minutes 2 and 3) decisions came 4.9 to 5.1 s after the window (median; slowest 7.9 s). The 6-hour run of
26 Dec, with the earlier fall model, had 0.9 to 1.1 s there: the video fall model added load. Two changes, no model or
threshold touched: the GPU is shared in turns (`src/live/turns.py`), and the violence model, which needs no tracks, runs while
the tracker catches up. Same file, 5 minutes each: median in the crowded minutes 2.2 to 2.5 s with the first change, 1.4 to 1.8 s
(slowest 1.97 s) with both. About half of the frames are still skipped by the tracker in such a crowd. The machine's other load
was not controlled, and each setting was run once.
