# Distress audit, falls excluded (27 Dec 2026, read only)
Nothing was trained, tuned or changed, and no locked or test set was scored. UNKNOWN = not recorded or not found.
Short names for sources: PC `outputs/results/posture_cues.json`; PH `outputs/results/pose_rules_heldout.json`; AT
`outputs/results/alarm_tuning.json`; TC `outputs/distress_audit/tuning_cues.json` (today: present rules replayed on
saved TUNING keypoints only); SIM `outputs/experiments/2026-12-25_sim_logic/logic.json`; FA
`docs/build/false_alarms_demo_new.json`; ML `outputs/mission/locked_meva_live.json` and its saved `incidents.db` files in
`cache/mission/meva_live/part0*/store/`. PC, PH, AT, SIM, TC and ML are on this Mac, not in git.
## 1. Current state
Final tag `mission-final` (same commit as `sprint-9`). Sprint results (STATE.md, OUTCOME.md, EXPERIMENTS.md):
- S0-1: base checked; LOCKED.md committed before training.
- S2: zone, stay, hours and object rules. Locked: entries 87%, stays 81%, but 69 and 40 false an hour.
- S3: violence retrained. Locked: 86% caught, 2% false; Critical 60% / 0%.
- S4: video fall model built, optional and off (51% / 5% on HARE, against 58% / 21% live).
- S5: Blender logic test, 80 clips. Crouching and hands-over-face were tried here only as simulations.
- S6: five theft attempts, none transfers to a new shop; off.
- S7: operator screens, review export, demo mode.
- S8: all locked sets scored; 1.94 false alerts an hour over 10.81 h; 6 h run passed.
- S9: clean start tested, 34 functions graded: 12 proven, 18 partial, 2 not working, 1 simulated only, 1 excluded.
- Non-fall distress got no sprint of its own: its rules date from 17-18 Dec and were never improved.
Unfinished: own camera, own filming, real Telegram message, choice of fall model, two licences (HUMAN_TODO.md).
## 2. Every non-fall sign
Files: D = `src/experts/distress.py`, R = `src/person/pose_rules.py`, Y = `configs/pose_rules.yaml`. All are rules on YOLOv8n-pose points
(confidence >= 0.30), per tracked person, inside one 5 s window. No learned model exists for any non-fall sign.
| Sign | In code? | On? | Method, file | Exact definition | Threshold from | Level | FUNCTIONS.md |
|---|---|---|---|---|---|---|---|
| Crouching | yes | NO | rule, R+D | knee angle < 90 deg, or upright torso with hip-to-ankle height < 1.1 torso lengths; hold = off | height: tuned on UTD squats 1-5; off because no hold met the 5% false-alarm budget (AT) | none | F06 SIMULATED ONLY |
| Curling up | no | - | - | - | - | - | not listed |
| Hands over face | yes | yes | rule, R+D | EITHER wrist < 0.60 shoulder widths from nose, 2 s | 0.60 starting guess, never tuned; hold from AT | Potential | F07 PARTIAL |
| Raised hands | yes | yes | rule, D | BOTH wrists above nose, 1 s | hold from AT | Potential | F08 PARTIAL (shared row) |
| Waving for help | no | - | - | one-armed or moving wave is not covered | - | - | not listed |
| Abrupt arm motion | yes | computed, never alerts | rule, R | smoothed wrist speed > 2.5 torso lengths/s, 5 frames, any moment | tuned on UTD boxing 1-5 | none | F08 PARTIAL |
| Clutching chest or head | no | - | - | hand on head can fire hands-over-face by accident | - | - | not listed |
| Staggering | no | - | - | - | - | - | not listed |
| Slow slump or collapse | no | - | - | only seen once lying 3 s | - | - | not listed |
| Lying down | yes | yes | rule, D | shoulder-hip line > 45 deg from vertical, 3 s | 45 deg from P2; hold from AT | Potential | none of its own |
| Lying still a long time | no | - | - | no stillness check, no timer beyond the 5 s window | - | - | not listed |
| Running in panic | no | - | - | - | - | - | not listed |
| Facial emotion | model only | NO | MobileNetV2, `src/experts/emotion.py` | FER-2013 fear/anger/sadness | none for alerts | none | F09 NOT WORKING |
| P2 "defensive stance", "slumped shoulders" | no | - | - | named in P2 text, no definition there | - | - | not listed |
## 3. Results per existing sign
Held-out = subjects not used for tuning, scored once and now used up: GMDCSA24 1 and 4, UTD-MHAD 6-8, KTH 17-25 (211 clips; 14 people;
3 sources). Clip-level [95% CI]. No AUC exists for any posture sign (the rules give yes/no).
| Sign | Data | Recall | False alarms on clips | False an hour |
|---|---|---|---|---|
| Lying down | held-out; 33 FALL clips as a proxy, 178 other | 14/33 = 42% [27, 59] | 5/178 = 2.8% [1.2, 6.4] (PC) | with hands: below |
| Crouching, 1 s (off) | held-out; 11 UTD squats, 200 other | 3/11 = 27% [10, 57] | 22/200 = 11% [7, 16] (PC) | UNKNOWN |
| Crouching, any frame | held-out UTD, 58 clips | 7/11 = 64% | 4/47 = 9% (PH) | UNKNOWN |
| Crouching, 1 s | tuning, 85 normal home clips | - | 39% (AT) | UNKNOWN |
| Hands over face | held-out, 0 positive clips | never measured | 1/211 = 0.5% [0.1, 2.6] (PC) | below |
| Raised hands | held-out, 0 positive clips | never measured | 2/211 = 0.9% [0.3, 3.4] (PC) | 0 seen |
| Arm motion | held-out UTD, 59 clips, boxing as proxy | 11/12 = 92% | 12/47 = 26% (PH) | UNKNOWN |
| Arm motion | held-out KTH, 72 clips | 36/36 | 36/36 walking clips (PH) | UNKNOWN |
| Crouching / hands over face | SIMULATED, 80 clips | 6/10; 4/10 | 0; 3 extra (SIM) | - |
| Emotion | tuning, 161 clips (117 with a face) | AUC 0.43 on fall vs normal (`emotion_cue.json`) | - | - |
Emotion on FER-2013 photos: accuracy 0.67 (`emotion_fer2013.json`); that is not video or CCTV.
**Per hour, live app, all posture alerts together:** locked MEVA 10.81 h, 3 cameras: **0** (95% upper limit about 0.34 an hour; ML). Development MEVA
0.667 h: **2**, one lying down and one hands over face, 3.0 an hour [0.4, 10.8] (FA and `cache/soak/20261225-065726`). MEVA was not hand-checked.
**Never tested on a real positive:** hands over face, raised hands. **Only on stand-ins:** crouching (exercise squats), arm motion (boxing), lying
down (falls). **Not built, so untested:** curling, waving, clutching, staggering, slumping, long lying, panic running.
## 4. Mistakes
Held-out clips have no saved per-clip output, so their individual mistakes are UNKNOWN. These come from TUNING clips (TC) and I looked at the frames.
- **Lying down, misses** (63 of 76 tuning falls do not fire): (1) body points lost once on the floor: 47 of the 63 have shoulders or hips
  "unknown" in over half the track-frames; (2) clip too short: 31 of 63 are under 5 s; (3) broken tracks, as a fallen person gets a new ID.
- **Lying down, false** (4 of 85): (1) bending over while standing (s2_normal_04); (2) resting on a bed or floor (s2_normal_16, s3_normal_08);
  (3) kneeling forward (s2_normal_19). The live false alert was also a person bending over a counter in a corridor. **Wrong definition:** torso only, legs ignored.
- **Crouching, misses:** 18 of 20 UTD tuning squats fail the 1 s hold: (1) squat too short; (2) front view hides the knee bend; third cause UNKNOWN.
- **Crouching, false:** (1) sitting on the floor (s2_normal_13, s3_normal_06); (2) crouching at a cupboard (urfd_normal_03); (3) a deliberate
  squat (urfd_normal_26). The posture is often read correctly; it is simply **not distress by itself**.
- **Hands over face, misses:** only simulated positives: 6 of 10; causes not recorded: UNKNOWN. A likely one is the nose hidden by the hand: the rule then says "unknown".
- **Hands over face, false:** 0 of 85 normal tuning clips. It fires on 3 of 76 fall clips: twice one hand on the head while standing (s3_fall_05, _19; a
  headache pose), once lying down with hands by the face (s2_fall_14). The live MEVA case: cause UNKNOWN (its picture is no longer kept).
- **Raised hands, misses:** UNKNOWN, no positives. **False:** 0 of 85 normal; 2 of 76 fall clips: hands on head (s2_fall_14), lying with an arm up (s2_fall_08).
- **Arm motion, misses:** 1 of 12 held-out, clip not saved. **False:** 84 of 85 normal home clips, 64 of 64 KTH walks, 19 of 40 walks on the spot:
  (1) normal arm swing; (2) jitter on small people (KTH median about 70 px tall); (3) one fast moment is enough. Unusable as defined.
## 5. Against paper P2 (`papers/ADCOM_2025_paper_78 (1).pdf`, on this Mac only)
| P2 proposed | We built | Difference |
|---|---|---|
| Emotion: MTCNN + MobileNetV2 (fear, sad, angry), 66-71% | trained, 67% on FER-2013 | not used: AUC 0.43 on our clips |
| MediaPipe, 33 points | YOLOv8-pose, 17 points, tracked per person | no hand or finger points |
| Crouch: knee < 90 deg | same, plus a height test | off |
| Lying: inclination > 45 deg | same, held 3 s | 3 s hold added |
| Hands over face: ELBOW angle < 90 deg | wrist near nose | ours is stricter; P2's would fire on any bent arm |
| "Raising hands" in Table 1, never defined | both wrists above nose | our own definition |
| Emotion + posture = "Needs Help"; one alone = "Potential Distress" | posture alone = Potential; fall = Critical | **no path from a non-fall sign to the top level** |
| Both fail = "No Distress" | "unknown", but no message to the operator | safer inside, invisible outside |
| Gender (DeepFace) | left out (ethics) | stated deviation |
| Telegram to contacts | built, dry run only | never really sent |
P2 reports no test of its final distress decision, only of its parts.
## 6. How signs combine now (`src/app/pipeline.py`, `src/live/incidents.py`, `configs/alerts.yaml`)
- **No adding up.** The first posture of the first person found sets the category. Two weak signs, or two people, count as one. There is no distress score.
- **Duration:** only the 1-3 s hold inside one 5 s window. No 2-window rule for postures (violence has one). Time is not carried between windows, or past an ID change.
- **Level:** always Potential, never rises. It does go to Telegram if sending is switched on (`min_level: Potential`).
- **Operator sees:** a short headline, "Check on the person.", and a reason such as "lying down held by ID 198", with clip and trigger joints marked.
- **Falls:** a fall in the window hides every posture. An open posture incident turns into the fall (Critical). In file review, lying down within 30 s after a
  fall is treated as the same event. So a person still down after 5 minutes gets **no stronger alert**: the clearest gap.
- **Violence:** separate incident; both can be open. In file review the window label shows violence first, but the live app still reports the posture.
- An incident closes after 30 s without the sign.
## 7. Data
**a. Held now**
| Set | Clips, minutes, people, places | Useful labels | Licence | State |
|---|---|---|---|---|
| GMDCSA24 subj. 2-3 (video) | 91; 13.2; 2; homes | bend, sit, lie on bed (look-alikes) | CC BY 4.0 | tuning |
| URFD (video) | 70; 6.7; UNKNOWN; 1 room | crouch, sit, lie (look-alikes) | CC BY-NC-SA 4.0 | tuning |
| UTD-MHAD (keypoints only) | 190; 10.8; 8; 1 lab | squat, sit/stand, boxing, walk on the spot | not stated on page | 1-5 tuning, 6-8 used |
| KTH (keypoints only) | 200; 73.9; 25; 4 settings | boxing, walking | non-commercial | 1-16 tuning, 17-25 used |
| CAVIAR lobby (video) | Rest_* 4 clips and RunAway 2 clips, 3.6 in all | slump, lie, wiggle on floor, rest in chair, run away | CC BY-SA | development; people about 34 px |
| CAUCAFall / Le2i / MCFD labels | 100 / 190 / 192 videos | lying, sitting, lying after a fall | CC BY 4.0 / NC-SA / not stated | development, training |
| OmniFall OF-Syn labels (synthetic) | 12,000 videos | kneeling 182, squatting 42, lying 2,344, crawling 104 | CC BY-NC-SA 4.0 | 9.1 GB to fetch |
| MEVA labels (DIVA phase 2) | 2,212 label files | sit down 453, texting 299, phone call 90, pick up 689 (mentions in label files) | CC BY 4.0 | look-alikes only |
Sources: TC, `cache/omnifall/*.csv`, `cache/mission/meva-anno`, DATA_SOURCES.csv. Held for no sign at all: waving, clutching, staggering, curling.
Look-alikes with no labelled clips held: tying shoes, scratching the face, stretching, exercising (except squats).

**b. Not used yet** (page read today unless marked)
| Set | Matching classes | Size and camera | Licence, access |
|---|---|---|---|
| NTU RGB+D 120 | A42 staggering, A44 headache, A45 chest pain, A48 nausea, A23 waving, A95 hands up, A80 squat; look-alikes A16 shoe, A28 phone, A104 stretch, A103 yawn, A99 run on spot | 114,480 samples, 3 Kinects, indoor lab; RGB 136+124 GB, 3D skeletons 5.8+4.5 GB. Per class about 950 (average; not confirmed) | academic only; account, form, **supervisor's institutional email**; wait UNKNOWN |
| UTD-MHAD full | right-hand wave (3), arms crossed on chest (6), jog on spot (22), sit/stand, squat | 861 sequences, 8 people, about 32 per class; RGB 1.1 GB | direct download; licence not stated |
| KTH, unused classes | hand waving, running, jogging, clapping | about 100 files per class, 25 people, 160x120; 0.15-0.22 GB each | non-commercial, direct download |
| HMDB51 | wave, run, fall on floor; sit, stand | 6,849 clips, films and web, not CCTV; about 2 GB | CC BY 4.0, direct (Serre lab page) |
| PKU-MMD | waving; others not confirmed | 1,076 videos, 66 people, 3 views; size not confirmed | not confirmed |
| Toyota Smarthome | sitting, eating and similar look-alikes (names not confirmed) | 16,115 clips, 18 seniors, 7 cameras in 1 flat | academic only, form, institutional email |
| ETRI-Activity3D | waving; lying not confirmed | 112,620 samples, 100 people; RGB 296 GB (search result only) | membership; licence not confirmed |
| UP-Fall | lying, sitting, picking up | 17 people x 3 tries, 2 cameras (search result); size not confirmed | public; licence not confirmed |
| UAV-Human | "calling for help", "escaping" named in the paper | 155 classes, 119 people, drone view | access and licence not confirmed |
| AVA v2.2 | crouch/kneel, run/jog, hand wave, lie/sleep, bend, phone | films, 80 actions; clips must be fetched from the web | label licence not confirmed |
| UBnormal | not confirmed | synthetic scenes | CC BY-NC-ND 4.0, direct |
No public CCTV set with labelled real distress (clutching, staggering, begging for help) was found.

**c. Locked sets.** Used up: HARE, OOPS (twice), Surveillance Camera Fight (twice), CAVIAR Lisbon and bags, PoseLift, MEVA G329/G638/G639, RWF-2000 and
UCF-Crime tests, and GMDCSA24 1 and 4, UTD 6-8, KTH 17-25 for the present signs. All 28 cameras in the MEVA clip table already appear in our plans or scripts, so none is clearly fresh.
Unseen and usable: NTU (if granted), HMDB51, KTH and UTD unused classes, UP-Fall, Toyota, ETRI. **None is CCTV of real distress.** Daya's own filming would be the best locked set.
## 8. Models and speed (M4, 30 frames/s)
Reusable: YOLOv8n/s/m-pose and YOLO11s-pose; DeepSORT tracks, person crops and keypoint features (`src/person/fall_classifier.py`); VideoMAE-Base (Kinetics,
violence and fall versions); CLIP B/16; DINOv2 S/B; CATA. Saved keypoints: 142 held-out and 248 tuning action clips, all fall sets.
| Step | Time | Source |
|---|---|---|
| Tracking and pose | 23 ms a frame median, 40 ms p95: about 1.7 s per 2.5 s step | `docs/build/bench_stage2_30min.json` |
| Violence model | 0.41 s per step | same |
| Decision delay, default set | median 0.42 s, max 1.28 s | `outputs/mission/soak_6h.json` |
| Decision delay with the video fall model | up to 1.5 s | EXPERIMENTS.md S4-V |
**Room left (estimate):** the delay limit is 2.0 s, so about 0.7-1.3 s of delay, but tracking plus violence already take about 2.1 s of every 2.5 s. A keypoint
model or rules (a few ms) fit easily. A third video model does not fit beside the video fall model; alone it would be tight.
## 9. Resources (27 Dec, 13:20)
- Kaggle GPU: **18.78 h left** of 30, resets 2 Jan 2027 00:00 UTC (05:30 IST); keep 3 h spare, so 15.8 h. TPU 20 h. Last job ran 26 Dec; none of ours is active.
- Disk: 56 GB free. `cache/mission` 14 GB and `cache/kaggle_runs` 10 GB are the largest folders. NTU RGB video would not fit here: use Kaggle.
- Claude usage left: UNKNOWN (not visible here).
- Network this week: a 7 MB Kaggle output stalled at 0% (EXPERIMENTS.md F2), changedetection.net did not answer (LOCKED.md); today the PETS2009 page failed.
## 10. My view (ESTIMATES, not results)
Scores 1-5. Value = to a guard; chance = works on real footage within 24 h; data = labelled data we can get today.
| Sign | Value | Chance | Data | Verdict |
|---|---|---|---|---|
| Lying still a long time | 5 | 4 | 3 | **ADD first** |
| Waving or raised hands | 4 | 3 | 4 | **IMPROVE** |
| Running | 3 | 3 | 3 | **ADD** as "running", not "panic" |
| Clutching chest or head, hands over face | 4 | 2 | 1 (4 with NTU) | **IMPROVE only if NTU arrives** |
| Staggering | 4 | 1 | 1 (3 with NTU) | later |
| Slow slump | 4 | 2 | 1 | covered by lying still |
| Crouching or curling | 2 | 2 | 2 | keep off; use as a supporting sign |
| Arm motion | 1 | 1 | 2 | **DROP** |
| Facial emotion | 2 | 1 | 1 | **DROP** (state as tested, no use) |

1. **Lying still.** Rule: body low AND legs not upright AND little movement for 10 s, carried across windows and ID changes by position; rises to Critical at 30 s,
   also after a fall. 0-1 GPU h. Risk: body points vanish on the floor; beds and sofas. Target: 70% of long lies, at most 0.3 false an hour.
2. **Help signal.** Wrist above shoulder, held or waving, 2 s; small keypoint network on KTH, UTD and HMDB51 waves against MEVA phone and reach clips. 2-3 GPU h.
   Risk: greeting looks the same as calling for help, so the text must say "waving". Target: 70% caught, at most 5% of normal clips.
3. **Running.** Speed in body heights a second, 1.5 s, several people raise the level. 1-2 GPU h. Risk: camera angle; joggers. Target: 75%, at most 0.5 an hour.
4. **Clutching or face.** Same keypoint network on NTU A44, A45, A48 against phone, yawn, stretch. 3-5 GPU h. Risk: access may not come; lab to CCTV drop;
   small faces. Target: 60% at 5% on unseen people, shown as Potential only.
Then add a distress score so two weak signs, or one that lasts, can raise the level. That is the missing heart of P2.
## The 5 facts that matter most
1. **No non-fall sign was ever tested on real distress.** Hands over face and raised hands have no measured recall at all.
2. **The app never escalates.** A person lying for minutes stays at one level, signs do not add up, and no non-fall sign can reach Critical.
3. **False alerts are low now (0 in 10.81 h), but recall is unknown.** The arm-motion rule fires on 84 of 85 normal clips and must not be switched on.
4. **Data is the bottleneck.** The best set (NTU) needs a supervisor's email and an unknown wait. Apply now; plan as if it will not come.
5. **Resources:** 15.8 usable GPU hours, 56 GB disk, room for keypoint models but not another video model. All present locked sets are used up.
