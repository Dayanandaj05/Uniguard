# Final evaluation: written and committed before any locked set was scored (26 Dec 2026)

Nothing in the table is changed after a result is seen. Bugs in screens or controls may still be fixed; code that
produces scores may not (if a crash forces a change there, it is stated with the result). Every set is scored once; the
scorers refuse to overwrite a result. Results are reported whatever they are.

## Frozen system (`configs/demo_mission.yaml`, git tag `prereg-final`)
| Part | File (sha256, first 16) | Setting |
|---|---|---|
| Person detector and pose | `weights/yolov8n-pose.pt` (c6fa93dd1ee4a2c1) | DeepSORT, as in the app |
| Violence | `weights/mission/violence/final.pt` (892fa8eb9558c60b) | Potential 0.5000, Critical 0.99947 |
| Falls, live | `cache/demo_models/fall_classifier.joblib` (c7992a8c699bfc33) | 0.649966 |
| Falls, optional video model | `weights/mission/fall_video/final_full`, `final_crop` (3b404e7c40868169, 38ebffeea9bd98c2) | 0.840423 |
| Zone rules | `src/rules/` | zones of `configs/cameras/caviar_lisbon_locked.json`, stay 8 s, `movers` on, default parameters |
| Object rules | `src/rules/objects.py` | wait 10 s, default parameters |
| Suspicious activity | experimental, off by default | not part of the default app; nothing to lock-test it on |

## Sets, scorers and what counts
| # | Set | Command | Main figures |
|---|---|---|---|
| L1 | HARE, 5,739 clips, 4 CCTV cameras (LOCKED) | `mission_hare.py` (Kaggle), then `mission_locked_falls.py hare` | falls caught; false alarms on WALK, SIT, NGU, NGD (getting up / down) together and by class; day and night |
| L2 | OOPS-Fall, 818 (allowed second read) | `mission_oops.py` (Kaggle), then `mission_locked_falls.py oops` | the same. The live model is unchanged since the first read, so only the video model is new here |
| L3 | Surveillance Camera Fight, 300 (allowed regression read) | `mission_scfd.py` | caught, false alarms, both levels; also without look-alikes of the training set |
| L4 | CAVIAR Lisbon, 52 videos (LOCKED) | `mission_zone_eval.py track --movers`, then `score` | entries and stays caught; false alerts an hour; both views together, then each |
| L5 | CAVIAR INRIA, 5 bag clips (LOCKED) | `mission_bag_lock.py` | left 4 timed events, removed 1; other alerts |
| L6 | PoseLift test, 47 videos (LOCKED, pose only) | `mission_pose_anomaly.py poselift` | frame AUC; theft frames caught at 5% of normal frames (threshold from the same frames, so optimistic) |
| L7 | MEVA G329, G638, G639, 132 files, about 11 h (LOCKED) | `mission_meva_live.py`, whole live app at real speed, 720p | alerts an hour with exact 95% Poisson interval, by category. No zones drawn, object rules off (the default app). Every alert counts as false; Watch entries are counted apart |

HARE clips whose labels are "getting down" may look like slow falls; they count as false alarms if flagged, as labelled.
If the Kaggle time limit cuts L1 off, the scored part is a seeded random sample of all clips and is reported as such.
The Lisbon zones were drawn from the first frame of one video per view (OneLeaveShop1cor, OneLeaveShop1front), which was
looked at for that purpose only. For L5, the names of the annotation labels (not their times) were read to write the scorer.
L7 files were downloaded and re-encoded to 720p without being opened.

## Status rules, fixed now
- Falls PROVEN only if L1 shows at least 85% caught and at most 10% false alarms, and L7 at most 1 fall alert an hour.
- Violence PROVEN only if L3 shows Potential at least 85% caught and at most 5% false alarms AND Critical at least 70%
  caught and at most 1% false alarms, and L7 at most 1 violence alert an hour. L3 is a second read of a set that shares
  some look-alikes with the training data, so even then the word "proven" carries that note.
- Zone entry, loitering, object left, object removed: PROVEN at 90% caught and at most 1 false alert an hour. With fewer
  than 20 events a pass is still reported as PARTIAL.
- After hours: uses the same detection as zone entry; no real after-hours footage exists, so PARTIAL at best.
- Anything that misses a target is PARTIAL; anything near chance is NOT WORKING.
- The optional fall video model does not become the default whatever L1 or L2 show; that choice was made by its own rule.

## Then
- Live against offline: 6 of the L4 videos (seed 42) and 4 of the L7 files (seed 42) are also run through file analysis
  or, for L4, through the live engine. Expected: the same alert categories per video and violence scores within 0.02.
- Stability: `scripts/soak.sh --hours 6` with faults, on mains power, nothing else heavy running.
