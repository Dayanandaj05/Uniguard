# Data coverage (Sprint 1). Clip counts from dataset pages; minutes only where known.

| Class | Real data: train | tune | locked | Gap -> plan |
|---|---|---|---|---|
| Normal movement, sitting, bending, lying on purpose | URFD, GMDCSA, Le2i, MCFD, EDF, MEVA | CAUCAFall, GMDCSA 1+4 | HARE (NGD, SIT, WALK) | lying on purpose is thin: OF-Syn, Blender |
| Falls (incl. hidden) | URFD, GMDCSA, Le2i, MCFD, EDF, OCCU, OF-Syn (sim.) | CAUCAFall | HARE (FALL, 1038) | none |
| Crouching | OmniFall labels "kneel/squat" in staged sets | CAUCAFall | HARE NGD (not crouch exactly) | no clean real crouch test -> Blender |
| Hands over face | none | none | none | TRUE GAP -> Blender, SIMULATED ONLY |
| Abrupt arm motion | UTD, KTH (already used) | UTD | none | no new real test |
| Theft vs normal shopping | UCF training videos, MNNIT | PoseLift train | PoseLift test (pose only) | video model has no locked set |
| Loitering, zone entry | rules | MEVA doors | CAVIAR Lisbon (52 videos) | after-hours is clock logic: unit test |
| Object left | rules | Blender | CAVIAR INRIA (4 events) | few real events |
| Object removed | rules | Blender | CAVIAR INRIA (1 event) | mostly SIMULATED |
| Violence | RWF train, RLVS | out-of-fold | none new | second read of the fight set only |
| Long ordinary footage | MEVA train cameras | MEVA train cameras | MEVA G329, G638, G639, 11 h | not hand-checked |
