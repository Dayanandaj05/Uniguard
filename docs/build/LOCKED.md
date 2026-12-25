# Locked sets for the mission (committed before any training, 25 Dec 2026)

A locked set stands in for a new customer site. It is used for NO training, threshold, model choice or debugging,
it is not watched or looked at, and it is scored once in Sprint 8 after `PREREG_FINAL.md` is committed.

| Function | LOCKED (scored once) | TUNE (choose thresholds and models) | TRAIN |
|---|---|---|---|
| Falls | **HARE** (Zenodo 24432867, CC BY 4.0): all 5,738 clips, 4 fixed CCTV cameras | CAUCAFall, GMDCSA24 subjects 1 and 4 | URFD, GMDCSA24 subjects 2 and 3, Le2i, MCFD, EDF, OCCU, OF-Syn, MEVA train cameras |
| Zone entry, loitering, after hours | **CAVIAR Lisbon shopping centre** (all 52 videos, both views), per-frame person labels | MEVA door entries (train cameras G328, G336, G339, G424, G300, G341) | none (rules) |
| Object left, object removed | **CAVIAR INRIA LeftBag, LeftBag_AtChair, LeftBag_BehindChair, LeftBag_PickedUp, LeftBox** (5 videos) | Blender scenes; MEVA normal footage (false alarms) | none (rules); COCO-pretrained detector |
| Theft | **PoseLift** test videos with their frame labels (pose only, one real store): for pose models only | PoseLift train videos, MNNIT (already seen) | UCF-Crime training videos, MNNIT |
| False alarms (whole app) | **MEVA cameras G329, G638, G639**: the 132 files in `locked_meva_normal.txt` (about 11 h) | MEVA train cameras | MEVA train cameras |
| Violence | no new set with a clear licence (see below) | out-of-fold training predictions | existing training sets |

Already closed or used, not to be presented as locked: RWF-2000 test, UCF-Crime test (closed, never scored again);
OOPS-Fall (one more read in Sprint 8, reported as the second read); Surveillance Camera Fight (one regression read);
CAUCAFall, MNNIT shop (development data).

## Gaps, said now
- **Violence:** UBI-Fights states no licence I could confirm and CCTV-Fights needs a request form (HUMAN_TODO), so
  violence has no unused locked set. The regression read of Surveillance Camera Fight is a second read.
- **Theft:** there is no unused real theft VIDEO set with a clear licence. Every Kaggle shop set checked is a copy of
  MNNIT or cut from UCF-Crime. A video model can therefore not be locked-tested; PoseLift can test a pose model only.
  PoseLift's repository is Apache-2.0 and asks to be contacted for licensing and commercial use: research testing only.
- **Object removed:** one real event (LeftBag_PickedUp). changedetection.net (CDnet 2014) did not answer on 25 Dec;
  if it answers later and its terms allow, it may be ADDED to the locked set before any rule is run on it.
- **Small numbers:** CAVIAR's left-object clips are 5 events. Any percentage from them has a very wide interval.

## Rules for the CAVIAR lock
Only the ground-truth files' event lists may be read by the scorer. Zones for the Lisbon views are drawn once from a
single background frame per view (no person behaviour is judged from it), committed in `PREREG_FINAL.md`.
