# Demo clips

## Demo, 29 December (`scripts/demo_day.sh`; clips in demo/tests/ and demo_videos/, not in git)
Built by `scripts/make_demo_videos.py`, which lists every source file; checksums in `demo/tests/sources.json`. No live model was
trained on any of them. They were chosen after looking at what the system does with them, so they say nothing about accuracy.
Four fight clips were tried and left out because they also raised a Critical fall alert, and one because the place was empty.

| Clips | Source | Credit and terms |
|---|---|---|
| tests/normal, normal_1 | MEVA, school camera G638, 7 March 2018 | Kitware / IARPA; CC BY 4.0 |
| tests/violence, violence_1 to 3 | Surveillance Camera Fight Dataset, clips of one camera joined | Akti et al. 2019; repository MIT, videos from YouTube |
| tests/fall, fall_1 to 3, normal_2 | GMDCSA24 subjects 1 and 4 (acted), short clips joined | Alam et al.; CC BY 4.0 |
| tests/help, help_1, help_2 | KTH, persons 24, 16 and 20, hand waving (acted) | Schuldt, Laptev, Caputo 2004; non-commercial use |
| down_1, down_2 | HuMoLs, videos 1 and 32, person lying still on a sofa | University of Edinburgh DataShare 10283/8851; free use, citation asked |
| tests/zone, zone_1, zone_2 | CAVIAR shopping centre, front camera | EC project IST 2001 37540; CC BY-SA |

The older demo of the same day (tag `demo-day`) used demo/day/.

## Older demo clips (in demo/clips/, not in git)

Examples chosen for variety. They are not evidence of accuracy; the Results screen is.
The split column is for demo-safe. The demo-new violence model was trained on the whole RWF-2000 train folder, so it has
seen clips 1, 5 and 6.

| Clip | Source file | Split / use | Credit and terms |
|---|---|---|---|
| 1 violence in a cafe | RWF-2000 `train/Fight/PlHzsigAFas_0.avi` | our validation split | RWF-2000 (Cheng et al.); academic use |
| 2 fall in a coffee room | Le2i `Coffee_room_01/video (5).avi`, audio removed | not used to train the live fall model | Charfi et al. 2013, ImViA Le2i; CC BY-NC-SA 3.0 |
| 3 suspicious activity in a shop | UCF-Crime `Shoplifting006_x264.mp4`, first 20 s | our validation split (20% of training videos) | Sultani, Chen, Shah, CVPR 2018; research use |
| 4 normal at home | GMDCSA24 subject 2, normal 01 | fall-model training data | GMDCSA24; MIT / CC BY 4.0 |
| 5 normal street at night | RWF-2000 `train/NonFight/HVSv9sgz2ZI_2.avi` | our validation split | RWF-2000; academic use |
| 6 fight that demo-safe misses (demo-new catches it) | RWF-2000 `train/Fight/OTVE3eLAuUM_1.avi` | our validation split | RWF-2000; academic use |

## Demo mode (`scripts/demo_mode.sh`, clips in demo/mode/, not in git)
Eleven scenes played as a live camera; titles, credits and settings are in `demo/demo_mode.json`. Since the fall model
changed on 27 December, two of them are its training data: "Fall in a coffee room" (Le2i) and "A fall, then lying still"
(GMDCSA24 subject 2). The staff demo above uses other clips. CAVIAR lobby, GMDCSA24 subjects 1 and 4 and MNNIT are development sets; the fight is a UCF-Crime training video
that was used to train the suspicious-activity model (off). The scenes were chosen to show each function, so they say nothing about accuracy.
