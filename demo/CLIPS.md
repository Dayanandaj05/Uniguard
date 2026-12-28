# Demo clips

## Staff demo, 29 December (`scripts/demo_day.sh`, clips in demo/day/, not in git)
Built by `scripts/make_demo_day_clips.py`; source files and checksums in `demo/day/sources.json`. No live model was trained
on any of them. They were chosen after looking at what the system does with them, so they say nothing about accuracy.
Two first choices were replaced after a rehearsal on 28 December: a bus fight that also raised a Critical fall alert, and two waving
clips (persons 9 and 10) that did not alert every time.

| Scene | Source | Credit and terms |
|---|---|---|
| 1 Normal | MEVA, school camera G638, 7 March 2018, 75 s | Kitware / IARPA; CC BY 4.0 |
| 2 Violence | Surveillance Camera Fight Dataset, six clips of one street camera (nofi007, 008, fi085 to 088) | Akti et al. 2019; repository MIT, videos from YouTube |
| 3 Fall, 6 Missed fall | GMDCSA24 subject 1 (acted), short clips joined | Alam et al.; CC BY 4.0 |
| 4 Calling for help | KTH, person 24, third take, hand waving (acted) | Schuldt, Laptev, Caputo 2004; non-commercial use |
| 5 Zone entry | CAVIAR TwoEnterShop1front, first 60 s | EC project IST 2001 37540; CC BY-SA |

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
(GMDCSA24 subject 2). The staff demo below uses other clips. CAVIAR lobby, GMDCSA24 subjects 1 and 4 and MNNIT are development sets; the fight is a UCF-Crime training video
that was used to train the suspicious-activity model (off). The scenes were chosen to show each function, so they say nothing about accuracy.
