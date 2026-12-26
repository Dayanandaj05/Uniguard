# Demo clips (in demo/clips/, not in git)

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
Eleven scenes played as a live camera; titles, credits and settings are in `demo/demo_mode.json`. None trained the live
models. CAVIAR lobby, GMDCSA24 subjects 1 and 4 and MNNIT are development sets; the fight is a UCF-Crime training video
that was scored, not trained on. The scenes were chosen to show each function, so they say nothing about accuracy.
