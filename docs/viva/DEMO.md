# Five-minute demo

For the staff demo of 29 December use `docs/build/DEMO_DAY.md` instead. This is the longer list of scenes.

## Before (10 minutes early)
Plug in the charger and close other heavy apps. Wi-Fi is not needed.

    cd ~/unigaurd && git checkout distress-sprint && scripts/demo_mode.sh --loop

Open http://127.0.0.1:8700. Say at the start: "These are saved clips played as if they were a live camera. They were
chosen to show each function, so they say nothing about accuracy." The name of the scene is always on the screen, and
says so when a scene is simulated or when a false alarm is expected.

One round of the fourteen scenes takes a little over 5 minutes, in this order. If you talk longer, it simply starts again.

| About | Scene | Say |
|---|---|---|
| 0:00 | Ordinary hallway | "Nothing detected. It only says that when a fresh decision exists." |
| 0:30 | Ordinary activity at home | "Here it wrongly raises possible violence. False alarms happen and I show them." |
| 0:42 | Zones and loitering | "I drew these areas. The rule names the area. From above, the fall model is easily fooled." |
| 1:24 | After hours | "The same detection with a time rule." |
| 2:00 | Fall in a coffee room | "From the picture over five seconds. Open details: clip, key picture, reason, score against threshold." |
| 2:07 | Calling for help | "A rule on body points: arms raised and lowered again and again. It says why, and for how long." |
| 2:27 | A fall, then lying still | "One incident, not two: the fall, then the time the person has not moved. The wait is 10 seconds; I shortened it here." |
| 2:38 | A fall it misses | "Here the fall model stays silent; only the lying-down rule speaks. It misses about half of the falls on CCTV." |
| 2:53 | Ordinary activity at home | "The same kind of room without a fall." |
| 3:11 | Object left (simulated) | "This one is computer-made and says so." |
| 3:54 | Fight | "Possible violence first, then Violence once two windows agree and the score is very high." |
| 4:24 | The hallway again | "Quiet again; the incident closes by itself." |
| 4:54 | Two shoplifting clips | "Experimental, off by default. One is marked Watch, the other is missed." |

Then, with the camera still running: **Incidents** (one event is one incident; Confirm and False alarm are only
recorded), **Performance** (what each function can be trusted with, results on footage kept aside), **Camera setup**
(draw a zone, set hours, choose Quiet, Balanced or Sensitive and see what each costs), **System** (speed, workers).

For your own camera: `scripts/live.sh --source webcam:0`. To review a recording, start `scripts/live.sh` with no source.
Do not try a real camera for the first time in front of the examiners: it has not been tested by the build.

## If something fails
- Clips missing: `demo/mode/` is not in git. Copy it with the weights (`scripts/pack_private.py`), or play one file:
  `scripts/live.sh --source file:demo/clips/2_fall_in_a_coffee_room.mp4 --loop`.
- The final version does not start: `git checkout sprint-7` and use the same command, or `git checkout demo-today` and
  `UNIGUARD_DEMO=configs/demo_new.yaml scripts/demo.sh` for the earlier dashboard.
- Nothing starts: play `demo/recording_live/1_fall.webm` and `2_violence.webm` in a browser and say they are recordings
  of a real run made on 24 Dec.
- "Port in use": add `--port 8702`.
