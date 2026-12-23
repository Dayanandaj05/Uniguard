# Five-minute demo with the live screen

## Before (10 minutes early)
Plug in the charger, close other heavy apps. Wi-Fi is not needed.

    cd ~/unigaurd && git checkout live-v2 && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true
    scripts/live.sh --source file:demo/clips/2_fall_in_a_coffee_room.mp4 --loop

Open http://127.0.0.1:8700 and press "Sound off" if you want the alarm. Say at the start: "This is a video file played
as a camera." Clips are examples chosen for variety, not evidence of accuracy; some were used in training.

| Time | Do | Say |
|---|---|---|
| 0:00 | Monitor | "One camera. The band at the top says whether anything is wrong and what to do." |
| 0:45 | Wait for the fall alert | "A fall, from body points over time. The person is a heuristic guess." |
| 1:30 | Open details | "Clip from 5 s before to 5 s after, key picture, reason, score against threshold. Confirm or false alarm is only recorded." |
| 2:15 | Incidents | "One event, one incident, filtered by type." |
| 2:45 | Stop (Ctrl+C), start with clip 1, show Heatmap and Blur faces | "Violence is judged over 5-second windows. The heatmap shows where the model looked." |
| 3:45 | Performance | "Offline figures with dataset and protocol. For falls, expect the windowed figure: 66% caught, 28% false alarms." |
| 4:30 | System | "What runs, how fast, and how each paper is used. A prototype, not a product." |

For review of a recording, start `scripts/live.sh` with no source (it is refused while a camera runs).

## If something fails
- Live view does not start: `git checkout demo-today && UNIGUARD_DEMO=configs/demo_new.yaml scripts/demo.sh` (the
  earlier Streamlit dashboard).
- Nothing starts: play `demo/recording_live/1_fall.webm` and `2_violence.webm` (in a browser), and say they are
  recordings of a real run made on 24 Dec. Remake them with `python scripts/record_demo.py`.
- "Port in use": add `--port 8702`.
