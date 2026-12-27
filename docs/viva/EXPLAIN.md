# How UniGuard works, for the viva

A single-camera live prototype on one MacBook. Three papers, one person tracker, one set of alert rules.

## The path of a frame (live mode)
1. **Capture** (`src/live/sources.py`): a webcam, an RTSP camera, or a file replayed at its own speed. All three give
   (picture, time). Windows are cut by time, not by counting frames, because camera frame rates vary.
2. **Health** (`health.py`): a frozen or black picture is reported and not scored.
3. **Tracking** (`tracklog.py`, `src/frontend/tracks.py`): YOLOv8n-pose finds people and their 17 body points;
   DeepSORT gives each a number that follows them.
4. **Windows** (`windows.py`): every 2.5 s, the last 5 s.
5. **Scoring** (`models.py`): violence over the whole picture; a fall score for the picture and for a crop
   around the people (the average decides), and held postures per person.
   Suspicious behaviour only if somebody switches the experiment on for that camera.
   **Rules** (`src/rules/`) run beside the models: someone enters a drawn zone, stays too long, is there outside hours,
   or an object appears or disappears. They need a zone or a switch in Camera setup; none is on by default.
6. **Decision** (`src/app/pipeline.py`, `WindowDecider`): the same code as file analysis, so live and file results
   agree (checked on 12 of 12 demo runs).
7. **Incidents** (`incidents.py`): one event is one incident, even if the tracker gives the person a new number. It
   opens, updates, and closes after 30 s of quiet.
8. **Evidence** (`evidence.py`): 5 s before and after, a key picture, the person, a heatmap. **Log** (`store.py`):
   SQLite; old files are deleted by age and total size.
9. **Screens** (`src/web/`): the browser gets the status twice a second over a WebSocket and the video as JPEG frames.

## Why it does not fall over
- Each stage runs in its own thread (`engine.py`). Queues between them are short and drop the oldest item
  (`buffers.py`), so a slow stage skips frames instead of falling further behind.
- A thread that raises is restarted and counted (`worker.py`).
- "Normal" is shown only when a fresh decision exists. Offline, frozen, black, late or disconnected are never green.

## The models and rules, and where they come from
| Module | Paper | What runs |
|---|---|---|
| Violence | 1 | Default (demo-final, and demo-mission with the earlier fall model): VideoMAE-Base fine-tuned on the RWF-2000 training folder, retrained on 25 Dec so that the Critical level is reached more often. demo-new: the version before. demo-safe: paper 1's MobileNetV2-BiLSTM with temporal attention (our reading of the abstract; no code was published) |
| Distress | 2 | Falls, default since 27 Dec: two fine-tuned VideoMAE-Base models, one on the whole picture, one around the people; body points only say who. Earlier model, still a switch (`--fall-model keypoints`): a random forest on body-point features. Rules for lying, covering the face, raising hands. Telegram optional. Face emotion not used; gender not built |
| Suspicious | 3 | Experimental, off by default. A CNN-LSTM over one person's crops, or fixed sentences compared with the picture (CLIP) |
| Zones, time, objects | none | Our own rules on tracked people and on lasting changes in the picture. No learning |

YOLOv8, DeepSORT, MobileNetV2, VideoMAE and CLIP weights are other people's pretrained work. The wiring, window
logic, alert rules, fall classifier, per-person training, live engine, screens and evaluation are ours.

## Words you may be asked about
- **Threshold**: the score from which an alert is raised. Lower catches more and raises more false alarms.
- **Recall**: of the real events, the share caught. **False-alarm rate**: of the normal clips, the share flagged.
- **Heuristic attribution**: the person named in a violence alert is a guess from movement, not a detection.
- **Watch**: the level of the experimental suspicious module. It never sounds an alarm, because it does not carry over to
  a new shop: five approaches were tried and none did.
- **Locked set**: footage kept aside, not watched or scored until every model and threshold was fixed and the rules were
  committed (`docs/build/PREREG_FINAL.md`). Scored once.
- **Demo mode** (`scripts/demo_mode.sh`): twelve saved scenes played as a camera. It shows functions, not accuracy.

## Review of a recording
`src/web/jobs.py` runs the file pipeline in a separate process, then `src/experts/scene_ucf.py` scores the whole
video in 32 parts (normal against anomalous). The highest parts are "segments to review", not proven event times.
It is refused while a camera is being watched.
