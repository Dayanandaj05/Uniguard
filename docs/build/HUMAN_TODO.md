# Things only Daya can do

## Decided 31 Dec: the wave start fix is ON
Daya chose to switch it on although the pre-set rule failed (below). Kept-aside clips, second use: 66 -> 67 of 68 caught.

- Waving alerted from 260 of 320 starting moments; with the fix, 294. It also alerted on 3 of 161 staged-fall clips instead
  of 2 (a person who has fallen, so arguably not a wrong alert). The rule written beforehand said no more alerts in any set,
  so it is NOT switched on. `scripts/lifts_fix.py`, `outputs/cycles/lifts_fix.json`. Say so if you want it anyway.

## After the staff demo
- Decide whether to fix the calling-for-help start bug (`docs/build/DEMO_REHEARSAL.md`); the sign figures must then be measured again.

## Now (27 Dec, final version; the older list below is kept for its instructions)
1. ~~Decide on the fall model.~~ Decided by Daya on 27 December, after seeing the test results: the video model is the
   default. The earlier one stays as a switch: `scripts/live.sh --fall-model keypoints --source ...`.
2. **Try your own camera** (older items 2, 3 and 8). No footage from your camera was ever tested. Use branch `mission`,
   not `live-v2`. Use good light and a clean picture: a dark, noisy one halved fall detection.
3. **Film your own falls and normal movement** (older item 4). This is the most useful thing left: falls are the weakest
   part that people will rely on.
4. **One real Telegram message** (older item 9).
5. **Back up** weights and demo clips, which are not in git: `python scripts/pack_private.py`.
6. **Confirm the old Kaggle token was revoked** (it was once pasted into a chat).
7. **Check the licences** marked "not recorded" in `DATA_SOURCES.csv` (UCF-Crime, Surveillance Camera Fight) before you
   publish clips or weights.
8. Nothing to do for item 7 of the older list: the 6-hour test ran in the night of 26 Dec and passed (FINAL_RESULTS.md).
9. **Ask for NTU RGB+D 120** (staggering, headache, chest pain): https://rose1.ntu.edu.sg/dataset/actionRecognition/ , with your
   supervisor's college address. **VFP290K** (people lying on the ground, 190 GB) is given on request too; how is written
   on https://sites.google.com/view/dash-vfp300k/download . The distress sprint does not wait for either.

## Older list
Data access requests (Sprint 1; neither blocks the build): MSAD (theft and anomaly videos, gated on
https://huggingface.co/datasets/Liyun1009/MSAD with a college email) and CCTV-Fights
(https://rose1.ntu.edu.sg/dataset/cctvFights/, release agreement). Both would give locked sets now missing.

New on 25 Dec (details in MORNING.md): (a) decide whether to switch on the new fall model; (b) back up
`weights/night/fall_tcn.joblib`; (c) filming your own falls (item 4) is now the most useful thing left, because the
sets on this Mac have all been looked at.

1. Before the overnight test (stage 7) or any long run: plug the charger in. The Mac was on battery on 23 Dec 23:34.

2. Webcam check (stage 1; the build never opens your camera). In Terminal:
       cd ~/unigaurd && git checkout live-v2 && scripts/live.sh --source webcam:0
   The first time, macOS asks to let Terminal use the camera: click OK. If it was refused earlier, turn it on in
   System Settings > Privacy & Security > Camera > Terminal, then quit Terminal and reopen it.
   Then open http://127.0.0.1:8700 in a browser.
   Expect "Starting", then "Nothing detected" within about 15 s. Cover the lens: "Picture is black". Stop with Ctrl+C.
   If `webcam:0` opens your iPhone (Continuity Camera), try `webcam:1`.

3. Phone as an IP camera (stage 1; RTSP was only tested against a refused address).
   Install an app that serves RTSP on the phone, join the same Wi-Fi, then run
       scripts/live.sh --source "rtsp://USER:PASSWORD@PHONE_IP:PORT/PATH"
   with the address the app shows. Expect "LIVE". Turn the phone's Wi-Fi off: "OFFLINE"; on again: "LIVE" within 30 s.

4. Filming for better fall detection (stage 6). About one hour of your time; the build does not wait for it.
   - Camera: fixed, high (about 2.5 m), looking down at an angle so whole bodies stay in the picture. Do not move it
     during a recording. 720p or better.
   - Consent: everyone in the picture agrees to be filmed for this project. No minors.
   - Places: two or more different rooms or corners.
   - Normal movement, 20 to 30 minutes in total: walk, stand, sit down and get up, bend to pick things up, kneel,
     tie a shoe, lie down slowly on purpose (mat or sofa), with one and with several people.
   - About 20 staged falls onto a thick mattress: forwards, backwards, sideways, from standing and from a chair,
     by more than one person if possible. Stay on the floor for 3 seconds. Stop if anyone is uncomfortable.
   - Put the files in cache/own_falls/ named PLACE_PERSON_normal_01.mp4 or PLACE_PERSON_fall_01.mp4
     (for example room1_p2_fall_03.mp4). They stay on this Mac and are never committed.

5. Finish the scene-model parity check (stage 5). The brief asks for 5 videos; only 2 UCF-Crime training videos are on
   this Mac (both passed, docs/build/scene_parity.json) and the build does not download data. Put 3 more TRAINING
   videos (original names, e.g. one normal, one assault, one robbery; none from the test list) in
   cache/demo_candidates/ and run:
       source .venv/bin/activate && python scripts/scene_parity.py cache/demo_candidates/*_x264.mp4 --out docs/build/scene_parity.json
   The script refuses any video that is not in the training split.

6. (Earlier fall model only; for the default quote NUMBERS.md.) Before quoting fall figures: use the windowed ones, 66% of falls caught with 28% false alarms
   on CAUCAFall normal clips. The older 60% / 6% judges whole clips and is not how the system runs. The Streamlit
   dashboard still shows only the whole-clip figure (it reads configs/demo_results*.json, which the build does not
   overwrite); say if you want it changed.

7. Run the 6-hour stability test (stage 7). It could not be done: the Mac was on battery (49% at 04:33).
   Plug in the charger, close other heavy apps, then in Terminal:
       cd ~/unigaurd && git checkout live-v2 && scripts/soak.sh --hours 6
   Leave it overnight and use the Mac for nothing else. It writes docs/build/soak_6h.json. Good result: "ended_cleanly"
   true, every fault "recovered" true, all events caught, memory "slope_per_hour" near 0, "power" only "AC".
   If it is cut off: python scripts/soak.py --report cache/soak/<folder>

8. Real webcam, two minutes: `scripts/webcam_check.sh` (it says what to do; the build never opened your camera).

9. Telegram, one real message: put TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env, then `scripts/telegram_test.sh`.
   To let the live system send: set `telegram.send: true` in configs/live.yaml and start it from a shell that has the
   two variables (`set -a; . ./.env; set +a; scripts/live.sh --source webcam:0`).
