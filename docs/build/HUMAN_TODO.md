# Things only Daya can do

1. Before the overnight test (stage 7) or any long run: plug the charger in. The Mac was on battery on 23 Dec 23:34.

2. Webcam check (stage 1; the build never opens your camera). In Terminal:
       cd ~/unigaurd && git checkout live-v2 && scripts/live.sh --source webcam:0
   The first time, macOS asks to let Terminal use the camera: click OK. If it was refused earlier, turn it on in
   System Settings > Privacy & Security > Camera > Terminal, then quit Terminal and reopen it.
   Expect "STARTING", then "LIVE Normal" within about 10 s. Cover the lens: "BLACK". Stop with Ctrl+C.
   If `webcam:0` opens your iPhone (Continuity Camera), try `webcam:1`.

3. Phone as an IP camera (stage 1; RTSP was only tested against a refused address).
   Install an app that serves RTSP on the phone, join the same Wi-Fi, then run
       scripts/live.sh --source "rtsp://USER:PASSWORD@PHONE_IP:PORT/PATH"
   with the address the app shows. Expect "LIVE". Turn the phone's Wi-Fi off: "OFFLINE"; on again: "LIVE" within 30 s.
