# Demo day, 29 December

## Start
Plug in the charger. Close games (Roblox makes alerts 3 times slower), video apps
and other heavy programs. Wi-Fi is not needed. Start it 5 to 10 minutes before, not hours: the Mac gets warm.

    cd ~/unigaurd && scripts/demo_day.sh

Wait for **READY** (about 10 s). The browser opens on Normal. Press **F** for full screen.
Wait 25 s more: the terminal must say "Good" about the speed.

**If it fails**
1. Read the PROBLEM line and run the same command again. It closes the old one itself.
2. Page looks stuck: refresh it. Alerts come late: close other programs, start again.
3. The older demo: `git checkout refs/tags/demo-day`, then the same command.
4. Still nothing: play `demo/backup/uniguard_demo.mp4` (the older screen) and say "this is a recording of a real run".

## The screen
Five test buttons on the right. Press one (or its number) and it plays **until you press another**. The button lights up when that
thing is detected, with the seconds it took. Every start needs 5 s of video before the first decision, so talk during "Analysing".

| Press | What happens | Say |
|---|---|---|
| 1 Normal | Green "Nothing detected" | "Normal activity. It stays quiet." |
| 2 Violence | Red at about 9 s | "It judges five seconds at a time, and two in a row must agree." |
| 3 Fall | Red at about 9 s | "This model looks at the whole picture and at the people." |
| 4 Calling for help | Yellow at about 6 s | "A simple rule on body points: arms raised again and again." |
| 5 Zone entry | Yellow at about 9 s | "I marked the shop door. This needs no training." |

**Upload** (key U, or drop a file anywhere on the page): take a video from `demo_videos/`. It plays at once and every detector watches
it. The videos you added stay in a list, so you can go back to them. The zone videos already have their door marked.
**Draw zone:** press it, drag a box on the picture, and the video starts again with that zone. Press "Clear zone" to remove it.
**R** plays again. **F** full screen. **Details** opens the clip, person and reason. **Heatmap** shows after a violence alert.

Your own video works too, but nobody has tested it: a result may be wrong. Try it before you show it.

## Opening (20 seconds)
"Good morning. This is UniGuard. It watches one camera and warns a person when it sees a fight, a fall, somebody calling
for help, or somebody entering a marked area. It shows why it gave each alert. Today I play saved public videos as if
they were a live camera. I chose them to show the functions, so they do not prove accuracy."

## Closing (20 seconds)
"UniGuard joins ideas from three papers in one system on one laptop. Violence works well on new videos. Falls are still
weak: on CCTV it misses about half of them. Theft does not work yet, so it is off. The system helps a guard; it does not
replace one. Thank you. I am happy to take questions."

## What improved since the first demo (23 December)
Old = paper 1's violence model and the body-point fall model.

| What | Tested on | Old | Now |
|---|---|---|---|
| Violence: accuracy | 300 new CCTV clips | 72% | **92%** |
| Violence: fights caught | 150 of those | 87% | 86% |
| Violence: false alarms | the other 150 | 43% | **2%** |
| Falls caught | HARE, 5,739 CCTV clips | 58% | 51% (worse) |
| Falls: false alarms | same | 21% | **5%** |
| False fall alerts | MEVA, 10.8 hours, normal | 20 | **0** |
| Calling for help, both arms | KTH, 271 clips | not tested | 66 of 68, 0 of 203 false |
| Zone entry | CAVIAR, 432 entries | did not exist | 87% caught, 69 false an hour |

## On, off, simulated, not working
- **On:** violence, falls, calling for help, person down (weak), zones you draw, alert clips and reasons.
- **Known bug:** calling for help can be missed if the hands are at middle height when the person is first seen. Not fixed
  before the demo, because that would change a tested rule.
- **On, tested only on simulated video:** hands over the face. Not in this demo.
- **Off:** theft and suspicious activity (does not work in a new shop), sudden running, objects left or removed.
- **Not used:** facial emotion (no better than chance), gender (left out on purpose).
- **Telegram:** practice mode. No message is sent. **Own camera:** never tested, so do not try it today.
- No scene in this demo is simulated. The fall and calling-for-help videos are acted.

## Numbers I may say
- "On 300 CCTV clips from another source, violence is right on **92%**: it catches **86%** of fights, with **2%** false alarms."
  If asked: 276 of 300 right, 129 of 150 fights, 3 of 150 false. Second use of the set, first by this model.
- "On 5,739 CCTV clips it catches **51%** of falls with **5%** false alarms. My target was 85%, so falls are not solved."
- "In **10.8 hours** of normal video there was **no false fall alert**. The whole app gave at least 2 false alerts."
- "Calling for help with both arms: **66 of 68**, on a plain background, one person at a time."
- "An alert comes about **one second** after the five seconds of video it judges."

## Numbers to avoid
- 96% or 95.8% for violence: from the training dataset's own test or validation, not new places.
- 80%, 90% or 96% for falls: development clips.
- 97% for calling for help without "plain background". Any figure for covered faces.
- "Zero false alarms" without "in 10.8 hours". "Real time" for a crowd. "Better than the papers".

## Short answers
**Why was violence 74%, and now?** That was my copy of paper 1's model on 400 RWF-2000 test clips: 74.5% right, but only
56% of fights caught. I changed to a video model (VideoMAE). On 300 new clips the old one gets 72%, the new one 92%.

**The paper says 97%.** On a different, easier dataset (RLVS). My copy of its model gets 96% there on my own split. So 97%
and 92% cannot be compared: different videos, different test.

**What is your own contribution?** Joining the three ideas in one live system, a reason and clip for every alert, the
distress and zone rules, and honest tests on new videos. I do not claim a new algorithm.

**Does CATA still matter?** It is paper 1's idea and my baseline. In my test its attention did not help (AUC 0.873 with,
0.874 without). It is not used for alerts now,
but I keep it to compare against.

**How is it different from the three papers?** Each paper does one task on its own data. This runs together, live, on one
laptop, and is tested on footage from other places. I replaced paper 1's model, left out paper 2's emotion part, and
switched off paper 3's theft part.

**Why do falls miss cases?** I know when, not fully why. It misses about half on CCTV. In a development test it caught
fewer when people looked smaller. There is little real fall video; most training falls are acted.

**Distress beyond falls?** Rules on body points: arms raised and lowered, lying still for 10 s, hands at the face. Each
must last some seconds. Lying still is weak: 3 of 8, and it missed all 4 people filmed from above or end-on.

**Why no gender or emotion?** Emotion was no better than chance on CCTV-size faces. Gender adds nothing to safety and can be
wrong or unfair.

**False alarms on normal video?** 10.8 hours, three cameras: no fall alerts, at least 2 others. The distress signs: 1 in
2 hours. Zones in a busy shopping centre: 69 an hour, so use them in quiet places.

**What is next?** Test on our own camera, film falls from a high corner, get larger distress datasets, and let a real
guard try it.
