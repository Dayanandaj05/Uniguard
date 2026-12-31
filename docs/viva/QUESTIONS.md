# 35 likely questions, with honest answers

Figures marked (kept aside) come from footage not used until every model and threshold was fixed
(`docs/build/FINAL_RESULTS.md`).

1. **What is the contribution?** Integration: three papers' ideas in one explainable live pipeline on a laptop, with
   evidence per alert, simple rules for zones and objects, and errors measured on new footage. No new algorithm is claimed.
2. **How good is violence detection?** On 300 CCTV clips from another source: 86% of fights score above the "possible
   violence" threshold, with 2% false alarms; 60% score above the highest one, with no false alarms. Each short clip is
   judged alone. The live app waits for two windows in a row (about 2.5 s more), so it can miss a very short fight.
3. **What is that model?** VideoMAE, a video transformer pretrained by others, fine-tuned on RWF-2000 training clips.
   Paper 1's own design scores 75% on the RWF-2000 test; the VideoMAE version before the last retraining scored 96%.
4. **Did paper 1's context-aware attention help?** Not measurably. On the RWF-2000 test it was no better than the same
   network without it (AUC 0.873 against 0.874), although it looked better on validation.
5. **Were those 300 clips unseen?** By this model, yes. The previous model was scored on the same set a day earlier, so
   the set is on its second use, and 38 clips resemble training clips. Without them: 86% and 1.4%.
6. **Why did you retrain?** The highest level was reached for only 36% of fights. It is now 60%; the aim was 70%, so missed.
7. **Is it better than published results?** We do not claim that. Different data, different protocols.
8. **Why is paper 1's 97% much higher than your reproduction?** It is reported on RLVS, an easier set; our 75% is on
   RWF-2000. On our own RLVS split we get about 96%.
9. **How good is fall detection?** Weak in new places (kept aside): 51% caught and 5% false alarms on 5,739 CCTV clips;
   84% and 27% on 818 videos of real accidents. The aim was 85% and 10%.
10. **Why does it fail?** On CCTV it stays silent in about half of the falls; the reason was not studied. Of clips of people
    lowering themselves to the floor, it takes 12% for falls. In a development test it caught fewer falls when people
    were three times smaller in the picture (55% instead of 79%).
11. **You changed the fall model at the end. Why, and is that fair?** The earlier one, on body points, caught 58% on CCTV
    with 21% false alarms, and took getting up for a fall in 41% of such clips. I chose the video model on 27 December,
    **after** seeing the test results, against my own rule written before the test. So those results describe the model
    honestly (it was frozen before them), but they do not prove the choice was right: that needs new footage. The price is
    7 points fewer falls caught on CCTV. The earlier model is one switch away: `--fall-model keypoints`.
12. **You once had 96% for falls.** That was tested on other people in the same rooms. In new places it does not hold.
13. **How many false alarms per hour?** See NUMBERS.md: about 11 hours of normal footage went through the whole app.
14. **Is it real time?** For one 720p camera with a few people, yes: a decision usually within a second of each 5 s
    window ending. Crowds are slower.
15. **How long after a fight starts is the alert?** Two windows must agree: up to about 5 s plus the delay.
16. **How does suspicious-activity detection perform?** It does not work in a new shop. The per-person model caught none
    of 182 staged clips from another shop. Five other attempts did not carry over either. It is off by default.
17. **Then what can it do about theft?** Rules that need no training: someone enters a marked zone, stays too long, or is
    there outside hours. In a new place (kept aside): 87% of entries and 81% of long stays were caught.
18. **Are the rules reliable?** They catch well but alert too often in a busy place: 69 false entry alerts and 40 false
    stay alerts an hour in a shopping centre. The causes were not counted. They should suit quiet places better.
19. **Object left behind?** 2 of 4 bags caught and 4 other alerts in 4 minutes. Too few events to say more.
20. **Who is the person named in an alert?** For violence, a guess from movement, labelled "heuristic". It was never scored.
21. **Does it recognise faces, identity or gender?** No, on purpose.
22. **What happens if the camera stops?** The screen says offline, frozen, black or late; it never shows normal. A very
    still scene can be mistaken for a frozen picture for a few seconds.
23. **How do you know you did not tune on the test?** Models, thresholds and rules were committed with their file hashes
    before scoring (`docs/build/PREREG_FINAL.md`, tag `prereg-final`). Two scoring faults were found and are written down.
24. **What are the main limitations?** One camera, one laptop; public, mostly staged data; weak falls; no working theft
    model; busy scenes raise too many rule alerts; never tested on the owner's own camera.
25. **Can it be deployed?** No. It is a prototype that shows alerts to a person, who decides.
26. **What does it see of distress besides falls?** Three rules on body points: calling for help, lying without moving, and
    hands held over the face or head. Each must last a set time, and the alert says which one and for how long.
27. **How good are they?** (kept aside) Calling for help with both arms: 67 of 68 caught (second use of those clips, after a fix; first 66), none of 203 other clips flagged, but on
    a plain background with one person. Lying still: 3 of 8; it misses people filmed from above or end-on. Hands over the
    face: unknown on real people, because no public clips exist; 2 of 10 simulated ones.
28. **Why only 4% of the MCAD waves?** They are greetings of about two seconds. The rule is built to ignore those, so that a
    person waving hello raises no alarm. The price: a very short call for help is missed too.
29. **Did you change anything after seeing the test?** No setting. The first count of false alerts, 2.5 an hour, treated everybody as
    motionless because the saved data had no movement. I wrote down how I would decide, measured the movement, and got 0.5.
30. **Why no panic running or staggering?** For running, people in the only open video are too small to follow, so it is off.
    For staggering no open labelled video was found; NTU RGB+D 120 must be requested.
31. **How does your distress detection differ from paper 2?** Paper 2 combines posture rules with facial emotion and sends Telegram
    alerts. We keep the idea of posture rules, but follow every person over time, ask each sign to last, join it with the fall
    model, and test on people and cameras the rules never saw. Emotion and gender are left out.
32. **Why is facial emotion off?** Our emotion network reached 67% on its own face test set, but told distress from normal
    clips no better than chance (AUC 0.43). Faces in CCTV are too small. A face also does not prove what somebody feels.
33. **Why no gender?** It adds nothing to safety, is often wrong on CCTV, and treats people differently for a guess. Left out on purpose.
34. **How are the signs combined?** By points per person, no learning: a sign that has just lasted its set time gives 1 (quiet Watch),
    one that lasts gives 2 (alert), lying still gives 2 and later 3 (Critical). Points add up. Hidden body points give
    "unknown", never "safe". The reason lists every sign with its seconds.
35. **How were the signs tested, and what are the limits?** Whole people and cameras were set aside first; settings came from
    other people; the plan was committed; then one scoring. Limits: acted clips, an easy waving set, 8 lying videos, no real
    clips of covered faces, 2 hours of normal footage, and never your own camera.
