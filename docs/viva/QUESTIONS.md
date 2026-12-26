# 25 likely questions, with honest answers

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
9. **How good is fall detection?** Weak in new places (kept aside): 58% caught and 21% false alarms on 5,739 CCTV clips;
   64% and 25% on 818 videos of real accidents. The aim was 85% and 10%.
10. **Why does it fail?** It judges body points over time. Getting up looks like falling (41% of those clips are
    flagged). At night it catches 42% instead of 60%; the reason was not studied.
11. **You have a second fall model. Why is it off?** On the CCTV clips it raises 5% false alarms instead of 21%, but
    catches 51% instead of 58%. On the accident videos it catches more. The rule written before the test said the default
    would not change on these results; switching is a decision for the owner.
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
