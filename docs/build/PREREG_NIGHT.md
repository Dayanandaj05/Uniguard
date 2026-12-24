# Locked evaluation sets, night of 24-25 Dec 2026

Declared before anything was scored or even opened. None of them was used by this project before.
They are used for NO training, threshold, model choice or debugging. Each is scored ONCE, after every choice is
frozen and the "frozen system" section below is filled in and committed. Results are reported whatever they are.

| Category | Set | Why | Licence |
|---|---|---|---|
| Falls | OOPS-Fall (OmniFall `of-itw`): 818 videos of genuine accidents | real, unstaged falls | CC BY-NC-SA 4.0 |
| Violence | Surveillance Camera Fight Dataset (Akti et al., 2019): 150 fight + 150 non-fight, 2 s | CCTV, another source | MIT |
| Suspicious | MNNIT Shoplifting Dataset 2022 (Mendeley r3yjf35hzr v1): staged in a shop | another lab and shop | CC BY 4.0 |
| False alarms | MEVA cameras G505, G506, G509, G326, G299, G340 (2018-03-07), up to 4 x 5 min each | never-used cameras | CC BY 4.0 |

Known weaknesses, stated in advance: OOPS is handheld home video, not a fixed camera. The fight set and RWF-2000
both come from YouTube, so duplicates are checked against RWF train (dHash + feature cosine) and reported.
The shop set is staged and clip-labelled. MEVA footage holds scripted everyday activity and is not hand-checked.

## Frozen system and scoring protocol
(to be written and committed before any locked set is scored)
