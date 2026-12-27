| Function | Set | Clips | Version | Caught [95%] | False alarms [95%] |
|---|---|---|---|---|---|
| Violence, potential | Surveillance Camera Fight (CCTV) | 300 | before | 88.0% [83, 93] | 2.0% [0, 4] |
| Violence, potential | Surveillance Camera Fight (CCTV) | 300 | final | 86.0% [80, 91] | 2.0% [0, 4] |
| Violence, critical | Surveillance Camera Fight (CCTV) | 300 | before | 36.0% [29, 44] | 0.0% [0, 0] |
| Violence, critical | Surveillance Camera Fight (CCTV) | 300 | final | 60.0% [52, 68] | 0.0% [0, 0] |
| Falls | OOPS-Fall (home accidents, hand-held) | 818 | **video model (default since 27 Dec)** | 84.3% [82, 87] | 27.3% [17, 38] |
| Falls | OOPS-Fall (home accidents, hand-held) | 818 | earlier model (switch) | 64.2% [61, 68] | 24.7% [16, 34] |
| Falls | HARE (staged, 4 CCTV cameras) | 5739 | **video model (default since 27 Dec)** | 51.3% [48, 54] | 4.7% [4, 5] |
| Falls | HARE (staged, 4 CCTV cameras) | 5739 | earlier model (switch) | 57.9% [55, 61] | 21.4% [20, 23] |
| Zone entry | CAVIAR shopping centre (0.81 h) | 432 events | final (new) | 87.3% [84, 90] | 69 an hour |
| Loitering | CAVIAR shopping centre (0.81 h) | 74 events | final (new) | 81.1% [71, 88] | 40 an hour |
| Object left | CAVIAR bags (3.9 min) | 4 events | final (new) | 2 of 4 | 4 other alerts, both kinds |
| Object removed | CAVIAR bags (3.9 min) | 1 events | final (new) | 1 of 1 | 4 other alerts, both kinds |
| Suspicious | MNNIT staged theft, unseen shop (25 Dec) | 182 | before | 0.0% [0, 0] | 0.0% [0, 0] |
| Theft by body pose | PoseLift, real store (47 videos) | 4846 frames | tried, not used | 15.8% of theft frames | 5% by design; AUC 0.61 |

False alarms on normal footage, whole live app (MEVA; the same footage for both, so its second use for the video model):

**Video fall model (default since 27 Dec)**

10.81 hours, 132 files, 3 cameras.

| Alert | Count and rate [95%] |
|---|---|
| All | 2 alerts, 0.19 an hour [0.02, 0.67] |
| Critical level | 0 alerts, 0.0 an hour [0.0, 0.34] |
| Distress: fall | 0 alerts, 0.0 an hour [0.0, 0.34] |
| Distress: hands covering face | 1 alerts, 0.09 an hour [0.0, 0.52] |
| Violence: violence | 1 alerts, 0.09 an hour [0.0, 0.52] |

**Earlier fall model (switch)**

10.81 hours, 132 files, 3 cameras.

| Alert | Count and rate [95%] |
|---|---|
| All | 21 alerts, 1.94 an hour [1.2, 2.97] |
| Critical level | 20 alerts, 1.85 an hour [1.13, 2.86] |
| Distress: fall | 20 alerts, 1.85 an hour [1.13, 2.86] |
| Violence: violence | 1 alerts, 0.09 an hour [0.0, 0.52] |
