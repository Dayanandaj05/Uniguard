"""Does the emotion cue separate falls from normal activity? Distress TUNING clips only.

Per clip: highest negative-emotion probability over sampled frames of all tracks, if any face is usable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experts.emotion import EmotionCue, face_box


def main() -> None:
    cue = EmotionCue()
    labels, scores, usable_frames, frames_tried = [], [], 0, 0
    clips = sorted(Path("cache/distress_keypoints/fall_tuning").glob("*.json"))
    for f in clips:
        d = json.loads(f.read_text())
        cap = cv2.VideoCapture(str(Path("cache/distress/clips") / d["path"]))
        tracks = [np.asarray(t) for t in d["tracks"]]
        probs, i = [], 0
        while True:
            ok, frame = cap.read()
            if not ok or i >= d["num_frames"]:
                break
            if i % 10 == 0:
                for t in tracks:
                    if t[i, 5:, 2].max() < 0.3 and t[i, :5, 2].max() < 0.3:
                        continue
                    frames_tried += 1
                    if face_box(t[i]) is not None:
                        usable_frames += 1
                        probs.append(cue.negative_probability(frame, t[i]))
            i += 1
        cap.release()
        probs = [p for p in probs if p is not None]
        if probs:
            labels.append(d["label"])
            scores.append(max(probs))
    result = {"data_source": "distress tuning clips (UR Fall, GMDCSA24 subjects 2 and 3)", "clips": len(clips),
              "clips_with_a_usable_face": len(labels),
              "fraction_of_person_frames_with_usable_face": usable_frames / max(1, frames_tried),
              "auc_fall_vs_normal": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None}
    Path("outputs/results/emotion_cue.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
