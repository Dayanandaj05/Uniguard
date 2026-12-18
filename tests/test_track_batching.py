import cv2
import numpy as np

from src.frontend import tracks


class FakeEmbedder:
    max_batch_size = 16

    def __init__(self):
        self.calls = []

    def predict(self, crops):
        self.calls.append(len(crops))
        return [np.full(3, float(i)) for i in range(len(crops))]


class FakeTracker:
    def __init__(self):
        self.embedder = FakeEmbedder()
        self.seen = []

    @staticmethod
    def crop_bb(frame, raw):
        return [frame[:2, :2] for _ in raw], None

    def update_tracks(self, raw, embeds=None, frame=None, others=None):
        self.seen.append((len(raw), len(embeds)))
        return []


def test_embeddings_are_computed_per_chunk_and_matched_to_frames(tmp_path):
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    for _ in range(40):
        w.write(np.zeros((24, 32, 3), np.uint8))
    w.release()
    box = ([1.0, 1.0, 5.0, 5.0], 0.9, np.zeros((17, 3), np.float32))
    degenerate = ([1.0, 1.0, 0.0, 5.0], 0.9, np.zeros((17, 3), np.float32))  # DeepSORT drops zero-width boxes
    tracker = FakeTracker()
    out = tracks.track_video(video, lambda f: [box, degenerate], tracker)
    assert out["num_frames"] == 40 and out["track_ids"] == []
    assert all(r == 2 and e == 1 for r, e in tracker.seen)          # embeds only for the valid detection
    assert len(tracker.seen) == 40
    assert tracker.embedder.calls == [16, 16, 8]                     # three batched calls, not 40
