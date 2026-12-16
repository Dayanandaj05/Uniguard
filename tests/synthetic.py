"""Synthetic feature and motion-energy generator for UniGuard unit tests.

Generates grouped synthetic clip features `[N, T, D]` and motion energy
`[N, T]` where positive clips (label=1) exhibit elevated motion energy and a
discriminative spatial signature in 3 randomly chosen frames per clip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticDataset:
    """Container for synthetic violence features split by group ID."""

    X_train: np.ndarray
    m_train: np.ndarray
    y_train: np.ndarray
    groups_train: np.ndarray
    paths_train: list[str]
    X_val: np.ndarray
    m_val: np.ndarray
    y_val: np.ndarray
    groups_val: np.ndarray
    paths_val: list[str]


def make_synthetic_violence_data(
    num_groups: int = 24,
    clips_per_group: int = 4,
    num_frames: int = 16,
    feat_dim: int = 1280,
    val_group_fraction: float = 0.25,
    seed: int = 42,
) -> SyntheticDataset:
    """Create a synthetic grouped dataset with train/val split by source group.

    Class 1 clips have higher motion energy and a planted signal across 3 random
    frames per clip. Splitting by `group_id` mirrors the real RWF-2000 protocol
    (split by source video, never by clip).
    """
    rng = np.random.default_rng(seed)

    # Alternate labels across groups so both splits stay balanced.
    group_labels = np.array([g % 2 for g in range(num_groups)], dtype=np.int64)
    n_total = num_groups * clips_per_group

    feats = rng.normal(loc=0.0, scale=0.3, size=(n_total, num_frames, feat_dim)).astype(
        np.float32
    )
    motion = rng.uniform(low=0.05, high=0.25, size=(n_total, num_frames)).astype(
        np.float32
    )
    labels = np.empty(n_total, dtype=np.int64)
    groups = np.empty(n_total, dtype=np.int64)
    paths: list[str] = []

    idx = 0
    for g in range(num_groups):
        lbl = int(group_labels[g])
        for c in range(clips_per_group):
            labels[idx] = lbl
            groups[idx] = g
            cls_name = "Fight" if lbl == 1 else "NonFight"
            paths.append(f"train/{cls_name}/syn_vid_{g:03d}_clip_{c:02d}.avi")

            if lbl == 1:
                burst_frames = rng.choice(num_frames, size=3, replace=False)
                # Plant discriminative embedding pattern + elevated motion on those 3 frames.
                feats[idx, burst_frames, :64] += 2.5
                motion[idx, burst_frames] = rng.uniform(
                    low=0.70, high=0.98, size=3
                ).astype(np.float32)

            idx += 1

    # Stratified group split: take last `val_group_fraction` of each class's groups for val.
    pos_groups = np.where(group_labels == 1)[0]
    neg_groups = np.where(group_labels == 0)[0]
    n_val_pos = max(1, int(round(len(pos_groups) * val_group_fraction)))
    n_val_neg = max(1, int(round(len(neg_groups) * val_group_fraction)))
    val_group_set = set(pos_groups[-n_val_pos:].tolist() + neg_groups[-n_val_neg:].tolist())

    val_mask = np.array([g in val_group_set for g in groups], dtype=bool)
    train_mask = ~val_mask

    return SyntheticDataset(
        X_train=feats[train_mask],
        m_train=motion[train_mask],
        y_train=labels[train_mask],
        groups_train=groups[train_mask],
        paths_train=[p for p, keep in zip(paths, train_mask) if keep],
        X_val=feats[val_mask],
        m_val=motion[val_mask],
        y_val=labels[val_mask],
        groups_val=groups[val_mask],
        paths_val=[p for p, keep in zip(paths, val_mask) if keep],
    )

