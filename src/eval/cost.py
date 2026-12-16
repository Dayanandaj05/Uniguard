"""Model parameter count and inference latency/FPS measurement (Experiment E8)."""

from __future__ import annotations

import time

import torch
import torch.nn as nn


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Return parameter count of a PyTorch module."""
    params = (
        (p for p in model.parameters() if p.requires_grad)
        if trainable_only
        else model.parameters()
    )
    return sum(p.numel() for p in params)


def _sync_device(device: str) -> None:
    """Synchronize accelerator execution before reading wall-clock timers."""
    if device == "mps":
        torch.mps.synchronize()


def measure_inference_cost(
    model: nn.Module,
    feats: torch.Tensor,
    motion: torch.Tensor | None = None,
    *,
    device: str | None = None,
    warmup_runs: int = 3,
    measure_runs: int = 10,
    batch_size: int = 16,
) -> dict[str, float | int | str]:
    """Benchmark ms per clip and FPS on the target device after warm-up runs.

    Args:
        model: PyTorch model accepting `(feats, motion)` or `(feats,)`.
        feats: Input tensor of shape `[N, T, D]`.
        motion: Optional motion energy tensor of shape `[N, T]`.
        device: Target device (`"mps"` or `"cpu"`). Defaults to MPS if available.
        warmup_runs: Untimed passes to warm up MPS/CPU kernels.
        measure_runs: Number of full passes over `feats` to average timings.
        batch_size: Batch size used while stepping through `feats`.
    """
    if feats.ndim != 3:
        raise ValueError(f"Expected feats [N, T, D], got {tuple(feats.shape)}.")
    if measure_runs < 1:
        raise ValueError("measure_runs must be >= 1.")

    resolved_device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(resolved_device)
    model.eval()

    n_clips = int(feats.shape[0])
    frames_per_clip = int(feats.shape[1])
    feats_dev = feats.to(resolved_device)
    motion_dev = motion.to(resolved_device) if motion is not None else None

    def _run_once() -> None:
        with torch.no_grad():
            for start in range(0, n_clips, batch_size):
                end = start + batch_size
                fb = feats_dev[start:end]
                if motion_dev is not None:
                    mb = motion_dev[start:end]
                    model(fb, mb)
                else:
                    model(fb)

    for _ in range(warmup_runs):
        _run_once()
    _sync_device(resolved_device)

    t0 = time.perf_counter()
    for _ in range(measure_runs):
        _run_once()
    _sync_device(resolved_device)
    elapsed_s = time.perf_counter() - t0

    total_clips = n_clips * measure_runs
    total_frames = total_clips * frames_per_clip
    ms_per_clip = (elapsed_s * 1000.0) / total_clips
    fps = total_frames / max(elapsed_s, 1e-12)
    clips_per_sec = total_clips / max(elapsed_s, 1e-12)

    return {
        "device": resolved_device,
        "param_count": count_parameters(model),
        "num_clips": n_clips,
        "frames_per_clip": frames_per_clip,
        "ms_per_clip": float(ms_per_clip),
        "clips_per_sec": float(clips_per_sec),
        "fps": float(fps),
    }

