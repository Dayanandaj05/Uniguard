"""Violence temporal classification head for UniGuard (Tier 2).

Implements a BiLSTM sequence classifier over frozen per-frame spatial features
(e.g., MobileNetV2 1280-d embeddings) with three selectable temporal pooling
mechanisms for ablation experiment E1:
  - ``mean``: Uniform mean pooling over BiLSTM hidden states.
  - ``attn``: Standard additive temporal attention:
        logit_t = v^T tanh(W h_t)
  - ``cata``: Context-Aware Temporal Attention (CATA-style):
        logit_t = v^T tanh(W h_t + U e_t)
    where e_t = ReLU(Linear(1 -> 32)(m_t)) is a learned embedding of the
    inter-frame motion energy m_t.

Note on provenance:
P1 (Gayathri & Chitra) only published an abstract describing CATA as adding
inter-frame motion intensity as context to temporal attention over BiLSTM
hidden states. Exact equations and code were not published; the ``cata``
variant here is therefore our own implementation of that abstract's idea, and
uses a frozen backbone rather than fine-tuning MobileNetV2.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

PoolVariant = Literal["mean", "attn", "cata"]
VALID_VARIANTS: tuple[str, ...] = ("mean", "attn", "cata")


class ViolenceHead(nn.Module):
    """BiLSTM + configurable temporal pooling head for binary violence detection.

    Args:
        variant: Temporal pooling variant in ``{"mean", "attn", "cata"}``.
        feat_dim: Per-frame input feature dimension (default 1280 for MobileNetV2).
        hidden_dim: Hidden units per BiLSTM direction (default 128 -> 256 total).
        attn_dim: Projection dimension inside additive attention (default 128).
        motion_embed_dim: Embedding dimension for scalar motion energy (default 32).
        dropout: Dropout probability on input features and pooled vector (default 0.4).
    """

    def __init__(
        self,
        variant: PoolVariant = "cata",
        feat_dim: int = 1280,
        hidden_dim: int = 128,
        attn_dim: int = 128,
        motion_embed_dim: int = 32,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        if variant not in VALID_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. Expected one of {VALID_VARIANTS}."
            )

        self.variant: str = variant
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.lstm_out_dim = hidden_dim * 2

        self.feat_dropout = nn.Dropout(p=dropout)
        self.bilstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # Additive attention layers are only created for variants that use them.
        if variant in ("attn", "cata"):
            self.W_h = nn.Linear(self.lstm_out_dim, attn_dim)
            self.v = nn.Linear(attn_dim, 1, bias=False)
        else:
            self.W_h = None
            self.v = None

        # Motion-energy context branch used exclusively by the CATA-style variant.
        if variant == "cata":
            self.motion_embed = nn.Sequential(
                nn.Linear(1, motion_embed_dim),
                nn.ReLU(),
            )
            # Bias=False on U_e avoids redundant bias since W_h already has bias.
            self.U_e = nn.Linear(motion_embed_dim, attn_dim, bias=False)
        else:
            self.motion_embed = None
            self.U_e = None

        self.head_dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self.lstm_out_dim, 1)

    def param_count(self, trainable_only: bool = True) -> int:
        """Return total number of parameters (trainable only by default)."""
        params = (
            (p for p in self.parameters() if p.requires_grad)
            if trainable_only
            else self.parameters()
        )
        return sum(p.numel() for p in params)

    def forward(
        self,
        feats: torch.Tensor,
        motion: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass returning `(logits, attention_weights)`.

        Args:
            feats: Per-frame features of shape ``[B, T, 1280]``.
            motion: Normalized inter-frame motion energy of shape ``[B, T]``.
                Required when ``variant == "cata"``; ignored otherwise.

        Returns:
            logits: Raw classification logits of shape ``[B]``.
            attn_weights: Normalized attention weights of shape ``[B, T]`` for
                ``"attn"`` and ``"cata"``, or ``None`` for ``"mean"``.
        """
        if feats.ndim != 3 or feats.shape[-1] != self.feat_dim:
            raise ValueError(
                f"Expected feats of shape [B, T, {self.feat_dim}], got {tuple(feats.shape)}."
            )

        x = self.feat_dropout(feats)
        h, _ = self.bilstm(x)  # [B, T, 2 * hidden_dim]

        if self.variant == "mean":
            pooled = h.mean(dim=1)
            attn_weights: torch.Tensor | None = None
        else:
            assert self.W_h is not None and self.v is not None
            proj = self.W_h(h)  # [B, T, attn_dim]

            if self.variant == "cata":
                if motion is None:
                    raise ValueError("Motion tensor [B, T] is required for variant='cata'.")
                if motion.shape != feats.shape[:2]:
                    raise ValueError(
                        f"Expected motion of shape {tuple(feats.shape[:2])}, "
                        f"got {tuple(motion.shape)}."
                    )
                assert self.motion_embed is not None and self.U_e is not None
                e_t = self.motion_embed(motion.unsqueeze(-1))  # [B, T, 32]
                proj = proj + self.U_e(e_t)

            attn_logits = self.v(torch.tanh(proj)).squeeze(-1)  # [B, T]
            attn_weights = torch.softmax(attn_logits, dim=1)  # [B, T]
            pooled = torch.sum(h * attn_weights.unsqueeze(-1), dim=1)  # [B, 256]

        # Squeeze only the final singleton dim so B=1 stays shape [1], not scalar [].
        logits = self.classifier(self.head_dropout(pooled)).squeeze(-1)
        return logits, attn_weights

