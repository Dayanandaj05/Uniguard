"""The runtime head must stay layer-for-layer identical to the training head."""
import torch

from scripts.train_violence_kaggle import Head
from src.models.clip_cata import FeatureHead


def test_runtime_head_loads_training_weights_and_agrees():
    train_head = Head("cata", d_in=16).eval()
    runtime = FeatureHead("cata", d_in=16).eval()
    runtime.load_state_dict(train_head.state_dict())  # same keys and shapes, or this raises
    x, m = torch.randn(2, 16, 16), torch.randn(2, 16)
    a, attn_a = train_head(x, m)
    b, attn_b = runtime(x, m)
    assert torch.allclose(a, b) and torch.allclose(attn_a, attn_b)
