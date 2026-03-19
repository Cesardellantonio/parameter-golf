import torch
import torch.nn.functional as F

from adaptive_recurrent_int4.cache import ContinuousCache


def test_empty_cache_matches_log_softmax_for_flattened_logits():
    logits = torch.randn(2, 3, 11)
    hidden = torch.randn(2, 3, 7)
    cache = ContinuousCache(window=8, theta=25.0, lam=0.12, vocab_size=11, device=torch.device("cpu"))
    got = cache.mix(logits, hidden)
    want = F.log_softmax(logits.reshape(-1, logits.size(-1)), dim=-1)
    assert torch.allclose(got, want, atol=1e-6)
