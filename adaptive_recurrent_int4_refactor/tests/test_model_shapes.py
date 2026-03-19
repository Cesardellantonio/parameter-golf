import torch

from adaptive_recurrent_int4.config import ExperimentConfig
from adaptive_recurrent_int4.model import RecurrentGPT


def test_model_forward_shapes():
    cfg = ExperimentConfig.from_env()
    cfg.model.vocab_size = 32
    cfg.model.model_dim = 64
    cfg.model.num_heads = 4
    cfg.model.num_kv_heads = 1
    cfg.model.unique_blocks = 2
    cfg.model.repeat_factor = 2
    cfg.training.train_seq_len = 16
    model = RecurrentGPT(cfg)
    x = torch.randint(0, cfg.model.vocab_size, (2, cfg.training.train_seq_len))
    y = torch.randint(0, cfg.model.vocab_size, (2, cfg.training.train_seq_len))
    loss, hidden = model(x, y, use_fake_quant=False)
    assert loss.ndim == 0
    assert hidden.shape == (2, cfg.training.train_seq_len, cfg.model.model_dim)
