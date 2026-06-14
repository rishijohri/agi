import torch

from arcjepa.training.masking import make_jepa_masks, make_tube_mask
from arcjepa.config import MaskingConfig


def test_jepa_masks_disjoint_and_nonempty():
    cfg = MaskingConfig()
    ctx, tgt = make_jepa_masks(8, 8, cfg, batch_size=4, device=torch.device("cpu"))
    assert ctx.shape[0] == 4 and tgt.shape[0] == 4
    assert ctx.numel() > 0 and tgt.numel() > 0
    ctx_set = set(ctx[0].tolist()); tgt_set = set(tgt[0].tolist())
    assert ctx_set.isdisjoint(tgt_set)                 # overlap removed (I-JEPA)
    assert max(tgt_set) < 64 and max(ctx_set) < 64     # valid patch indices


def test_tube_mask_partitions():
    ctx, tgt = make_tube_mask(64, ratio=0.9, batch_size=2, device=torch.device("cpu"))
    assert ctx.shape[1] + tgt.shape[1] == 64           # context + target = all patches
    assert set(ctx[0].tolist()).isdisjoint(set(tgt[0].tolist()))
