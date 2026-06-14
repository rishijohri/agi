import torch

from arcjepa.models.world_model import WorldModel


def test_encoder_and_jepa_predict(tiny_cfg):
    model = WorldModel(tiny_cfg)
    B, H, W = 4, tiny_cfg.grid.height, tiny_cfg.grid.width
    grids = torch.randint(0, tiny_cfg.grid.num_colors, (B, H, W))
    N = model.encoder.num_patches

    full = model.encode(grids)
    assert full.shape == (B, N, tiny_cfg.encoder.dim)

    ctx_idx = torch.arange(N // 2).unsqueeze(0).expand(B, -1)
    tgt_idx = torch.arange(N // 2, N).unsqueeze(0).expand(B, -1)
    ctx = model.encode(grids, token_index=ctx_idx)
    pred = model.jepa_predict(ctx, ctx_idx, tgt_idx)
    assert pred.shape == (B, tgt_idx.size(1), tiny_cfg.encoder.dim)


def test_dynamics_and_imagine(tiny_cfg):
    model = WorldModel(tiny_cfg)
    B, T = 4, tiny_cfg.world_model.max_context
    H, W = tiny_cfg.grid.height, tiny_cfg.grid.width
    N = model.encoder.num_patches
    grids = torch.randint(0, tiny_cfg.grid.num_colors, (B, T, H, W))
    kind = torch.randint(0, tiny_cfg.action.num_action_types, (B, T))
    xy = torch.full((B, T, 2), -1)

    z = model.encode_seq(grids)
    assert z.shape == (B, T, N, tiny_cfg.encoder.dim)
    pred = model.dynamics_predict(z, kind, xy)
    assert pred.shape == z.shape

    rollout = model.imagine(z[:, 0], kind[:, :tiny_cfg.plan.horizon], xy[:, :tiny_cfg.plan.horizon])
    assert rollout.shape == (B, tiny_cfg.plan.horizon, N, tiny_cfg.encoder.dim)


def test_decoder_shape(tiny_cfg):
    model = WorldModel(tiny_cfg)
    B = 4
    N = model.encoder.num_patches
    latents = torch.randn(B, N, tiny_cfg.encoder.dim)
    logits = model.decode(latents)
    assert logits.shape == (B, tiny_cfg.grid.height, tiny_cfg.grid.width, tiny_cfg.grid.num_colors)
