# Table 6, w/o grid attention: no grid tokens, so Stage 2 samples neither the image nor the BEV map.
# The paper trains one run with --cfg-options randomness.seed=1.
_base_ = '../dopfusion_vod.py'

model = dict(stage2_head=dict(use_grid_attention=False))
