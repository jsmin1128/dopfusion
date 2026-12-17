# Table 6, w/o motion comp.: the set encoder sees the member points at their raw positions.
# The paper trains one run with --cfg-options randomness.seed=1.
_base_ = '../dopfusion_vod.py'

model = dict(stage2_head=dict(use_motion_compensation=False))
