# Table 6, w/o physical prior: no physical prior token.
# The paper trains one run with --cfg-options randomness.seed=1.
_base_ = '../dopfusion_vod.py'

model = dict(stage2_head=dict(use_physical_prior=False))
