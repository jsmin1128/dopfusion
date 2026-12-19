# Table 6, w/o motion scorer: the eighth point channel of Stage 1 is zero.
# The paper trains one run with --cfg-options randomness.seed=1.
_base_ = '../dopfusion_vod.py'

model = dict(motion_scorer=dict(disabled=True))
