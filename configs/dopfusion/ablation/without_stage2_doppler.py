# Table 6, w/o Doppler (Stage 2): no Doppler point channels, no motion
# compensation, and no Doppler statistics in the physical prior vector.
# The paper trains one run with --cfg-options randomness.seed=1.
_base_ = '../dopfusion_vod.py'

model = dict(stage2_head=dict(use_doppler=False))
