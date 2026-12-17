# Section IV-F: positive IoU threshold of 0.3 for every class instead of 0.25 for pedestrians.
# The paper trains one run with --cfg-options randomness.seed=1.
_base_ = '../dopfusion_vod.py'

model = dict(stage2_head=dict(pos_iou_thr=(0.3, 0.3, 0.3)))
