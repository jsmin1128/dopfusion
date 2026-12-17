# DopFusion on View-of-Delft with a single radar scan per frame (Table 7, Single scan).
# The paper trains one run with --cfg-options randomness.seed=1.
_base_ = './dopfusion_vod.py'

data_root = 'data/vod_1scan/'
train_dataloader = dict(dataset=dict(dataset=dict(data_root=data_root)))
val_dataloader = dict(dataset=dict(data_root=data_root))
test_dataloader = val_dataloader
val_evaluator = [
    dict(
        type='VODMetric',
        ann_file=data_root + 'kitti_infos_val.pkl',
        metric='bbox',
        backend_args=None)
]
test_evaluator = val_evaluator
