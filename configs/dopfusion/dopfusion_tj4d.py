# DopFusion on TJ4DRadSet, single radar scan + camera (Table 3).
# Points are in the seven-channel layout of tools/dataset_converters/convert_tj4d_7ch.py.
# TJ4DRadSet has no motion labels, so only detection is trained and evaluated.
# The paper trains one run with --cfg-options randomness.seed=1.
# Based on the MSSF-PP config released with the MSSF checkpoints.
# The MSSF parts are under the MSSF Custom License v1.0 (LICENSE_MSSF).

point_cloud_range = [0, -39.68, -4, 69.12, 39.68, 2]
voxel_size = [0.16, 0.16, 6]
class_names = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
metainfo = dict(classes=class_names)
input_modality = dict(use_lidar=True, use_camera=True)
dataset_type = 'TJ4DDataset'
data_root = 'data/tj4d/'
backend_args = None
# HTC R50 trained on nuImages (MMDetection3D model zoo); image backbone and FPN stay frozen.
image_pretrained = 'checkpoints/htc_r50_fpn_coco-20e_20e_nuim_20201008_211415-d6c60a2c.pth'

model = dict(
    type='DopFusionTwoStage',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        pad_size_divisor=32,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        voxel=True,
        voxel_layer=dict(
            max_num_points=32,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=(16000, 40000))),
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(
            type='Pretrained', checkpoint=image_pretrained,
            prefix='backbone.')),
    img_neck=dict(
        type='mmdet.FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=5,
        init_cfg=dict(
            type='Pretrained', checkpoint=image_pretrained, prefix='neck.')),
    motion_scorer=dict(
        type='MotionScorer', vr_comp_idx=5, mu_init=0.3, tau_init=0.1),
    # Seven radar channels and the motion score.
    voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=8,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        legacy=False),
    middle_encoder=dict(
        type='PointPillarsScatterFuse',
        in_channels=64,
        output_shape=[496, 432],
        voxel_layer=dict(
            max_num_points=32,
            point_cloud_range=point_cloud_range,
            voxel_size=[0.16, 0.16, 0.15],
            max_voxels=(16000, 40000)),
        sparse_shape=[41, 496, 432],
        out_channels=128,
        num_features=7,
        loss_seg_weight=1.0),
    backbone=dict(
        type='SECONDFuse',
        in_channels=[128, 128, 128],
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256],
        voxel_layer=dict(
            max_num_points=32,
            point_cloud_range=point_cloud_range,
            voxel_size=[0.32, 0.32, 0.15],
            max_voxels=(16000, 40000)),
        sparse_shape=[41, 248, 216],
        num_features=7,
        fuse_bev=True),
    neck=dict(
        type='SECONDFPN',
        in_channels=[128, 128, 256],
        upsample_strides=[1, 2, 4],
        out_channels=[128, 128, 128]),
    bbox_head=dict(
        type='Anchor3DHead',
        num_classes=4,
        in_channels=384,
        feat_channels=384,
        use_direction_classifier=True,
        assign_per_class=True,
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',
            ranges=[
                [0, -39.68, -1.163, 69.12, 39.68, -1.163],
                [0, -39.68, -1.353, 69.12, 39.68, -1.353],
                [0, -39.68, -1.363, 69.12, 39.68, -1.363],
                [0, -39.68, -1.403, 69.12, 39.68, -1.403],
            ],
            sizes=[[0.8, 0.6, 1.69], [1.77, 0.78, 1.6], [4.56, 1.84, 1.7],
                   [10.76, 2.66, 3.47]],
            rotations=[0, 1.57],
            reshape_out=False),
        diff_rad_by_sin=True,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.SmoothL1Loss', beta=1.0 / 9.0, loss_weight=2.0),
        loss_dir=dict(
            type='mmdet.CrossEntropyLoss', use_sigmoid=False,
            loss_weight=0.2)),
    train_cfg=dict(
        assigner=[
            dict(  # pedestrian
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                pos_iou_thr=0.5,
                neg_iou_thr=0.35,
                min_pos_iou=0.35,
                ignore_iof_thr=-1),
            dict(  # cyclist
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                pos_iou_thr=0.5,
                neg_iou_thr=0.35,
                min_pos_iou=0.35,
                ignore_iof_thr=-1),
            dict(  # car
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                pos_iou_thr=0.6,
                neg_iou_thr=0.45,
                min_pos_iou=0.45,
                ignore_iof_thr=-1),
            dict(  # truck
                type='Max3DIoUAssigner',
                iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                pos_iou_thr=0.6,
                neg_iou_thr=0.45,
                min_pos_iou=0.45,
                ignore_iof_thr=-1),
        ],
        allowed_border=0,
        pos_weight=-1,
        debug=False),
    # Stage 1 decoding. For the candidates of the second stage, score_thr,
    # nms_pre, nms_thr and max_num are replaced by the proposal settings below.
    test_cfg=dict(
        use_rotate_nms=True,
        nms_across_levels=False,
        nms_thr=0.01,
        score_thr=0.1,
        min_bbox_size=0,
        nms_pre=4096,
        max_num=500),
    # Candidates for the second stage: no score threshold, NMS at IoU 0.8, top 64.
    proposal_topk=64,
    proposal_nms_thr=0.8,
    proposal_nms_pre=1000,
    # Early in training, unbounded regression outputs can give box sizes that
    # overflow the physical prior vector.
    proposal_dim_range=(0.1, 50.0),
    stage2_head=dict(
        type='Stage2RefineHead',
        bev_channels=384,
        img_channels=256,
        img_levels=(0, 1),
        embed_dim=64,
        feat_dim=256,
        max_points=32,
        grid_size=5,
        scan_interval=0.075,
        max_positives=24,
        lambda_refine=2.0,
        lambda_vel=0.5,
        lambda_mov=0.2,
        nms_thr=0.01,
        score_thr=0.1,
        max_num=50,
        point_cloud_range=point_cloud_range,
        num_classes=4,
        pos_iou_thr=(0.25, 0.3, 0.3, 0.3),
        readout_quantile=0.75))

train_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=7,
        use_dim=7,
        backend_args=backend_args),
    dict(
        type='LoadImageFromFile',
        backend_args=backend_args,
        color_type='unchanged',
        to_float32=False),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
    dict(
        type='GlobalRotScaleTrans',
        rot_range=[-0.78539816, 0.78539816],
        scale_ratio_range=[0.95, 1.05]),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=['points', 'img', 'gt_labels_3d', 'gt_bboxes_3d'])
]
test_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=7,
        use_dim=7,
        backend_args=backend_args),
    dict(
        type='LoadImageFromFile',
        backend_args=backend_args,
        to_float32=False,
        color_type='unchanged'),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='GlobalRotScaleTrans',
                rot_range=[0, 0],
                scale_ratio_range=[1., 1.],
                translation_std=[0, 0, 0]),
            dict(type='RandomFlip3D'),
            dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range)
        ]),
    dict(type='Pack3DDetInputs', keys=['points', 'img'])
]
train_dataloader = dict(
    batch_size=8,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='RepeatDataset',
        times=2,
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file='kitti_infos_train.pkl',
            data_prefix=dict(
                pts='training/velodyne_reduced_7ch', img='training/image_2'),
            pipeline=train_pipeline,
            modality=input_modality,
            test_mode=False,
            metainfo=metainfo,
            box_type_3d='LiDAR',
            backend_args=backend_args)))
val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            pts='training/velodyne_reduced_7ch', img='training/image_2'),
        ann_file='kitti_infos_val.pkl',
        pipeline=test_pipeline,
        modality=input_modality,
        test_mode=True,
        metainfo=metainfo,
        box_type_3d='LiDAR',
        backend_args=backend_args))
test_dataloader = val_dataloader
val_evaluator = [
    dict(
        type='TJ4DMetric',
        ann_file=data_root + 'kitti_infos_val.pkl',
        metric='bbox',
        backend_args=backend_args)
]
test_evaluator = val_evaluator

# One-cycle schedule of MSSF-PP: the learning rate rises to 10 * lr over the
# first 40% of the epochs and then decays. RepeatDataset doubles each epoch.
lr = 0.00005
epoch_num = 40
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, betas=(0.95, 0.99), weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2))
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=epoch_num * 0.4,
        eta_min=lr * 10,
        begin=0,
        end=epoch_num * 0.4,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingLR',
        T_max=epoch_num * 0.6,
        eta_min=lr * 1e-4,
        begin=epoch_num * 0.4,
        end=epoch_num * 1,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=epoch_num * 0.4,
        eta_min=0.85 / 0.95,
        begin=0,
        end=epoch_num * 0.4,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=epoch_num * 0.6,
        eta_min=1,
        begin=epoch_num * 0.4,
        end=epoch_num * 1,
        convert_to_iter_based=True)
]
train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=4)
val_cfg = dict()
test_cfg = dict()
auto_scale_lr = dict(enable=False, base_batch_size=48)

default_scope = 'mmdet3d'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'))
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='Det3DLocalVisualizer', vis_backends=vis_backends, name='visualizer')
