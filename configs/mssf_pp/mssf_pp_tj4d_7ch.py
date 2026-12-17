# MSSF-PP on TJ4DRadSet with the seven-channel input of DopFusion (Table 3, 7 channels).
# The paper trains one run with --cfg-options randomness.seed=1.
_base_ = './mssf_pp_tj4d_5ch.py'

point_cloud_range = [0, -39.68, -4, 69.12, 39.68, 2]
backend_args = None

model = dict(
    voxel_encoder=dict(in_channels=7),
    middle_encoder=dict(num_features=7),
    backbone=dict(num_features=7))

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
    dataset=dict(
        dataset=dict(
            pipeline=train_pipeline,
            data_prefix=dict(
                pts='training/velodyne_reduced_7ch', img='training/image_2'))))
val_dataloader = dict(
    dataset=dict(
        pipeline=test_pipeline,
        data_prefix=dict(
            pts='training/velodyne_reduced_7ch', img='training/image_2')))
test_dataloader = val_dataloader
