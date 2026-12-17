# DopFusion on TJ4DRadSet with the raw radial velocity channel set to zero (Table 3, raw v_r = 0).
# The input then holds the information of the five-channel MSSF-PP baseline.
_base_ = './dopfusion_tj4d.py'

train_dataloader = dict(
    dataset=dict(
        dataset=dict(
            data_prefix=dict(
                pts='training/velodyne_reduced_7ch_novr',
                img='training/image_2'))))
val_dataloader = dict(
    dataset=dict(
        data_prefix=dict(
            pts='training/velodyne_reduced_7ch_novr', img='training/image_2')))
test_dataloader = val_dataloader
