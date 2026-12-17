"""Stage 1 of DopFusion: MSSF-PP with the motion score of Eq. (1) as an eighth point channel (Section III-A)."""
import torch

from mmdet3d.models.detectors.voxelnet_fuse import VoxelNetFuse
from mmdet3d.registry import MODELS


@MODELS.register_module()
class DopFusionVoxelNet(VoxelNetFuse):
    """VoxelNetFuse whose pillar encoder also receives the per-point motion score."""

    def __init__(self, motion_scorer: dict, **kwargs):
        super().__init__(**kwargs)
        self.motion_scorer = MODELS.build(motion_scorer)

    def extract_pts_feat(self, voxel_dict, **kwargs):
        s_motion = self.motion_scorer(voxel_dict['voxels'],
                                      voxel_dict['num_points'])
        voxel_dict = dict(voxel_dict)
        voxel_dict['voxels'] = torch.cat([voxel_dict['voxels'], s_motion],
                                         dim=-1)
        return super().extract_pts_feat(voxel_dict, **kwargs)
