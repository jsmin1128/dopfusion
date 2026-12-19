"""Per-point motion score of Stage 1, Eq. (1) (Section III-A)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmdet3d.registry import MODELS


@MODELS.register_module()
class MotionScorer(nn.Module):
    """s_motion = sigmoid((|v_rc| - mu) / tau) with learnable mu and tau in m/s.

    Args:
        vr_comp_idx (int): Channel of the ego-motion-compensated radial
            velocity v_rc in the radar points. Defaults to 5.
        mu_init (float): Initial decision boundary mu. Defaults to 0.3.
        tau_init (float): Initial softness tau. Defaults to 0.1.
        disabled (bool): Output zeros while keeping mu and tau as parameters
            (the w/o motion scorer row of Table 6). Defaults to False.
    """

    def __init__(self,
                 vr_comp_idx: int = 5,
                 mu_init: float = 0.3,
                 tau_init: float = 0.1,
                 disabled: bool = False):
        super().__init__()
        self.vr_comp_idx = vr_comp_idx
        self.mu = nn.Parameter(torch.tensor(mu_init))
        # tau = softplus(tau_raw) + 0.01, so tau stays positive.
        self.tau_raw = nn.Parameter(
            torch.tensor(math.log(math.exp(tau_init - 1e-2) - 1)))
        self.disabled = disabled

    def forward(self, voxels: Tensor, num_points: Tensor) -> Tensor:
        """Return scores of shape (num_voxels, max_points, 1), zero in padding slots."""
        if self.disabled:
            return voxels.new_zeros(voxels.shape[0], voxels.shape[1], 1)
        tau = F.softplus(self.tau_raw) + 1e-2
        s_motion = torch.sigmoid(
            (voxels[..., self.vr_comp_idx].abs() - self.mu) / tau)
        valid = (torch.arange(voxels.shape[1], device=voxels.device)[None]
                 < num_points[:, None])
        return (s_motion * valid.float()).unsqueeze(-1)
