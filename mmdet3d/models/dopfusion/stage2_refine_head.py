"""Stage 2 of DopFusion: Doppler-aware refinement of the Stage 1 candidates (Section III-B).

Each refined box keeps its Stage 1 score and carries a radial velocity (Eq. 7) and a motion-state score (Eq. 8).
"""
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet3d.models.layers import nms_bev
from mmdet3d.models.layers.fusion_layers import apply_3d_transformation
from mmdet3d.registry import MODELS
from mmdet3d.structures import LiDARInstance3DBoxes, xywhr2xyxyr
from . import stage2_targets as targets

# Radar point channels: x, y, z, RCS, v_r, v_rc, scan age t (Section III-A).
# Boxes are (x, y, z, l, w, h, yaw) in the radar frame, with z at the bottom.


def to_canonical(dx: Tensor, dy: Tensor, yaw: Tensor):
    """Planar offsets from a box center in the frame of the box, Eq. (2)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return dx * c + dy * s, -dx * s + dy * c


def box_members(boxes: Tensor, points: Tensor, scale: float):
    """Canonical coordinates (N, P) of all points and their membership in the boxes.

    Membership tests only the BEV footprint, enlarged by ``scale``.
    """
    lx, ly = to_canonical(points[:, 0][None] - boxes[:, 0:1],
                          points[:, 1][None] - boxes[:, 1:2], boxes[:, 6:7])
    member = (lx.abs() <= scale * boxes[:, 3:4] / 2) & \
             (ly.abs() <= scale * boxes[:, 4:5] / 2)
    return lx, ly, member


def radial_velocity(boxes: Tensor, points: Tensor, member: Tensor,
                    q: float) -> Tensor:
    """Doppler readout of Eq. (7), shape (N, 2).

    The signed v_rc of the member whose |v_rc| is at quantile ``q`` among the
    members, along the unit vector from the sensor to the box center. Boxes
    without members get zero.
    """
    n = boxes.shape[0]
    v = points[:, 5][None].expand(n, -1)
    av = v.abs().masked_fill(~member, -1.0)
    n_member = member.float().sum(1)
    rank = ((n_member - 1).clamp(min=0) * q).long()
    _, order = av.sort(dim=1)  # non-members (-1) come first
    pad = (av.shape[1] - n_member).long()
    pick = (pad + rank).clamp(max=av.shape[1] - 1)
    s = torch.gather(torch.gather(v, 1, order), 1, pick[:, None]).squeeze(1)
    s = torch.where(n_member > 0, s, torch.zeros_like(s))
    u = boxes[:, :2] / boxes[:, :2].norm(dim=1, keepdim=True).clamp(min=1e-6)
    return s[:, None] * u


def project_to_image(pts: Tensor, meta: dict):
    """Pixel coordinates (u, v) and depth of radar-frame points in the input image.

    The points are mapped back through the point-cloud augmentation, projected
    with ``lidar2img``, and then resized and flipped like the image.
    """
    p_orig = apply_3d_transformation(pts, 'LIDAR', meta, reverse=True)
    lidar2img = pts.new_tensor(np.asarray(meta['lidar2img']))
    ph = torch.cat([p_orig, pts.new_ones(p_orig.shape[0], 1)], -1) @ lidar2img.T
    d = ph[:, 2]
    u = ph[:, 0] / d.clamp(min=1e-3)
    v = ph[:, 1] / d.clamp(min=1e-3)
    scale_factor = meta.get('scale_factor', None)
    if scale_factor is not None:
        u = u * float(scale_factor[0])
        v = v * float(scale_factor[1])
    if meta.get('flip', False):
        u = meta['img_shape'][1] - u
    return u, v, d


class CrossModalDeformableAttention(nn.Module):
    """Deformable cross-attention of Eq. (5) with a shared value projection and averaged heads.

    The offset and attention-logit layers are zero-initialized, so sampling
    starts at the reference location with equal weights. Offsets are scaled by
    ``off_scale`` in normalized map coordinates.
    """

    def __init__(self, dim=64, kv_dim=256, n_heads=4, n_points=4,
                 off_scale=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.n_points = n_points
        self.off_scale = off_scale
        self.off = nn.Linear(dim, n_heads * n_points * 2)
        self.att = nn.Linear(dim, n_heads * n_points)
        self.val = nn.Linear(kv_dim, dim)
        self.out = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(inplace=True),
                                 nn.Linear(dim, dim))
        nn.init.zeros_(self.off.weight)
        nn.init.zeros_(self.off.bias)
        nn.init.zeros_(self.att.weight)
        nn.init.zeros_(self.att.bias)

    def sample(self, q: Tensor, ref: Tensor, feat: Tensor) -> Tensor:
        """s(q, r, F) of Eq. (5) for queries (N, dim), references (N, 2) in [0, 1] and a map (C, H, W)."""
        n = q.shape[0]
        hp = self.n_heads * self.n_points
        off = self.off(q).view(n, hp, 2) * self.off_scale
        loc = (ref[:, None, :] + off).clamp(0.0, 1.0)
        grid = loc.view(1, n, hp, 2) * 2.0 - 1.0
        s = F.grid_sample(feat[None].float(), grid, mode='bilinear',
                          align_corners=False)[0]  # (C, N, HP)
        s = s.permute(1, 2, 0)
        v = self.val(s).view(n, self.n_heads, self.n_points, -1)
        a = self.att(q).view(n, self.n_heads, self.n_points).softmax(dim=-1)
        return (a[..., None] * v).sum(dim=2).mean(dim=1)

    def forward(self, q: Tensor, ref: Tensor, feats,
                valid: Tensor = None) -> Tensor:
        """Update the queries from [q; s]. Samples from a list of maps are averaged."""
        if isinstance(feats, (list, tuple)):
            s = sum(self.sample(q, ref, f) for f in feats) / len(feats)
        else:
            s = self.sample(q, ref, feats)
        if valid is not None:
            s = s * valid[:, None].float()
        return self.out(torch.cat([q, s], dim=1))


@MODELS.register_module()
class Stage2RefineHead(BaseModule):
    """Refinement head of Fig. 2.

    Args:
        img_levels (tuple[int]): Image pyramid levels sampled by the grid
            tokens. Defaults to (0, 1), i.e. P2 and P3.
        max_points (int): Member points kept per candidate (K). Defaults to 32.
        grid_size (int): Grid points per box axis. Defaults to 5.
        member_scale (float): Box enlargement for membership. Defaults to 1.2.
        scan_interval (float): Delta t of Eq. (3) in seconds. Defaults to 0.075.
        max_positives (int): Positive candidates sampled per frame in
            training. Defaults to 24.
        num_jitter (int): Perturbed copies per ground-truth box. Defaults to 3.
        max_jitter (int): Injected copies kept per frame. Defaults to 32.
        lambda_refine, lambda_vel, lambda_mov (float): Loss weights of
            Eq. (6). Defaults to 2.0, 0.5 and 0.2.
        delta_xy_max, delta_z_max, delta_log_size_max, delta_yaw_max (float):
            Clamps of the box residuals (Section III-B4).
        nms_thr, score_thr, max_num: Class-wise BEV NMS IoU threshold, score
            threshold and maximum number of boxes per frame at test time.
        pos_iou_thr (tuple[float]): Positive 3D IoU threshold per class.
        readout_quantile (float): Quantile of the velocity readout, Eq. (7).
            Defaults to 0.75.
        use_motion_compensation, use_physical_prior, use_grid_attention,
        use_doppler (bool): Ablation switches of Table 6. A switched-off
            component keeps its parameters; its computation or its input is
            removed. ``use_doppler=False`` zeroes the Doppler channels of the
            points and of the physical prior vector and also turns off motion
            compensation.
    """

    def __init__(self,
                 bev_channels=384,
                 img_channels=256,
                 img_levels=(0, 1),
                 embed_dim=64,
                 feat_dim=256,
                 max_points=32,
                 grid_size=5,
                 member_scale=1.2,
                 scan_interval=0.075,
                 max_positives=24,
                 num_jitter=3,
                 max_jitter=32,
                 lambda_refine=2.0,
                 lambda_vel=0.5,
                 lambda_mov=0.2,
                 delta_xy_max=1.5,
                 delta_z_max=1.0,
                 delta_log_size_max=0.7,
                 delta_yaw_max=0.6,
                 nms_thr=0.01,
                 score_thr=0.1,
                 max_num=50,
                 point_cloud_range=(0, -25.6, -3, 51.2, 25.6, 2),
                 num_classes=3,
                 pos_iou_thr=(0.25, 0.3, 0.3),
                 readout_quantile=0.75,
                 use_motion_compensation=True,
                 use_physical_prior=True,
                 use_grid_attention=True,
                 use_doppler=True,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        assert len(pos_iou_thr) == num_classes
        self.img_levels = tuple(img_levels)
        self.max_points = max_points
        self.grid_size = grid_size
        self.member_scale = member_scale
        self.scan_interval = scan_interval
        self.max_positives = max_positives
        self.num_jitter = num_jitter
        self.max_jitter = max_jitter
        self.lambda_refine = lambda_refine
        self.lambda_vel = lambda_vel
        self.lambda_mov = lambda_mov
        self.delta_max = (delta_xy_max, delta_z_max, delta_log_size_max,
                          delta_yaw_max)
        self.nms_thr = nms_thr
        self.score_thr = score_thr
        self.max_num = max_num
        self.pcr = point_cloud_range
        self.num_classes = num_classes
        self.pos_iou_thr = tuple(pos_iou_thr)
        self.readout_quantile = readout_quantile
        self.use_motion_compensation = use_motion_compensation
        self.use_physical_prior = use_physical_prior
        self.use_grid_attention = use_grid_attention
        self.use_doppler = use_doppler

        d = embed_dim
        self.pt_mlp = nn.Sequential(nn.Linear(11, d), nn.ReLU(inplace=True),
                                    nn.Linear(d, d))
        self.pt_fc = nn.Linear(2 * d, d)
        self.phys_fc = nn.Linear(17 + num_classes, d)
        self.gpe = nn.Sequential(nn.Linear(7, d), nn.ReLU(inplace=True),
                                 nn.Linear(d, d))
        self.cmda_img = CrossModalDeformableAttention(d, img_channels)
        self.cmda_bev = CrossModalDeformableAttention(d, bev_channels)
        self.self_attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.trunk = nn.Sequential(nn.Linear(d, feat_dim), nn.ReLU(inplace=True),
                                   nn.Linear(feat_dim, feat_dim),
                                   nn.ReLU(inplace=True))
        self.reg_fc = nn.Linear(feat_dim, 7)
        # Residual velocity head, trained with L_vel (Section III-C). predict() does not use
        # it: the output velocity is the readout of Eq. (7).
        self.vel_fc = nn.Linear(feat_dim, 2)
        # Motion-state head of Eq. (8), trained with L_mov: alpha = mov_w, beta = mov_b,
        # f_mov = mov_fc. It gives moving_scores; the motion-state results of the paper come
        # from the same head refitted after training (evaluation/velocity_motion_state.py).
        self.mov_fc = nn.Linear(feat_dim, 1)
        self.mov_w = nn.Parameter(torch.tensor(1.0))
        self.mov_b = nn.Parameter(torch.tensor(0.0))
        for layer in (self.reg_fc, self.vel_fc, self.mov_fc):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def decode(self, boxes: Tensor, deltas: Tensor) -> Tensor:
        """Apply clamped residuals; (dx, dy) are in the box frame, sizes in log scale (Section III-B4)."""
        mxy, mz, mls, myaw = self.delta_max
        dx = deltas[:, 0].clamp(-mxy, mxy)
        dy = deltas[:, 1].clamp(-mxy, mxy)
        dz = deltas[:, 2].clamp(-mz, mz)
        dl = deltas[:, 3:6].clamp(-mls, mls)
        dyaw = deltas[:, 6].clamp(-myaw, myaw)
        c, s = torch.cos(boxes[:, 6]), torch.sin(boxes[:, 6])
        out = boxes.clone()
        out[:, 0] = boxes[:, 0] + dx * c - dy * s
        out[:, 1] = boxes[:, 1] + dx * s + dy * c
        out[:, 2] = boxes[:, 2] + dz
        out[:, 3:6] = boxes[:, 3:6] * torch.exp(dl)
        out[:, 6] = boxes[:, 6] + dyaw
        return out

    def encode(self, boxes: Tensor, gts: Tensor) -> Tensor:
        """Regression targets of ``boxes`` towards ``gts``; the yaw residual is wrapped to [-pi/2, pi/2)."""
        dx, dy = to_canonical(gts[:, 0] - boxes[:, 0], gts[:, 1] - boxes[:, 1],
                              boxes[:, 6])
        dz = gts[:, 2] - boxes[:, 2]
        dl = torch.log((gts[:, 3:6] / boxes[:, 3:6]).clamp(min=1e-4))
        dyaw = gts[:, 6] - boxes[:, 6]
        dyaw = torch.remainder(dyaw + np.pi / 2, np.pi) - np.pi / 2
        return torch.stack([dx, dy, dz, dl[:, 0], dl[:, 1], dl[:, 2], dyaw], 1)

    def motion_compensate(self, points: Tensor) -> Tensor:
        """BEV positions after Eq. (3): p' = p + v_rc * |t| * dt along the line of sight."""
        px, py = points[:, 0], points[:, 1]
        rho = torch.hypot(px, py).clamp(min=1e-6)
        shift = points[:, 5] * points[:, 6].abs() * self.scan_interval
        return torch.stack([px + shift * px / rho, py + shift * py / rho], 1)

    def encode_candidates(self, boxes: Tensor, scores: Tensor, labels: Tensor,
                          points: Tensor, img_feats: List[Tensor],
                          bev_feat: Tensor, meta: dict):
        """Encode the candidates of one sample (Sections III-B1 to III-B4).

        Returns the trunk features (N, feat_dim), the 90th percentile of
        |v_rc| over the members (N,), the physical prior vector (N, 17) and the
        membership mask (N, P).
        """
        n = boxes.shape[0]
        dev = boxes.device
        pz = points[:, 2]
        lx, ly, member = box_members(boxes, points, self.member_scale)
        inbox = (lx.abs() <= boxes[:, 3:4] / 2) & (ly.abs() <= boxes[:, 4:5] / 2)
        zc = boxes[:, 2:3] + boxes[:, 5:6] / 2

        # Set token (Section III-B1): the K members closest to the center.
        order = (lx**2 + ly**2 + (~member).float() * 1e9).argsort(
            dim=1)[:, :self.max_points]
        sel = torch.gather(member, 1, order)
        if self.use_motion_compensation and self.use_doppler:
            cxy = self.motion_compensate(points)
        else:
            cxy = points[:, :2]
        lxc, lyc = to_canonical(cxy[:, 0][None] - boxes[:, 0:1],
                                cxy[:, 1][None] - boxes[:, 1:2], boxes[:, 6:7])

        def g(a):
            return torch.gather(a, 1, order)

        def e(a):
            return a[None].expand(n, -1)

        vrc = points[:, 5]
        if self.use_doppler:
            ch_vr = g(e(points[:, 4]))
            ch_vrc = g(e(vrc))
            ch_vabs = ch_vrc.abs()
        else:
            ch_vr = ch_vrc = ch_vabs = torch.zeros_like(g(lx))
        # Point attributes of Eq. (4).
        pt = torch.stack([
            g(lx), g(ly), g(e(pz)) - zc, g(inbox.float()),
            g(e(points[:, 3])) / 10.0, ch_vr, ch_vrc, ch_vabs,
            g(e(points[:, 6])), g(lxc), g(lyc)], dim=-1)
        pt = pt * sel[..., None].float()
        h = self.pt_mlp(pt) * sel[..., None].float()
        h_max = h.masked_fill(~sel[..., None], -1e9).max(dim=1).values
        h_max = torch.where(sel.any(1, keepdim=True), h_max,
                            torch.zeros_like(h_max))
        h_mean = h.sum(1) / sel.float().sum(1, keepdim=True).clamp(min=1)
        f_pt = self.pt_fc(torch.cat([h_max, h_mean], dim=1))

        # Physical prior vector (Section III-B2).
        n_in = inbox.float().sum(1)
        n_ring = (member.float().sum(1) - n_in).clamp(min=0)
        area = (boxes[:, 3] * boxes[:, 4]).clamp(min=0.1)
        vm = vrc[None].expand(n, -1)
        absv = vm.abs().masked_fill(~member, -1.0)
        n_member = member.float().sum(1)
        k90 = ((n_member - 1).clamp(min=0) * 0.9).long()
        pad = (absv.shape[1] - n_member).long()
        p90 = absv.sort(dim=1).values.gather(
            1, (pad + k90).clamp(max=absv.shape[1] - 1)[:, None]).squeeze(1)
        p90 = p90.clamp(min=0)
        strong = member & (vm.abs() > 0.1)
        coherence = (torch.sign(vm).masked_fill(~strong, 0).sum(1).abs()
                     / strong.float().sum(1).clamp(min=1))
        wsum = member.float().sum(1).clamp(min=1)
        cen_dx = lx.masked_fill(~member, 0).sum(1) / wsum
        cen_dy = ly.masked_fill(~member, 0).sum(1) / wsum
        wv = vm.abs().masked_fill(~member, 0) + 1e-6 * member.float()
        wvs = wv.sum(1).clamp(min=1e-6)
        dcen_dx = (lx * wv).sum(1) / wvs
        dcen_dy = (ly * wv).sum(1) / wvs
        ctr = boxes[:, :3].clone()
        ctr[:, 2] = zc.squeeze(1)
        u_c, v_c, d_c = project_to_image(ctr, meta)
        img_h, img_w = meta['img_shape'][:2]
        img_ok = (d_c > 0.1) & (u_c >= 0) & (u_c < img_w) & (v_c >= 0) \
            & (v_c < img_h)
        onehot = F.one_hot(labels.long().clamp(0, self.num_classes - 1),
                           self.num_classes).float()
        if self.use_doppler:
            p90_c, coh_c, dcx_c, dcy_c = p90, coherence, dcen_dx, dcen_dy
        else:
            p90_c, coh_c = torch.zeros_like(p90), torch.zeros_like(coherence)
            dcx_c, dcy_c = torch.zeros_like(dcen_dx), torch.zeros_like(dcen_dy)
        phys = torch.stack([
            torch.log1p(n_in), torch.log1p(n_ring), n_in / area, p90_c, coh_c,
            cen_dx, cen_dy, dcx_c, dcy_c, scores,
            torch.hypot(boxes[:, 0], boxes[:, 1]) / self.pcr[3],
            boxes[:, 3], boxes[:, 4], boxes[:, 5],
            torch.sin(boxes[:, 6]), torch.cos(boxes[:, 6]),
            img_ok.float()], dim=1)
        tokens = [f_pt[:, None]]
        if self.use_physical_prior:
            tokens.append(self.phys_fc(torch.cat([phys, onehot], dim=1))[:, None])

        # Grid tokens (Section III-B3): image, then BEV deformable attention.
        if self.use_grid_attention:
            gn = self.grid_size
            num_grid = gn**3
            lin = torch.linspace(-0.5 + 0.5 / gn, 0.5 - 0.5 / gn, gn, device=dev)
            gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing='ij')
            rel = torch.stack([gx, gy, gz], dim=-1).view(num_grid, 3)
            dcan = rel[None] * boxes[:, None, 3:6]  # (N, G, 3) in m
            c, s = torch.cos(boxes[:, 6]), torch.sin(boxes[:, 6])
            gwx = boxes[:, None, 0] + dcan[..., 0] * c[:, None] - dcan[..., 1] * s[:, None]
            gwy = boxes[:, None, 1] + dcan[..., 0] * s[:, None] + dcan[..., 1] * c[:, None]
            gwz = zc + dcan[..., 2]
            gw = torch.stack([gwx, gwy, gwz], dim=-1)
            # Number of members in each grid cell.
            bx = ((lx / boxes[:, 3:4] + 0.5) * gn).floor().clamp(0, gn - 1)
            by = ((ly / boxes[:, 4:5] + 0.5) * gn).floor().clamp(0, gn - 1)
            bz = (((pz[None] - boxes[:, 2:3]) / boxes[:, 5:6]) * gn).floor().clamp(0, gn - 1)
            cell = (bz * gn * gn + by * gn + bx).long()
            count = torch.zeros(n, num_grid, device=dev)
            count.scatter_add_(1, cell, member.float())
            gpe_in = torch.cat([rel[None].expand(n, -1, -1),
                                boxes[:, None, :3].expand(-1, num_grid, -1) / 50.0,
                                torch.log1p(count)[..., None]], dim=-1)
            tok = self.gpe(gpe_in).view(n * num_grid, -1)
            u_g, v_g, d_g = project_to_image(gw.view(-1, 3), meta)
            ref_img = torch.stack([u_g / img_w, v_g / img_h], dim=1).clamp(0, 1)
            # Grid points behind the camera get no visual feature.
            tok = self.cmda_img(tok, ref_img, img_feats, valid=d_g > 0.1)
            ref_bev = torch.stack(
                [(gw.view(-1, 3)[:, 0] - self.pcr[0]) / (self.pcr[3] - self.pcr[0]),
                 (gw.view(-1, 3)[:, 1] - self.pcr[1]) / (self.pcr[4] - self.pcr[1])],
                dim=1).clamp(0, 1)
            tok = self.cmda_bev(tok, ref_bev, bev_feat)
            tokens.append(tok.view(n, num_grid, -1))

        seq = torch.cat(tokens, dim=1)
        att, _ = self.self_attn(seq, seq, seq)
        seq = self.ln(seq + att)
        feats = self.trunk(seq.mean(dim=1))
        return feats, p90.detach(), phys, member

    def loss(self, proposals: List, batch_data_samples: List,
             points_list: List[Tensor], img_feats, bev_feats: Tensor,
             batch_input_metas: List[dict]) -> dict:
        img_feats = [img_feats[level] for level in self.img_levels]
        dev = bev_feats.device
        loss_refine, loss_vel, loss_mov = [], [], []
        for b, data_sample in enumerate(batch_data_samples):
            gt = data_sample.gt_instances_3d
            gt_boxes = gt.bboxes_3d.tensor.to(dev)[:, :7]
            gt_labels = gt.labels_3d.to(dev)
            motion_labels = getattr(gt, 'gt_motion_labels', None)
            vel_labels = getattr(gt, 'gt_vel_labels', None)
            keep = (gt_labels >= 0) & (gt_labels < self.num_classes)
            gt_boxes, gt_labels = gt_boxes[keep], gt_labels[keep]
            if motion_labels is not None:
                motion_labels = motion_labels.to(dev)[keep]
            if vel_labels is not None:
                vel_labels = vel_labels.to(dev)[keep]

            # Candidates: the RPN proposals and injected ground-truth copies (Section III-C).
            prop = proposals[b]
            jb, jl, js, source = targets.jitter_gt(
                gt_boxes, gt_labels, num_jitter=self.num_jitter)
            if jb.shape[0] > self.max_jitter:
                pick = torch.randperm(jb.shape[0], device=dev)[:self.max_jitter]
                jb, jl, js, source = jb[pick], jl[pick], js[pick], source[pick]
            n_prop = prop.bboxes_3d.tensor.shape[0]
            boxes = torch.cat([prop.bboxes_3d.tensor.to(dev)[:, :7], jb])
            scores = torch.cat([prop.scores_3d.to(dev), js])
            labels = torch.cat([prop.labels_3d.to(dev), jl])
            target = targets.assign_proposals(boxes, labels, gt_boxes, gt_labels,
                                              self.pos_iou_thr)
            target[n_prop:] = source
            idx = targets.sample_positives(target, self.max_positives)
            if len(idx) == 0:
                continue
            boxes, scores, labels = boxes[idx], scores[idx], labels[idx]
            target = target[idx]
            points = points_list[b].to(dev)
            feats, p90, _, member = self.encode_candidates(
                boxes, scores, labels, points, [f[b] for f in img_feats],
                bev_feats[b], batch_input_metas[b])
            loss_refine.append(F.smooth_l1_loss(
                self.reg_fc(feats), self.encode(boxes, gt_boxes[target]),
                reduction='mean'))

            # The motion-state and velocity heads see detached features (Section III-B4).
            if motion_labels is None:
                continue
            feats = feats.detach()
            y = motion_labels[target]
            known = y >= 0
            if known.any():
                # One candidate per labeled object: the one with the highest score.
                cand = torch.where(known)[0]
                obj = target[cand]
                best = torch.stack([
                    group[scores[cand][group].argmax()] for t in obj.unique()
                    for group in [torch.where(obj == t)[0]]])
                pick = cand[best]
                logit = (self.mov_w * p90[pick] + self.mov_b
                         + self.mov_fc(feats[pick]).squeeze(-1))
                y_pick = y[known][best].float()
                bce = F.binary_cross_entropy_with_logits(logit, y_pick,
                                                         reduction='none')
                # Moving and static labels weigh equally.
                parts = [bce[m].mean() for m in (y_pick > 0.5, y_pick < 0.5)
                         if m.any()]
                loss_mov.append(sum(parts) / len(parts))
            moving = known & (y == 1)
            if vel_labels is not None and moving.any():
                # Residual on top of the 90th-percentile readout of the candidate.
                v_rad = radial_velocity(boxes, points, member, 0.9)
                v_pred = v_rad[moving] + self.vel_fc(feats[moving])
                loss_vel.append(F.smooth_l1_loss(
                    v_pred, vel_labels[target][moving], reduction='mean'))
        # Keeps every parameter in the graph when a term has no samples.
        zero = sum(p.sum() for p in self.parameters()) * 0.0

        def mean(terms, weight):
            return torch.stack(terms).mean() * weight if terms else zero

        return dict(
            loss_s2_refine=mean(loss_refine, self.lambda_refine),
            loss_s2_mov=mean(loss_mov, self.lambda_mov),
            loss_s2_vel=mean(loss_vel, self.lambda_vel))

    @torch.no_grad()
    def predict(self, proposals: List, points_list: List[Tensor], img_feats,
                bev_feats: Tensor, batch_input_metas: List[dict]) -> List:
        img_feats = [img_feats[level] for level in self.img_levels]
        dev = bev_feats.device
        results = []
        for b, prop in enumerate(proposals):
            boxes = prop.bboxes_3d.tensor.to(dev)[:, :7]
            scores = prop.scores_3d.to(dev)
            labels = prop.labels_3d.to(dev)
            res = InstanceData()
            if boxes.shape[0] == 0:
                res.bboxes_3d = prop.bboxes_3d
                res.scores_3d = scores
                res.labels_3d = labels
                res.velocities = scores.new_zeros((0, 2))
                res.moving_scores = scores.new_zeros((0, ))
                results.append(res)
                continue
            points = points_list[b].to(dev)
            feats, p90, _, _ = self.encode_candidates(
                boxes, scores, labels, points, [f[b] for f in img_feats],
                bev_feats[b], batch_input_metas[b])
            refined = self.decode(boxes, self.reg_fc(feats))
            _, _, member = box_members(refined, points, self.member_scale)
            velocity = radial_velocity(refined, points, member,
                                       self.readout_quantile)
            moving = (self.mov_w * p90 + self.mov_b
                      + self.mov_fc(feats).squeeze(-1)).sigmoid()
            # Each refined box keeps the score of its proposal. Class-wise BEV
            # NMS and the score threshold as in the baseline, then at most
            # max_num boxes.
            keep = []
            for c in range(self.num_classes):
                idx = torch.where(labels == c)[0]
                if len(idx) == 0:
                    continue
                bev = xywhr2xyxyr(LiDARInstance3DBoxes(refined[idx]).bev)
                keep.append(idx[nms_bev(bev, scores[idx], thresh=self.nms_thr)])
            keep = (torch.cat(keep) if keep
                    else torch.zeros(0, dtype=torch.long, device=dev))
            keep = keep[scores[keep] >= self.score_thr]
            if len(keep) > self.max_num:
                keep = keep[scores[keep].argsort(descending=True)[:self.max_num]]
            res.bboxes_3d = LiDARInstance3DBoxes(refined[keep], box_dim=7)
            res.scores_3d = scores[keep]
            res.labels_3d = labels[keep]
            res.velocities = velocity[keep]
            res.moving_scores = moving[keep]
            results.append(res)
        return results
