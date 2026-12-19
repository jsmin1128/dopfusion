"""DopFusion: Stage 1 candidates refined by the Doppler-aware second stage (Fig. 1, Section III)."""
import copy

import torch

from mmdet3d.models.backbones.second_fuse import SECONDFuse
from mmdet3d.registry import MODELS
from .stage1_detector import DopFusionVoxelNet


@MODELS.register_module()
class DopFusionTwoStage(DopFusionVoxelNet):
    """Two-stage detector.

    The detection head of MSSF-PP serves as the RPN. Its outputs are decoded
    without a score threshold: the ``proposal_nms_pre`` highest-scoring boxes
    go through NMS at IoU ``proposal_nms_thr``, and the top ``proposal_topk``
    boxes per frame are refined by the second stage.

    Args:
        stage2_head (dict, optional): Config of the second stage. Without it
            the model runs Stage 1 alone.
        proposal_dim_range (tuple[float], optional): Range in m to which the
            proposal sizes (l, w, h) are clamped before the second stage.
            Early in training, regression outputs can be large enough to
            overflow the physical prior vector.
    """

    def __init__(self,
                 stage2_head=None,
                 proposal_topk=64,
                 proposal_nms_thr=0.8,
                 proposal_nms_pre=1000,
                 proposal_dim_range=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.stage2_head = (MODELS.build(stage2_head)
                            if stage2_head is not None else None)
        self.proposal_topk = proposal_topk
        self.proposal_nms_thr = proposal_nms_thr
        self.proposal_nms_pre = proposal_nms_pre
        self.proposal_dim_range = (tuple(proposal_dim_range)
                                   if proposal_dim_range is not None else None)

    def decode_proposals(self, outs, batch_input_metas):
        """Candidate boxes from the Stage 1 head outputs, without gradient."""
        cfg = copy.deepcopy(self.bbox_head.test_cfg)
        cfg['score_thr'] = 0.0
        cfg['nms_pre'] = self.proposal_nms_pre
        cfg['nms_thr'] = self.proposal_nms_thr
        cfg['max_num'] = self.proposal_topk
        outs = tuple([t.detach() for t in level] for level in outs)
        proposals = self.bbox_head.predict_by_feat(
            *outs, batch_input_metas=batch_input_metas, cfg=cfg)
        if self.proposal_dim_range is not None:
            lo, hi = self.proposal_dim_range
            for p in proposals:
                p.bboxes_3d.tensor[:, 3:6] = p.bboxes_3d.tensor[:, 3:6].clamp(
                    lo, hi)
        return proposals

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        batch_input_metas = [ds.metainfo for ds in batch_data_samples]
        img_feats, pts_feats, points_misc = self.extract_feat(
            batch_inputs_dict, batch_input_metas)
        losses = dict()
        # Stage 1 objective of MSSF-PP: auxiliary segmentation and detection losses.
        if isinstance(self.backbone, SECONDFuse):
            losses.update(self.backbone.aux_loss(
                points_misc, [ds.gt_instances_3d for ds in batch_data_samples]))
        losses.update(self.bbox_head.loss(pts_feats, batch_data_samples,
                                          **kwargs))
        if self.stage2_head is not None:
            with torch.no_grad():
                outs = self.bbox_head(pts_feats)
            proposals = self.decode_proposals(outs, batch_input_metas)
            losses.update(self.stage2_head.loss(
                proposals, batch_data_samples, batch_inputs_dict['points'],
                img_feats, pts_feats[0], batch_input_metas))
        return losses

    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
        if self.stage2_head is None:
            return super().predict(batch_inputs_dict, batch_data_samples,
                                   **kwargs)
        batch_input_metas = [ds.metainfo for ds in batch_data_samples]
        img_feats, pts_feats, _ = self.extract_feat(batch_inputs_dict,
                                                    batch_input_metas)
        proposals = self.decode_proposals(self.bbox_head(pts_feats),
                                          batch_input_metas)
        results_list = self.stage2_head.predict(
            proposals, batch_inputs_dict['points'], img_feats, pts_feats[0],
            batch_input_metas)
        return self.add_pred_to_datasample(batch_data_samples, results_list,
                                           None)
