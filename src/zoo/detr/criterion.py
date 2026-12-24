"""DETR-style criterion: softmax CE + L1 + GIoU.

Shared by both DETR and RT-DETR in the controlled comparison. Classification
heads emit ``num_classes`` logits; a fixed zero no-object logit is appended so
the CE loss (and the no-object weighting) is identical for both detectors.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..rtdetr.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from ...misc.dist_utils import get_world_size, is_dist_available_and_initialized
from ...core import register


@register()
class DetrCriterion(nn.Module):
    __share__ = ["num_classes"]
    __inject__ = ["matcher"]

    def __init__(self, matcher, weight_dict, losses, num_classes=80,
                 empty_weight=0.1, share_matched_indices=False):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.empty_weight = empty_weight
        self.share_matched_indices = share_matched_indices

    def loss_labels(self, outputs, targets, indices, num_boxes):
        src_logits = outputs["pred_logits"]
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat(
            [t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes,
            dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        # original DETR heads emit num_classes + 1 logits with a learnable
        # no-object class; if a head only emits num_classes, append a fixed
        # zero logit so the CE interface stays the same
        if src_logits.shape[-1] == self.num_classes:
            no_object = src_logits.new_zeros(*src_logits.shape[:-1], 1)
            src_logits = torch.cat([src_logits, no_object], dim=-1)

        empty_weight = torch.ones(self.num_classes + 1, device=src_logits.device)
        empty_weight[-1] = self.empty_weight
        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2), target_classes, empty_weight)
        return {"loss_ce": loss_ce}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat(
            [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")
        losses = {"loss_bbox": loss_bbox.sum() / num_boxes}

        loss_giou = 1 - torch.diag(generalized_box_iou(
            box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes)))
        losses["loss_giou"] = loss_giou.sum() / num_boxes
        return losses

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes):
        loss_map = {
            "labels": self.loss_labels,
            "boxes": self.loss_boxes,
        }
        assert loss in loss_map, f"unknown loss {loss}"
        return loss_map[loss](outputs, targets, indices, num_boxes)

    @staticmethod
    def _cast_float(outputs):
        """HungarianMatcher uses torch.cdist, which has no fp16 CUDA kernel.

        Under AMP the decoder emits fp16 logits/boxes, so cast the prediction
        tensors to fp32 before matching and loss computation.
        """
        if not isinstance(outputs, dict):
            return outputs
        out = dict(outputs)
        for k in ("pred_logits", "pred_boxes"):
            v = out.get(k)
            if torch.is_tensor(v) and v.is_floating_point():
                out[k] = v.float()
        return out

    def forward(self, outputs, targets, **kwargs):
        outputs = self._cast_float(outputs)
        outputs_without_aux = {k: v for k, v in outputs.items() if "aux" not in k}

        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor(
            [num_boxes], dtype=torch.float,
            device=next(iter(outputs.values())).device)
        if is_dist_available_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        matched = self.matcher(outputs_without_aux, targets)
        indices = matched["indices"]

        losses = {}
        for loss in self.losses:
            l_dict = self.get_loss(loss, outputs, targets, indices, num_boxes)
            l_dict = {k: l_dict[k] * self.weight_dict[k]
                      for k in l_dict if k in self.weight_dict}
            losses.update(l_dict)

        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                aux_outputs = self._cast_float(aux_outputs)
                if not self.share_matched_indices:
                    indices = self.matcher(aux_outputs, targets)["indices"]
                for loss in self.losses:
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_boxes)
                    l_dict = {k: l_dict[k] * self.weight_dict[k]
                              for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f"_aux_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # RT-DETRv2 query-selection auxiliary supervision
        if "enc_aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["enc_aux_outputs"]):
                aux_outputs = self._cast_float(aux_outputs)
                indices = self.matcher(aux_outputs, targets)["indices"]
                for loss in self.losses:
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_boxes)
                    l_dict = {k: l_dict[k] * self.weight_dict[k]
                              for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f"_enc_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses
