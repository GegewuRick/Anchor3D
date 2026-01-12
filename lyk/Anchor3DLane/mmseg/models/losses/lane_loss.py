# --------------------------------------------------------
# Source code for Anchor3DLane
# Copyright (c) 2023 TuSimple
# @Time    : 2023/04/05
# @Author  : Shaofei Huang
# nowherespyfly@gmail.com
# --------------------------------------------------------

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import LOSSES, build_assigner
from .kornia_focal import FocalLoss
from .utils import get_class_weight, weight_reduce_loss


def compute_lane_iou(pred_x, pred_z, target_x, target_z, vis_mask, extended_radius=0.5):
    """
    Compute LaneIoU between predicted and target lanes in 3D space.

    Args:
        pred_x: Predicted x coordinates [N, L]
        pred_z: Predicted z coordinates [N, L]
        target_x: Target x coordinates [N, L]
        target_z: Target z coordinates [N, L]
        vis_mask: Visibility mask [N, L]
        extended_radius: Extension radius for IoU calculation

    Returns:
        iou_loss: LaneIoU loss (1 - IoU)
    """
    if pred_x.shape[0] == 0:
        return torch.tensor(0.0, device=pred_x.device, dtype=pred_x.dtype)

    # Compute local angles for angle-aware extension
    dx_pred = torch.diff(pred_x, dim=1)  # [N, L-1]
    dz_pred = torch.diff(pred_z, dim=1)  # [N, L-1]
    dx_target = torch.diff(target_x, dim=1)  # [N, L-1]
    dz_target = torch.diff(target_z, dim=1)  # [N, L-1]

    # Compute angles (avoid division by zero)
    angle_pred = torch.atan2(dz_pred, dx_pred + 1e-8)  # [N, L-1]
    angle_target = torch.atan2(dz_target, dx_target + 1e-8)  # [N, L-1]

    # Extend angles to all points (use nearest neighbor)
    angle_pred_full = torch.cat([angle_pred[:, :1], angle_pred], dim=1)  # [N, L]
    angle_target_full = torch.cat([angle_target[:, :1], angle_target], dim=1)  # [N, L]

    # Compute perpendicular directions for extension
    cos_pred = torch.cos(angle_pred_full + torch.pi/2)  # perpendicular to lane direction
    sin_pred = torch.sin(angle_pred_full + torch.pi/2)
    cos_target = torch.cos(angle_target_full + torch.pi/2)
    sin_target = torch.sin(angle_target_full + torch.pi/2)

    # Compute distances between corresponding points
    dist_x = pred_x - target_x  # [N, L]
    dist_z = pred_z - target_z  # [N, L]

    # Project distances onto perpendicular directions for angle-aware IoU
    proj_pred = dist_x * cos_pred + dist_z * sin_pred
    proj_target = dist_x * cos_target + dist_z * sin_target

    # Compute intersection and union areas for each point
    # Use absolute projection distances
    abs_proj_pred = torch.abs(proj_pred)
    abs_proj_target = torch.abs(proj_target)

    # Intersection: overlap between extended regions
    intersection = torch.maximum(
        extended_radius - abs_proj_pred,
        torch.zeros_like(abs_proj_pred)
    ) * torch.maximum(
        extended_radius - abs_proj_target,
        torch.zeros_like(abs_proj_target)
    ) * 2  # *2 because we extend in both directions

    # Union: area of extended regions minus intersection
    union = (2 * extended_radius) * 2 + (2 * extended_radius) * 2 - intersection  # pred_area + target_area - intersection

    # Apply visibility mask and compute IoU
    valid_points = vis_mask.sum(dim=1, keepdim=True) + 1e-8  # [N, 1]

    intersection_sum = (intersection * vis_mask).sum(dim=1, keepdim=True)  # [N, 1]
    union_sum = (union * vis_mask).sum(dim=1, keepdim=True)  # [N, 1]

    iou = intersection_sum / union_sum  # [N, 1]
    iou = torch.clamp(iou, 0.0, 1.0)

    # Return 1 - IoU as loss (higher when IoU is lower)
    iou_loss = 1.0 - iou.mean()

    return iou_loss


@LOSSES.register_module()
class LaneIoULoss(nn.Module):
    """LaneIoU Loss for 3D lane detection.

    This loss computes the Intersection over Union (IoU) between predicted
    and target lanes in 3D space, considering the geometric structure of lanes.
    """

    def __init__(self, extended_radius=0.5, weight=1.0, reduction='mean'):
        super(LaneIoULoss, self).__init__()
        self.extended_radius = extended_radius
        self.weight = weight
        self.reduction = reduction

    def forward(self, pred_x, pred_z, target_x, target_z, vis_mask):
        """
        Args:
            pred_x: Predicted x coordinates [N, L]
            pred_z: Predicted z coordinates [N, L]
            target_x: Target x coordinates [N, L]
            target_z: Target z coordinates [N, L]
            vis_mask: Visibility mask [N, L]

        Returns:
            loss: LaneIoU loss
        """
        loss = compute_lane_iou(pred_x, pred_z, target_x, target_z, vis_mask, self.extended_radius)

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        elif self.reduction == 'none':
            pass

        return self.weight * loss

@LOSSES.register_module()
class LaneLoss(nn.Module):
    def __init__(self,
                 focal_alpha=0.25,
                 focal_gamma=2.,
                 anchor_len=10,
                 gt_anchor_len=200,
                 anchor_steps=[],
                 weighted_ce=False,
                 use_sigmoid=False,
                 loss_weights=None,
                 anchor_assign=True,
                 assign_cfg=None,
                 use_lane_iou=False,
                 lane_iou_weight=0.1,
                 lane_iou_extended_radius=0.5):
        super(LaneLoss, self).__init__()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.anchor_len = anchor_len
        self.anchor_steps = np.array(anchor_steps) - 1
        self.gt_anchor_len = gt_anchor_len
        self.use_sigmoid = use_sigmoid

        self.weighted_ce = weighted_ce
        self.loss_weights = loss_weights
        self.anchor_assign = anchor_assign
        self.fp16_enabled = False
        self.assigner = build_assigner(assign_cfg)

        # LaneIoU related parameters
        self.use_lane_iou = use_lane_iou
        self.lane_iou_weight = lane_iou_weight
        self.lane_iou_extended_radius = lane_iou_extended_radius
        if self.use_lane_iou:
            self.lane_iou_loss = LaneIoULoss(
                extended_radius=lane_iou_extended_radius,
                weight=lane_iou_weight,
                reduction='mean'
            )
        
    def forward(self, proposals_list, targets):
        focal_loss = FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)
        smooth_l1_loss = nn.SmoothL1Loss(reduction='none')
        cls_losses = 0
        reg_losses_x = 0
        reg_losses_z = 0
        reg_losses_vis = 0
        valid_imgs = len(targets)
        total_positives = 0
        total_negatives = 0
        for idx, ((proposals, anchors), target) in enumerate(zip(proposals_list, targets)):
            # Filter lanes that do not exist (confidence == 0)
            num_clses = proposals.shape[1] - 5 - self.anchor_len * 3
            target = target[target[:, 1] > 0]   # [N, 605]
            if len(target) == 0:
                # If there are no targets, all proposals have to be negatives (i.e., 0 confidence)
                cls_target = proposals.new_zeros(len(proposals)).long()
                cls_pred = proposals[:, 5+self.anchor_len*3:]
                cls_losses += focal_loss(cls_pred, cls_target).sum()
                reg_losses_x += smooth_l1_loss(cls_pred, cls_pred).sum() * 0
                reg_losses_z += smooth_l1_loss(cls_pred, cls_pred).sum() * 0
                reg_losses_vis += smooth_l1_loss(cls_pred, cls_pred).sum() * 0
                continue
            # Gradients are also not necessary for the positive & negative matching
            x_indices = torch.tensor(self.anchor_steps).to(torch.long).to(target.device) + 5
            z_indices = x_indices + self.gt_anchor_len
            vis_indices = x_indices + self.gt_anchor_len * 2
            x_target = target.index_select(1, x_indices)
            z_target = target.index_select(1, z_indices)
            vis_target = target.index_select(1, vis_indices)   # [N, 10]
            target = torch.cat((target[:, :5], x_target, z_target, vis_target), dim=1)   # [N, 35]
            with torch.no_grad():
                if self.anchor_assign:
                    positives_mask, negatives_mask, target_positives_indices = self.assigner.match_proposals_with_targets(
                        anchors, target)
                else:
                    positives_mask, negatives_mask, target_positives_indices = self.assigner.match_proposals_with_targets(
                        proposals[:, :5+self.anchor_len*3], target)

            positives = proposals[positives_mask]
            num_positives = len(positives)
            total_positives += num_positives
            negatives = proposals[negatives_mask]
            num_negatives = len(negatives)
            total_negatives += num_negatives

            # Handle edge case of no positives found
            if num_positives == 0:
                cls_target = proposals.new_zeros(len(proposals)).long()
                cls_pred = proposals[:, :2]
                cls_losses += focal_loss(cls_pred, cls_target).sum()
                reg_losses_x += smooth_l1_loss(cls_pred, cls_pred).sum() * 0  # avoid dividing zeros
                reg_losses_z += smooth_l1_loss(cls_pred, cls_pred).sum() * 0
                reg_losses_vis += smooth_l1_loss(cls_pred, cls_pred).sum() * 0
                continue

            # Get classification targets
            all_proposals = torch.cat([positives, negatives], 0)
            cls_target = proposals.new_zeros(num_positives + num_negatives).long()
            cls_target[:num_positives] = target[target_positives_indices][:, 1]
            cls_pred = all_proposals[:, 5+self.anchor_len*3:]  # [N, C]

            # Regression targets
            x_pred = positives[:, 5:5+self.anchor_len]   # [N, l]
            z_pred = positives[:, 5+self.anchor_len:5+self.anchor_len*2]   # [N, l]
            vis_pred = positives[:, 5+self.anchor_len*2:5+self.anchor_len*3]  # [N, l]
            with torch.no_grad():
                target = target[target_positives_indices]
                x_target = target[:, 5:5+self.anchor_len]
                z_target = target[:, 5+self.anchor_len:5+self.anchor_len*2]
                vis_target = target[:, 5+self.anchor_len*2:5+self.anchor_len*3]
                valid_points = vis_target.sum()

            # Loss calc
            reg_loss_x = smooth_l1_loss(x_pred, x_target)
            reg_loss_x = reg_loss_x * vis_target  #  * scores # [N, l]
            reg_losses_x += reg_loss_x.sum() / valid_points
            reg_loss_z = smooth_l1_loss(z_pred, z_target)
            reg_loss_z = reg_loss_z * vis_target # * scores
            reg_losses_z += reg_loss_z.sum() / valid_points
            reg_loss_vis = smooth_l1_loss(vis_pred, vis_target)
            reg_losses_vis += reg_loss_vis.mean()

            # Compute LaneIoU loss if enabled
            if self.use_lane_iou and hasattr(self, 'lane_iou_loss'):
                lane_iou_loss_val = self.lane_iou_loss(
                    x_pred, z_pred, x_target, z_target, vis_target
                )
                # Add to existing losses (we'll create a separate loss entry)
                if not hasattr(self, 'lane_iou_losses'):
                    self.lane_iou_losses = 0
                self.lane_iou_losses += lane_iou_loss_val

            cls_loss = focal_loss(cls_pred, cls_target)
            
            if self.use_sigmoid:
                cls_losses += cls_loss.sum() / num_positives / num_clses
            else:
                cls_losses += cls_loss.sum() / num_positives

        # Batch mean
        cls_losses = cls_losses / valid_imgs
        reg_losses_x = reg_losses_x / valid_imgs
        reg_losses_z = reg_losses_z / valid_imgs
        reg_losses_vis = reg_losses_vis / valid_imgs

        losses = {'cls_loss': cls_losses, 'reg_losses_x': reg_losses_x, 'reg_losses_z': reg_losses_z, 'reg_losses_vis': reg_losses_vis}

        # Add LaneIoU loss if used
        if self.use_lane_iou and hasattr(self, 'lane_iou_losses'):
            lane_iou_losses = self.lane_iou_losses / valid_imgs
            losses['lane_iou_loss'] = lane_iou_losses
            # Update loss weights if lane_iou_loss is not in loss_weights
            if 'lane_iou_loss' not in self.loss_weights:
                self.loss_weights['lane_iou_loss'] = 1.0

        for k in losses.keys():
            losses[k] = losses[k] * self.loss_weights[k]

        bs = len(proposals_list)
        return {'losses':losses, 'batch_positives': total_positives / bs, 'batch_negatives': total_negatives / bs}