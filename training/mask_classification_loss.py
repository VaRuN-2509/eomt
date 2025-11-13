# ---------------------------------------------------------------
# © 2025 Mobile Perception Systems Lab at TU/e. All rights reserved.
# Licensed under the MIT License.
#
# Portions of this file are adapted from the Hugging Face Transformers library,
# specifically from the Mask2Former loss implementation, which itself is based on
# Mask2Former and DETR by Facebook, Inc. and its affiliates.
# Used under the Apache 2.0 License.
# ---------------------------------------------------------------


from typing import List, Optional
import torch.distributed as dist
import torch
import torch.nn as nn
from transformers.models.mask2former.modeling_mask2former import (
    Mask2FormerLoss,
    Mask2FormerHungarianMatcher,
)


class MaskClassificationLoss(Mask2FormerLoss):
    def __init__(
        self,
        num_points: int,
        oversample_ratio: float,
        importance_sample_ratio: float,
        mask_coefficient: float,
        dice_coefficient: float,
        class_coefficient: float,
        num_labels: int,
        no_object_coefficient: float,
    ):
        nn.Module.__init__(self)
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.mask_coefficient = mask_coefficient
        self.dice_coefficient = dice_coefficient
        self.class_coefficient = class_coefficient
        self.num_labels = num_labels
        self.eos_coef = no_object_coefficient
        empty_weight = torch.ones(self.num_labels + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

        self.matcher = Mask2FormerHungarianMatcher(
            num_points=num_points,
            cost_mask=mask_coefficient,
            cost_dice=dice_coefficient,
            cost_class=class_coefficient,
        )

    @torch.compiler.disable
    def forward(
        self,
        masks_queries_logits: torch.Tensor,
        targets: List[dict],
        class_queries_logits: Optional[torch.Tensor] = None,
    ):
        """
        Normalize target masks to shape [num_instances, H, W] (no channel dim),
        ensure dtype/device match with masks_queries_logits, and then call the
        Mask2Former matcher. Add diagnostics on failure.
        """

        def _normalize_mask_tensor(mask: torch.Tensor) -> torch.Tensor:
            # Acceptable input shapes (per-target):
            #   [num_instances, 1, H, W]  -> squeeze -> [num_instances, H, W]
            #   [num_instances, H, W]     -> keep as-is
            # Defensive: if mask is single-instance [1, H, W] or [H, W], handle too.
            if not isinstance(mask, torch.Tensor):
                mask = torch.as_tensor(mask)

            # Move channel dim if present at pos 1 and equals 1
            if mask.ndim == 4 and mask.shape[1] == 1:
                mask = mask.squeeze(1)  # [N, 1, H, W] -> [N, H, W]
            # If someone produced [1, H, W] (single instance without batch dim)
            if mask.ndim == 3 and mask.shape[0] == 1:
                mask = mask.squeeze(0)  # [1, H, W] -> [H, W]
                # bring back to [N, H, W] with N=1 for consistency
                mask = mask.unsqueeze(0)

            # Final sanity: we expect mask to be [num_instances, H, W]
            if mask.ndim != 3:
                raise ValueError(
                    f"Unexpected mask ndim {mask.ndim}; expected 3 (num_instances, H, W)."
                )
            return mask

        # normalize mask tensors and ensure dtype/device compatibility
        mask_labels = []
        for i, target in enumerate(targets):
            if "masks" not in target:
                raise KeyError(f"target[{i}] is missing 'masks' key")

            mask_t = _normalize_mask_tensor(target["masks"])

            # ensure dtype/device consistent with model logits (float for sampling computations)
            mask_t = mask_t.to(dtype=masks_queries_logits.dtype, device=masks_queries_logits.device)
            mask_labels.append(mask_t)

        # class labels (long on correct device)
        class_labels = [target["labels"].long().to(masks_queries_logits.device) for target in targets]

        # call matcher with diagnostics on failure
        try:
            indices = self.matcher(
                masks_queries_logits=masks_queries_logits,
                mask_labels=mask_labels,
                class_queries_logits=class_queries_logits,
                class_labels=class_labels,
            )
        except RuntimeError as e:
            # Print shapes that are most likely relevant to the grid_sample error
            print("\n🔥 Mask2Former Matcher failed.")
            print("  masks_queries_logits:", getattr(masks_queries_logits, "shape", None))
            if class_queries_logits is not None:
                print("  class_queries_logits:", getattr(class_queries_logits, "shape", None))
            for i, (m, t) in enumerate(zip(mask_labels, targets)):
                print(f"  normalized target[{i}] mask shape: {m.shape}, dtype: {m.dtype}, device: {m.device}")
                if "labels" in t:
                    print(f"    target[{i}] labels shape: {t['labels'].shape}, dtype: {t['labels'].dtype}")
            # re-raise so you still get the full original traceback
            raise

        loss_masks = self.loss_masks(masks_queries_logits, mask_labels, indices)
        loss_classes = self.loss_labels(class_queries_logits, class_labels, indices)

        return {**loss_masks, **loss_classes}



    def loss_masks(self, masks_queries_logits, mask_labels, indices):
        loss_masks = super().loss_masks(masks_queries_logits, mask_labels, indices, 1)

        num_masks = sum(len(tgt) for (_, tgt) in indices)
        num_masks_tensor = torch.as_tensor(
            num_masks, dtype=torch.float, device=masks_queries_logits.device
        )

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(num_masks_tensor)
            world_size = dist.get_world_size()
        else:
            world_size = 1

        num_masks = torch.clamp(num_masks_tensor / world_size, min=1)

        for key in loss_masks.keys():
            loss_masks[key] = loss_masks[key] / num_masks

        return loss_masks

    def loss_total(self, losses_all_layers, log_fn) -> torch.Tensor:
        loss_total = None
        for loss_key, loss in losses_all_layers.items():
            log_fn(f"losses/train_{loss_key}", loss, sync_dist=True)

            if "mask" in loss_key:
                weighted_loss = loss * self.mask_coefficient
            elif "dice" in loss_key:
                weighted_loss = loss * self.dice_coefficient
            elif "cross_entropy" in loss_key:
                weighted_loss = loss * self.class_coefficient
            else:
                raise ValueError(f"Unknown loss key: {loss_key}")

            if loss_total is None:
                loss_total = weighted_loss
            else:
                loss_total = torch.add(loss_total, weighted_loss)

        log_fn("losses/train_loss_total", loss_total, sync_dist=True, prog_bar=True)

        return loss_total  # type: ignore
