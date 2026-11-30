"""Batch-level MixUp / CutMix for Megatron vision training.

Apply this to the batch inside forward_step, during training only. It returns
soft targets of shape [B, num_classes]. Pair it with
F.cross_entropy(logits, targets, label_smoothing=0.1), which accepts
probability targets.

Randomness: each rank keeps its own numpy RNG seeded with (seed, dp_rank) and
consumes it in lockstep, one call per training micro-batch. As a result:
  * all tensor-parallel and pipeline-parallel ranks that handle the same
    micro-batch make the same mixing decision (same lam, permutation and box),
  * different data-parallel ranks and different micro-batches get different
    draws.
Call the mixer on every pipeline stage for every training micro-batch, even on
stages that only have labels (pass images=None there). This keeps the RNGs in
sync across stages.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


class MixupCutmix:
    def __init__(
        self,
        num_classes: int,
        image_size: int,
        mixup_alpha: float = 0.8,
        cutmix_alpha: float = 1.0,
        prob: float = 1.0,          # probability of mixing a given batch at all
        switch_prob: float = 0.5,   # probability of choosing CutMix over MixUp
        seed: int = 1234,
        dp_rank: int = 0,
    ):
        self.num_classes = num_classes
        self.H = self.W = image_size
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob
        self.rng = np.random.default_rng([seed, dp_rank])

    def __call__(self, images, labels):
        """
        images: [B, C, H, W] tensor, or None on pipeline stages without inputs
        labels: [B] class indices (float or int dtype; cast to long here)
        returns: (images, soft_targets [B, num_classes] float32)
        """
        labels = labels.long()
        B = labels.shape[0]
        targets = F.one_hot(labels, self.num_classes).float()

        # Draw every random value up front so all ranks consume the RNG the same way.
        rng = self.rng
        apply = rng.random() < self.prob
        use_cutmix = rng.random() < self.switch_prob
        if self.mixup_alpha <= 0:
            use_cutmix = True       # only CutMix enabled
        elif self.cutmix_alpha <= 0:
            use_cutmix = False      # only MixUp enabled
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.0
        perm_np = rng.permutation(B)
        cy, cx = rng.random(), rng.random()

        if not apply or alpha <= 0:
            return images, targets

        perm = torch.from_numpy(perm_np).to(labels.device)

        if use_cutmix:
            H, W = self.H, self.W
            cut = math.sqrt(1.0 - lam)
            ch, cw = int(H * cut), int(W * cut)
            y0, x0 = int(cy * H), int(cx * W)
            y1, y2 = max(y0 - ch // 2, 0), min(y0 + ch // 2, H)
            x1, x2 = max(x0 - cw // 2, 0), min(x0 + cw // 2, W)
            # Correct lam for the box being clipped at the image border.
            lam = 1.0 - (y2 - y1) * (x2 - x1) / (H * W)
            if images is not None:
                images = images.clone()
                images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        else:
            if images is not None:
                images = lam * images + (1.0 - lam) * images[perm]

        targets = lam * targets + (1.0 - lam) * targets[perm]
        return images, targets