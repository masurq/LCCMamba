"""Released LCCMamba loss, including SHAS and CHS branches."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.samplers import CHSSampler, SHASSampler, SampledPixels


class SupervisedContrastiveLoss(nn.Module):
    """Pixel-wise supervised contrastive objective shared by SHAS and CHS."""

    def __init__(self, temperature: float = 0.1, base_temperature: float = 0.07):
        super().__init__()
        self.temperature = float(temperature)
        self.base_temperature = float(base_temperature)

    def forward(self, sampled: SampledPixels) -> torch.Tensor:
        features, labels = sampled.features, sampled.labels
        if features.shape[0] < 2:
            return features.sum() * 0.0
        features = F.normalize(features, p=2, dim=1)
        logits = features @ features.T / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        nonself = ~torch.eye(features.shape[0], dtype=torch.bool, device=features.device)
        positive = (labels[:, None] == labels[None, :]) & nonself
        log_prob = logits - torch.logsumexp(logits.masked_fill(~nonself, float("-inf")), dim=1, keepdim=True)
        positive_count = positive.sum(dim=1)
        valid = positive_count > 0
        if not valid.any():
            return features.sum() * 0.0
        mean_log_prob = log_prob.masked_fill(~positive, 0.0).sum(dim=1)[valid] / positive_count[valid]
        return -(self.temperature / self.base_temperature) * mean_log_prob.mean()


class LCCMambaLoss(nn.Module):
    """Full paper objective.

    L = L_deep + L_fused + L_unimodal
        + lambda * (0.5 L_SHAS-A + 0.5 L_SHAS-B + L_CHS)

    The released setting uses lambda=0.05, sampling budget 1024, SHAS
    max_views=100, and CHS max_views=50.
    """

    def __init__(
        self,
        ignore_index: int = 255,
        contrastive_weight: float = 0.05,
        temperature: float = 0.1,
        base_temperature: float = 0.07,
        max_samples: int = 1024,
        shas_max_views: int = 100,
        chs_max_views: int = 50,
        shas_enabled: bool = True,
        chs_enabled: bool = True,
        shas_hard_mode: str = "pred",
        branch_weights: tuple[float, float, float] = (0.5, 0.5, 1.0),
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()
        if shas_hard_mode != "pred":
            raise ValueError(
                f"Unsupported SHAS hard_mode={shas_hard_mode!r}; the released method uses 'pred'"
            )
        self.cross_entropy = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.branch_cross_entropy = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.contrastive_weight = float(contrastive_weight)
        self.branch_weights = tuple(float(value) for value in branch_weights)
        self.shas_enabled = bool(shas_enabled)
        self.chs_enabled = bool(chs_enabled)
        self.shas_a = SHASSampler(max_samples, shas_max_views, ignore_index)
        self.shas_b = SHASSampler(max_samples, shas_max_views, ignore_index)
        self.chs = CHSSampler(max_samples, chs_max_views, ignore_index, strong_ratio=0.8)
        self.contrastive = SupervisedContrastiveLoss(temperature, base_temperature)

    @staticmethod
    def _prediction(logits: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return F.interpolate(logits, features.shape[-2:], mode="bilinear", align_corners=True).argmax(1).detach()

    def forward(self, feature_dict: dict, logits: dict, target: torch.Tensor):
        deep = sum(self.cross_entropy(logits[name], target) for name in ("x1", "x2", "x3")) / 3.0
        fused = self.cross_entropy(logits["logits"], target)
        unimodal = (
            self.branch_cross_entropy(logits["seg1_logits"], target)
            + self.branch_cross_entropy(logits["seg2_logits"], target)
        ) / 2.0
        segmentation = deep + fused + unimodal
        zero = fused.new_zeros(())
        loss_a = loss_b = loss_f = zero
        pred_a = pred_b = None
        if self.shas_enabled or self.chs_enabled:
            pred_a = self._prediction(logits["seg1_logits"], feature_dict["proj1"])
            pred_b = self._prediction(logits["seg2_logits"], feature_dict["proj2"])
        if self.shas_enabled:
            loss_a = self.contrastive(self.shas_a.sample(feature_dict["proj1"], target, pred_a))
            loss_b = self.contrastive(self.shas_b.sample(feature_dict["proj2"], target, pred_b))
        if self.chs_enabled:
            pred_f = self._prediction(logits["logits"], feature_dict["proj_fuse"])
            loss_f = self.contrastive(
                self.chs.sample(feature_dict["proj_fuse"], target, pred_f, (pred_a, pred_b))
            )
        contrastive = (
            self.branch_weights[0] * loss_a
            + self.branch_weights[1] * loss_b
            + self.branch_weights[2] * loss_f
        )
        total = segmentation + self.contrastive_weight * contrastive
        components = {
            "total": total.detach(),
            "segmentation": segmentation.detach(),
            "deep_supervision": deep.detach(),
            "fused_ce": fused.detach(),
            "unimodal_ce": unimodal.detach(),
            "shas_a": loss_a.detach(),
            "shas_b": loss_b.detach(),
            "chs": loss_f.detach(),
        }
        return total, components
