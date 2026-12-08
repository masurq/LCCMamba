"""Pixel samplers used by the LCCMamba contrastive branches.

Sampling and loss computation are deliberately separated: every sampler
returns selected feature vectors and their ground-truth labels, while the
supervised contrastive objective lives in :mod:`training.losses`.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SampledPixels:
    features: torch.Tensor  # [N, C]
    labels: torch.Tensor  # [N]


def _empty(features: torch.Tensor, labels: torch.Tensor) -> SampledPixels:
    resized = F.interpolate(labels[:, None].float(), features.shape[-2:], mode="nearest")[:, 0].long()
    flat_x = features.permute(0, 2, 3, 1).reshape(-1, features.shape[1])
    return SampledPixels(flat_x[:0], resized.reshape(-1)[:0])


def _prediction_at_feature_resolution(prediction: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    return F.interpolate(prediction[:, None].float(), features.shape[-2:], mode="nearest")[:, 0].long()


def _class_groups(labels: torch.Tensor, features: torch.Tensor, max_views: int, ignore_index: int):
    resized = F.interpolate(labels[:, None].float(), features.shape[-2:], mode="nearest")[:, 0].long()
    groups = []
    for batch_index in range(resized.shape[0]):
        flat = resized[batch_index].reshape(-1)
        for class_id in flat.unique().tolist():
            if class_id == ignore_index:
                continue
            candidates = torch.nonzero(flat == class_id, as_tuple=False).flatten()
            if candidates.numel() > max_views:
                groups.append((batch_index, int(class_id), candidates))
    return resized, groups


def _take_random(pool: torch.Tensor, count: int) -> torch.Tensor:
    count = min(int(count), pool.numel())
    if count == 0:
        return pool[:0]
    return pool[torch.randperm(pool.numel(), device=pool.device)[:count]]


def _fill_from_selected(selected: torch.Tensor, count: int) -> torch.Tensor:
    if selected.numel() >= count:
        return selected[:count]
    extra = selected[torch.randint(0, selected.numel(), (count - selected.numel(),), device=selected.device)]
    return torch.cat((selected, extra))


class PixelSampler:
    """Parameter-free pixel-selection interface."""

    def __init__(self, max_samples: int = 1024, max_views: int = 100, ignore_index: int = 255):
        self.max_samples = int(max_samples)
        self.max_views = int(max_views)
        self.ignore_index = int(ignore_index)


class SHASSampler(PixelSampler):
    """Semantic Hard Anchor Sampling (SHAS).

    For every image/class group, hard pixels (prediction != GT) and easy
    pixels (prediction == GT) receive equal target quotas. A shortage in one
    pool is filled from the other pool; repetition is only a final fallback.
    """

    def sample(self, features: torch.Tensor, labels: torch.Tensor, prediction: torch.Tensor) -> SampledPixels:
        resized, groups = _class_groups(labels, features, self.max_views, self.ignore_index)
        if not groups:
            return _empty(features, labels)
        prediction = _prediction_at_feature_resolution(prediction.detach(), features)
        views = min(self.max_views, max(2, self.max_samples // len(groups)))
        sampled_features, sampled_labels = [], []
        for batch_index, class_id, candidates in groups:
            pred = prediction[batch_index].reshape(-1)[candidates]
            hard = candidates[pred != class_id]
            easy = candidates[pred == class_id]
            hard_count = min(hard.numel(), views // 2)
            easy_count = min(easy.numel(), views - views // 2)
            remaining = views - hard_count - easy_count
            if remaining:
                add_hard = min(remaining, hard.numel() - hard_count)
                hard_count += add_hard
                easy_count += min(remaining - add_hard, easy.numel() - easy_count)
            chunks = []
            if hard_count:
                chunks.append(_take_random(hard, hard_count))
            if easy_count:
                chunks.append(_take_random(easy, easy_count))
            if sum(chunk.numel() for chunk in chunks) < 2:
                continue
            indices = _fill_from_selected(torch.cat(chunks), views)
            flat_features = features[batch_index].permute(1, 2, 0).reshape(-1, features.shape[1])
            sampled_features.append(flat_features[indices])
            sampled_labels.append(torch.full((views,), class_id, device=features.device, dtype=torch.long))
        if not sampled_features:
            return _empty(features, labels)
        return SampledPixels(torch.cat(sampled_features), torch.cat(sampled_labels))


class CHSSampler(PixelSampler):
    """Cross-modal Hierarchical Sampling (CHS) for the fusion branch.

    For each anchor class, positives and negatives are split into strong and
    normal pools using predictions from both modality branches and the fusion
    branch. The paper setting uses 80% strong / 20% normal samples and equal
    positive/negative budgets.
    """

    def __init__(self, *args, strong_ratio: float = 0.8, **kwargs):
        super().__init__(*args, **kwargs)
        self.strong_ratio = float(strong_ratio)

    def _stratified(self, strong: torch.Tensor, normal: torch.Tensor, count: int) -> torch.Tensor:
        strong_count = min(strong.numel(), int(self.strong_ratio * count))
        normal_count = min(normal.numel(), count - strong_count)
        if strong_count + normal_count < count:
            strong_count += min(strong.numel() - strong_count, count - strong_count - normal_count)
        chunks = []
        if strong_count:
            chunks.append(_take_random(strong, strong_count))
        if normal_count:
            chunks.append(_take_random(normal, normal_count))
        if not chunks:
            return strong[:0]
        return _fill_from_selected(torch.cat(chunks), count)

    def sample(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        fusion_prediction: torch.Tensor,
        modality_predictions: tuple[torch.Tensor, torch.Tensor],
    ) -> SampledPixels:
        resized, groups = _class_groups(labels, features, self.max_views, self.ignore_index)
        if not groups:
            return _empty(features, labels)
        pred_a = _prediction_at_feature_resolution(modality_predictions[0].detach(), features)
        pred_b = _prediction_at_feature_resolution(modality_predictions[1].detach(), features)
        pred_f = _prediction_at_feature_resolution(fusion_prediction.detach(), features)
        views = min(self.max_views, max(2, self.max_samples // len(groups)))
        positive_count = max(1, views // 2)
        negative_count = max(1, views // 2)
        sampled_features, sampled_labels = [], []
        for batch_index, class_id, _ in groups:
            gt = resized[batch_index].reshape(-1)
            pa = pred_a[batch_index].reshape(-1)
            pb = pred_b[batch_index].reshape(-1)
            pf = pred_f[batch_index].reshape(-1)
            positive = gt == class_id
            all_correct = (pa == class_id) & (pb == class_id) & (pf == class_id)
            strong_positive = torch.nonzero(positive & all_correct, as_tuple=False).flatten()
            normal_positive = torch.nonzero(positive & ~all_correct, as_tuple=False).flatten()
            negative = (gt != class_id) & (gt != self.ignore_index)
            all_wrong = (pa != gt) & (pb != gt) & (pf != gt)
            strong_negative = torch.nonzero(negative & all_wrong, as_tuple=False).flatten()
            normal_negative = torch.nonzero(negative & ~all_wrong, as_tuple=False).flatten()
            pos_idx = self._stratified(strong_positive, normal_positive, positive_count)
            neg_idx = self._stratified(strong_negative, normal_negative, negative_count)
            if pos_idx.numel() != positive_count or neg_idx.numel() != negative_count:
                continue
            indices = torch.cat((pos_idx, neg_idx))
            flat_features = features[batch_index].permute(1, 2, 0).reshape(-1, features.shape[1])
            sampled_features.append(flat_features[indices])
            sampled_labels.append(torch.cat((
                torch.full((positive_count,), class_id, device=features.device, dtype=torch.long),
                gt[neg_idx],
            )))
        if not sampled_features:
            return _empty(features, labels)
        return SampledPixels(torch.cat(sampled_features), torch.cat(sampled_labels))

