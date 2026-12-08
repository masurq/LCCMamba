import torch

from training.losses import LCCMambaLoss, SupervisedContrastiveLoss
from training.samplers import CHSSampler, SHASSampler


def test_shas_uses_explicit_hard_and_easy_quotas():
    features = torch.arange(12, dtype=torch.float32).reshape(1, 1, 1, 12)
    labels = torch.ones((1, 1, 12), dtype=torch.long)
    prediction = labels.clone()
    prediction[..., 6:] = 2
    torch.manual_seed(7)
    sampled = SHASSampler(max_samples=8, max_views=8).sample(features, labels, prediction)
    indices = sampled.features[:, 0].long()
    assert indices.numel() == 8
    assert (indices[:4] >= 6).all()
    assert (indices[4:] < 6).all()


def test_chs_and_shared_contrastive_objective_are_finite():
    torch.manual_seed(3)
    features = torch.randn(1, 8, 4, 4, requires_grad=True)
    labels = torch.zeros((1, 8, 8), dtype=torch.long)
    labels[:, :, 4:] = 1
    prediction_a = labels.clone()
    prediction_b = labels.clone()
    prediction_f = labels.clone()
    prediction_a[:, :2] = 1 - prediction_a[:, :2]
    prediction_b[:, 2:4] = 1 - prediction_b[:, 2:4]
    prediction_f[:, 4:6] = 1 - prediction_f[:, 4:6]
    sampled = CHSSampler(max_samples=16, max_views=4).sample(
        features, labels, prediction_f, (prediction_a, prediction_b)
    )
    loss = SupervisedContrastiveLoss()(sampled)
    assert sampled.features.shape[0] > 0
    assert torch.isfinite(loss)
    loss.backward()
    assert features.grad is not None


def test_full_loss_formula_backpropagates():
    torch.manual_seed(5)
    target = torch.zeros((1, 8, 8), dtype=torch.long)
    target[:, :, 4:] = 1
    features = {
        name: torch.randn(1, 8, 4, 4, requires_grad=True)
        for name in ("proj1", "proj2", "proj_fuse")
    }
    logits = {
        name: torch.randn(1, 2, 8, 8, requires_grad=True)
        for name in ("x1", "x2", "x3", "logits", "seg1_logits", "seg2_logits")
    }
    objective = LCCMambaLoss(max_samples=16, shas_max_views=4, chs_max_views=4)
    loss, components = objective(features, logits, target)
    assert set(("segmentation", "shas_a", "shas_b", "chs")) <= components.keys()
    assert torch.isfinite(loss)
    loss.backward()
    assert logits["logits"].grad is not None


def test_sampler_enable_flags_disable_contrastive_branches():
    target = torch.zeros((1, 4, 4), dtype=torch.long)
    features = {
        name: torch.randn(1, 4, 2, 2, requires_grad=True)
        for name in ("proj1", "proj2", "proj_fuse")
    }
    logits = {
        name: torch.randn(1, 2, 4, 4, requires_grad=True)
        for name in ("x1", "x2", "x3", "logits", "seg1_logits", "seg2_logits")
    }
    objective = LCCMambaLoss(shas_enabled=False, chs_enabled=False)
    loss, components = objective(features, logits, target)
    assert components["shas_a"].item() == 0.0
    assert components["shas_b"].item() == 0.0
    assert components["chs"].item() == 0.0
    loss.backward()
    assert logits["logits"].grad is not None


def test_unknown_shas_hard_mode_is_rejected():
    try:
        LCCMambaLoss(shas_hard_mode="unknown")
    except ValueError as error:
        assert "hard_mode" in str(error)
    else:
        raise AssertionError("unsupported hard_mode must not be silently ignored")
