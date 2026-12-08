"""Training view of the frozen LCCMamba architecture."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from pathlib import Path

from inference.model import LCCMamba


class TrainingLCCMamba(LCCMamba):
    """Return projection features and all segmentation heads used by the loss."""

    def load_backbone_checkpoint(self, checkpoint: str | Path) -> None:
        """Initialize both VMamba streams, excluding modality-specific patch embeddings."""
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        if not isinstance(state, dict):
            raise TypeError("Backbone checkpoint must contain a state dictionary")
        state = {
            key.removeprefix("backbone."): value
            for key, value in state.items()
            if torch.is_tensor(value) and not key.removeprefix("backbone.").startswith("patch_embed")
        }
        for encoder in (self.backbone.encoder_img, self.backbone.encoder_ev):
            encoder.load_state_dict(state, strict=False)

    def forward(self, optical: torch.Tensor, sar: torch.Tensor):
        output_size = optical.shape[-2:]
        backbone = self.backbone(optical, sar)
        seg1 = self.decode_head1(backbone["feat1"])
        seg2 = self.decode_head1(backbone["feat2"])
        x1, x2, x3, fused = self.decode_head(backbone["feat1"], backbone["feat2"])

        def resize(value: torch.Tensor) -> torch.Tensor:
            return F.interpolate(value, size=output_size, mode="bilinear", align_corners=False)

        features = {
            "proj1": backbone["proj1"],
            "proj2": backbone["proj2"],
            "proj_fuse": backbone["projfuse"],
        }
        logits = {
            "seg1_logits": resize(seg1),
            "seg2_logits": resize(seg2),
            "x1": resize(x1),
            "x2": resize(x2),
            "x3": resize(x3),
            "logits": resize(fused),
        }
        return features, logits
